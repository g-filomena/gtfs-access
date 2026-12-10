"""Reading GTFS feeds, service calendars, and route and stop GeoDataFrames."""

from __future__ import annotations

import datetime as dt
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import LineString, Point
from shapely.ops import substring
from shapely.wkt import loads as load_wkt

GTFS_TABLES: tuple[str, ...] = (
    "agency",
    "routes",
    "trips",
    "stops",
    "stop_times",
    "calendar",
    "calendar_dates",
    "shapes",
    "frequencies",
    "transfers",
)

REQUIRED_TABLES: tuple[str, ...] = ("routes", "trips", "stops", "stop_times")
WEEKDAYS: tuple[str, ...] = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)

Feed = Mapping[str, pd.DataFrame]
TimeWindow = tuple[str, str]


_CHUNK_ROWS = 1_000_000  # rows of a table read at a time, when filtered


def _read_csv(handle, keep=None) -> pd.DataFrame:
    """Read a GTFS table as text; with ``keep``, in chunks, keeping the rows it selects."""
    if keep is None:
        return pd.read_csv(handle, dtype=str, low_memory=False)
    chunks = [
        chunk.loc[keep(chunk)]
        for chunk in pd.read_csv(handle, dtype=str, low_memory=False, chunksize=_CHUNK_ROWS)
    ]
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def _read_table(source: Path, table: str, keep=None) -> pd.DataFrame:
    filename = f"{table}.txt"
    if source.is_dir():
        file_path = source / filename
        if not file_path.exists():
            return pd.DataFrame()
        return _read_csv(file_path, keep)

    if source.suffix.lower() != ".zip":
        raise ValueError(f"GTFS source must be a .zip file or directory: {source}")

    with ZipFile(source) as gtfs_zip:
        try:
            with gtfs_zip.open(filename) as fh:
                return _read_csv(fh, keep)
        except KeyError:
            return pd.DataFrame()


def _coerce_types(feed: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    feed = {name: df.copy() for name, df in feed.items()}

    if not feed["stops"].empty:
        for col in ("stop_lat", "stop_lon"):
            feed["stops"][col] = pd.to_numeric(feed["stops"][col], errors="coerce")
        feed["stops"] = feed["stops"].dropna(subset=["stop_lat", "stop_lon"])
        feed["stops"]["geometry"] = gpd.points_from_xy(
            feed["stops"]["stop_lon"], feed["stops"]["stop_lat"]
        )

    if not feed["routes"].empty and "route_type" in feed["routes"]:
        feed["routes"]["route_type"] = pd.to_numeric(
            feed["routes"]["route_type"], errors="coerce"
        ).astype("Int64")

    if not feed["stop_times"].empty and "stop_sequence" in feed["stop_times"]:
        feed["stop_times"]["stop_sequence"] = pd.to_numeric(
            feed["stop_times"]["stop_sequence"], errors="coerce"
        )

    if not feed["shapes"].empty:
        for col in ("shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"):
            if col in feed["shapes"]:
                feed["shapes"][col] = pd.to_numeric(feed["shapes"][col], errors="coerce")

    if not feed["calendar"].empty:
        for col in WEEKDAYS:
            if col in feed["calendar"]:
                feed["calendar"][col] = (
                    pd.to_numeric(feed["calendar"][col], errors="coerce").fillna(0).astype(int)
                )

    if not feed["calendar_dates"].empty and "exception_type" in feed["calendar_dates"]:
        feed["calendar_dates"]["exception_type"] = pd.to_numeric(
            feed["calendar_dates"]["exception_type"], errors="coerce"
        ).astype("Int64")

    return feed


def read_feed(
    path: str | Path,
    *,
    time_window: TimeWindow | None = None,
    require_core_tables: bool = True,
    shapes: bool = True,
) -> dict[str, pd.DataFrame]:
    """Read a GTFS ZIP archive or unzipped GTFS folder.

    Parameters
    ----------
    path:
        Path to a GTFS ``.zip`` archive or directory containing ``*.txt`` GTFS files.
    time_window:
        If given, only the stop times arriving in ``[start, end)`` are kept, filtered while
        reading: large feeds (a city's buses can have tens of millions of stop times) then
        fit in memory. Results in that window are the same as with the whole feed.
    require_core_tables:
        If ``True``, raise an error when routes, trips, stops or stop_times are missing.
    shapes:
        If ``False``, ``shapes.txt`` is not read and ``shapes`` is empty: it is often the
        largest table (millions of points in a national feed).

    Returns
    -------
    dict[str, pandas.DataFrame]
        One DataFrame per GTFS table; missing optional tables are empty DataFrames. Stops carry
        a WGS84 point ``geometry`` column. Times left blank at stops that are not timepoints
        are interpolated (:func:`interpolate_stop_times`), and the trips of
        ``frequencies.txt`` are turned into one trip per departure
        (:func:`expand_frequencies`), so ``frequencies`` comes back empty.
    """
    source = Path(path).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(source)

    frequencies = _read_table(source, "frequencies")
    templates = set(frequencies["trip_id"].astype(str)) if "trip_id" in frequencies else set()
    keep_stop_times = None
    window = None
    seen: set[str] = set()  # the trips of the chunks read so far
    in_pieces: set[str] = set()  # those found in more than one chunk
    blank_trips: set[str] = set()  # those with a blank time
    if time_window:
        window = tuple(time_window)
        window_hours(window)  # validates it

        def keep_stop_times(chunk: pd.DataFrame) -> pd.Series:
            # A trip with blank times whose timed stops span across the window is kept
            # whole: its blanks are interpolated between timed stops that can lie outside
            # the window. The others' blanks fall outside it, and are dropped. The trips of
            # frequencies.txt are kept whole too, since their copies can fall in the window
            # when the template does not.
            trips = chunk["trip_id"].astype(str)
            times = _stop_time(chunk, "arrival_time")
            minutes = gtfs_time_to_minutes(times)
            here = set(trips.unique())
            in_pieces.update(here & seen)
            seen.update(here)
            keep = _window_mask(times, window)
            blank = minutes.isna().to_numpy()
            if blank.any():
                with_blank = trips[blank].unique()
                blank_trips.update(with_blank)
                rows = trips.isin(with_blank)
                span = minutes[rows].groupby(trips[rows]).agg(["min", "max"]).dropna()
                across = _spans_cross(span["min"].to_numpy(), span["max"].to_numpy(), window)
                keep |= trips.isin(span.index[across])
            if templates:
                keep |= trips.isin(templates)
            return keep

    feed = {
        table: frequencies
        if table == "frequencies"
        else _read_table(source, table, keep_stop_times if table == "stop_times" else None)
        if shapes or table != "shapes"
        else pd.DataFrame()
        for table in GTFS_TABLES
    }
    split_trips = in_pieces & blank_trips
    if split_trips:  # a trip with blanks across two chunks, its span unknown: read it again
        stop_times = feed["stop_times"]
        whole = _read_table(
            source, "stop_times", lambda chunk: chunk["trip_id"].astype(str).isin(split_trips)
        )
        times = _stop_time(whole, "arrival_time")
        trips = whole["trip_id"].astype(str)
        span = gtfs_time_to_minutes(times).groupby(trips).agg(["min", "max"]).dropna()
        across = span.index[_spans_cross(span["min"].to_numpy(), span["max"].to_numpy(), window)]
        keep = trips.isin(across) | _window_mask(times, window)
        if templates:
            keep |= trips.isin(templates)
        whole = whole.loc[keep]
        feed["stop_times"] = pd.concat(
            [stop_times.loc[~stop_times["trip_id"].astype(str).isin(split_trips)], whole],
            ignore_index=True,
        )

    if require_core_tables:
        missing = [table for table in REQUIRED_TABLES if feed[table].empty]
        if missing:
            raise ValueError(f"Missing required GTFS table(s) in {source}: {', '.join(missing)}")

    feed = _coerce_types(feed)
    if not feed["stop_times"].empty:
        feed["stop_times"] = interpolate_stop_times(feed["stop_times"])
        feed = expand_frequencies(feed)
        if window is not None:
            feed["stop_times"] = filter_stop_times_by_window(feed["stop_times"], window)
    return feed


def _gtfs_text(table: pd.DataFrame) -> pd.DataFrame:
    """A table as GTFS text: no geometry, and whole numbers without a decimal point."""
    table = pd.DataFrame(table).drop(columns="geometry", errors="ignore")
    for column in table.columns:
        values = table[column]
        if pd.api.types.is_float_dtype(values):
            present = values.dropna()
            if len(present) and np.equal(np.mod(present, 1), 0).all():
                table[column] = values.astype("Int64")
    return table


def write_feed(feed: Feed, path: str | Path) -> Path:
    """Write a feed (as :func:`read_feed` returns) as a GTFS ZIP archive at ``path``.

    Every non-empty table is written as ``<name>.txt``; the ``geometry`` of the stops is
    left out, and numbers read as decimals (``stop_sequence``) are written whole. The same
    feed always gives the same bytes. Returns the path.
    """
    from zipfile import ZIP_DEFLATED, ZipInfo

    path = Path(path)
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        for name, table in feed.items():
            if isinstance(table, pd.DataFrame) and not table.empty:
                # a fixed date: the same feed gives the same bytes
                entry = ZipInfo(f"{name}.txt", date_time=(1980, 1, 1, 0, 0, 0))
                entry.compress_type = ZIP_DEFLATED
                archive.writestr(entry, _gtfs_text(table).to_csv(index=False))
    return path


def _blank(values: pd.Series) -> pd.Series:
    return values.isna() | values.astype(str).str.strip().eq("")


def minutes_to_gtfs_time(minutes) -> pd.Series:
    """Minutes after midnight to GTFS ``HH:MM:SS`` times (hours may exceed 24), to the second.

    Accepts a number or a Series; NaN gives a missing value.
    """
    scalar = np.isscalar(minutes)
    values = pd.Series([minutes] if scalar else minutes, dtype=float)
    seconds = (values * 60).round()
    known = seconds.notna()
    whole = seconds[known].astype(np.int64)
    text = (
        (whole // 3600).astype(str).str.zfill(2)
        + ":"
        + (whole % 3600 // 60).astype(str).str.zfill(2)
        + ":"
        + (whole % 60).astype(str).str.zfill(2)
    )
    out = pd.Series(pd.NA, index=values.index, dtype=object)
    out[known.to_numpy()] = text.to_numpy()
    return out.iloc[0] if scalar else out


def interpolate_stop_times(stop_times: pd.DataFrame) -> pd.DataFrame:
    """Fill the stop times left blank (stops that are not timepoints) by interpolation.

    GTFS lets a feed give times only at timepoints. The blank ones are interpolated between
    the nearest timed stops of the same trip, by ``shape_dist_traveled`` when the trip has it
    at every stop, otherwise by stop order. Blanks with no timed stop after them (or before)
    in the trip stay blank.
    """
    if stop_times.empty or not {"arrival_time", "departure_time"} <= set(stop_times):
        return stop_times
    both_blank = _blank(stop_times["arrival_time"]) & _blank(stop_times["departure_time"])
    if not both_blank.any():
        return stop_times
    trips = stop_times.loc[both_blank, "trip_id"].unique()
    rows = stop_times["trip_id"].isin(trips)
    part = stop_times.loc[rows].sort_values(["trip_id", "stop_sequence"])

    position = part.groupby("trip_id").cumcount().astype(float)
    if "shape_dist_traveled" in part:
        distance = pd.to_numeric(part["shape_dist_traveled"], errors="coerce")
        complete = distance.notna().groupby(part["trip_id"]).transform("all")
        position = position.where(~complete, distance)
    # Trips one after the other on one axis, so that a single interpolation covers them all.
    order = part["trip_id"].map({trip: i for i, trip in enumerate(pd.unique(part["trip_id"]))})
    span = float(position.max()) + 1.0 if len(position) else 1.0
    axis = (order * span + position).to_numpy()

    times = gtfs_time_to_minutes(_stop_time(part, "arrival_time")).to_numpy()
    known = ~np.isnan(times)
    filled = times.copy()
    if known.sum() >= 2:
        filled[~known] = np.interp(axis[~known], axis[known], times[known])
    # Only between timed stops of the same trip.
    anchor = pd.Series(np.where(known, part["trip_id"].to_numpy(), None), index=part.index)
    same_trip = anchor.ffill().eq(part["trip_id"]) & anchor.bfill().eq(part["trip_id"])
    filled = np.where(known | same_trip.to_numpy(), filled, np.nan)

    blank = both_blank.loc[part.index].to_numpy() & ~np.isnan(filled)
    text = minutes_to_gtfs_time(pd.Series(filled[blank], index=part.index[blank]))
    out = stop_times.copy()
    out.loc[text.index, "arrival_time"] = text
    out.loc[text.index, "departure_time"] = text
    return out


def expand_frequencies(feed: Feed) -> dict[str, pd.DataFrame]:
    """Replace the trips of ``frequencies.txt`` with one trip per departure.

    A trip listed in ``frequencies.txt`` is a template: it runs every ``headway_secs`` from
    ``start_time`` to before ``end_time``, with the template's times shifted to each
    departure. The copies have IDs ``<trip_id>#<HH:MM:SS>``. Returns a new feed with an
    empty ``frequencies`` table; feeds without one are returned unchanged.
    """
    feed = dict(feed)
    frequencies = feed.get("frequencies", pd.DataFrame())
    needed = {"trip_id", "start_time", "end_time", "headway_secs"}
    if frequencies.empty or not needed <= set(frequencies):
        return feed
    frequencies = frequencies.assign(
        trip_id=frequencies["trip_id"].astype(str),
        start=gtfs_time_to_minutes(frequencies["start_time"]),
        end=gtfs_time_to_minutes(frequencies["end_time"]),
        headway=pd.to_numeric(frequencies["headway_secs"], errors="coerce") / 60.0,
    ).dropna(subset=["start", "end", "headway"])
    frequencies = frequencies.loc[
        frequencies["headway"].gt(0) & frequencies["end"].gt(frequencies["start"])
    ]

    stop_times = feed["stop_times"]
    is_template = stop_times["trip_id"].astype(str).isin(set(frequencies["trip_id"]))
    template = stop_times.loc[is_template].sort_values(["trip_id", "stop_sequence"]).copy()
    template["trip_id"] = template["trip_id"].astype(str)
    arrival = gtfs_time_to_minutes(_stop_time(template, "arrival_time"))
    departure = gtfs_time_to_minutes(_stop_time(template, "departure_time"))
    first = departure.groupby(template["trip_id"]).transform("first")
    template["_arr"] = arrival - first
    template["_dep"] = departure - first

    counts = np.ceil((frequencies["end"] - frequencies["start"]) / frequencies["headway"]).astype(
        int
    )
    starts = frequencies.loc[frequencies.index.repeat(counts), ["trip_id", "start", "headway"]]
    starts["_t0"] = starts["start"] + starts.groupby(level=0).cumcount() * starts["headway"]
    starts["_new"] = starts["trip_id"] + "#" + minutes_to_gtfs_time(starts["_t0"]).to_numpy()
    starts = starts[["trip_id", "_t0", "_new"]].drop_duplicates("_new")

    copies = starts.merge(template, on="trip_id")
    copies["arrival_time"] = minutes_to_gtfs_time(copies["_t0"] + copies["_arr"]).to_numpy()
    copies["departure_time"] = minutes_to_gtfs_time(copies["_t0"] + copies["_dep"]).to_numpy()
    copies["trip_id"] = copies["_new"]
    copies = copies[stop_times.columns]

    trips = feed["trips"]
    template_trips = trips.loc[trips["trip_id"].astype(str).isin(set(starts["trip_id"]))].copy()
    template_trips["trip_id"] = template_trips["trip_id"].astype(str)
    new_trips = starts[["trip_id", "_new"]].merge(template_trips, on="trip_id")
    new_trips = new_trips.assign(trip_id=new_trips["_new"])[trips.columns]

    templates = set(frequencies["trip_id"])
    feed["trips"] = pd.concat(
        [trips.loc[~trips["trip_id"].astype(str).isin(templates)], new_trips], ignore_index=True
    )
    feed["stop_times"] = pd.concat([stop_times.loc[~is_template], copies], ignore_index=True)
    feed["frequencies"] = pd.DataFrame()
    return feed


def gtfs_time_to_minutes(times):
    """GTFS 'HH:MM:SS' times (hours may exceed 24) to minutes after midnight.

    Accepts a string or a pandas Series; invalid values become NaN.
    """
    series = pd.Series([times]) if np.isscalar(times) or times is None else pd.Series(times)
    # a timetable repeats a few thousand times millions of times: parse each once
    codes, uniques = pd.factorize(series, use_na_sentinel=True)
    parts = pd.Series(uniques, dtype=object).astype(str).str.strip().str.split(":", expand=True)
    if parts.shape[1] != 3:
        parsed = np.full(len(uniques), np.nan)
    else:
        parts = parts.apply(pd.to_numeric, errors="coerce")
        parsed = (parts[0] * 60 + parts[1] + parts[2] / 60).to_numpy(dtype=float)
    parsed = np.append(parsed, np.nan)  # code -1: missing
    minutes = pd.Series(parsed[codes], index=series.index)
    if np.isscalar(times) or times is None:
        return float(minutes.iloc[0])
    return minutes


def window_hours(time_window: TimeWindow | None) -> float:
    """Length of a GTFS time window in hours (24 without a window); wraps past midnight."""
    if not time_window:
        return 24.0
    start, end = (gtfs_time_to_minutes(value) for value in time_window)
    if np.isnan(start) or np.isnan(end):
        raise ValueError(f"Invalid GTFS time window: {time_window}")
    minutes = end - start if end > start else end + 24 * 60 - start
    return minutes / 60.0


def _stop_time(stop_times: pd.DataFrame, column: str) -> pd.Series:
    """``column`` of the stop times, falling back to the other of arrival/departure where blank
    (GTFS allows both blank at stops that are not timepoints, but most feeds fill one)."""
    other = "departure_time" if column == "arrival_time" else "arrival_time"
    times = stop_times[column]
    if other in stop_times:
        times = times.where(times.notna() & times.astype(str).str.strip().ne(""), stop_times[other])
    return times


def _spans_cross(first: np.ndarray, last: np.ndarray, time_window: TimeWindow) -> np.ndarray:
    """Whether each span of minutes, ``first`` to ``last``, meets the window (any day)."""
    start, end = (gtfs_time_to_minutes(value) % (24 * 60) for value in time_window)

    def inside(minutes):
        minutes = minutes % (24 * 60)
        if end <= start:
            return (minutes >= start) | (minutes < end)
        return (minutes >= start) & (minutes < end)

    # it meets the window when either end is in it, or the window starts within it
    starts_within = start + 24 * 60 * np.ceil((first - start) / (24 * 60)) <= last
    return inside(first) | inside(last) | starts_within


def _window_mask(times: pd.Series, time_window: TimeWindow) -> pd.Series:
    minutes = gtfs_time_to_minutes(times) % (24 * 60)
    start, end = (gtfs_time_to_minutes(value) % (24 * 60) for value in time_window)
    if end <= start:
        return (minutes >= start) | (minutes < end)
    return (minutes >= start) & (minutes < end)


def filter_stop_times_by_window(
    stop_times: pd.DataFrame,
    time_window: TimeWindow | None,
    *,
    time_column: str = "arrival_time",
) -> pd.DataFrame:
    """Keep the stop times whose ``time_column`` falls in ``[start, end)``.

    Times past midnight (e.g. ``25:10:00``) count as the same time of day.
    """
    if not time_window:
        return stop_times.copy()
    if len(time_window) != 2:
        raise ValueError("time_window must be a pair, e.g. ('08:15:00', '09:15:00')")
    if time_column not in stop_times:
        raise KeyError(f"Missing {time_column!r} in stop_times")
    mask = _window_mask(_stop_time(stop_times, time_column), tuple(time_window))
    return stop_times.loc[mask].copy()


def services_for_weekday(feed: Feed, weekday: str) -> set[str] | None:
    """Service IDs running on a weekday according to ``calendar.txt`` (None without one)."""
    weekday = weekday.lower()
    if weekday not in WEEKDAYS:
        raise ValueError(f"weekday must be one of {WEEKDAYS}; got {weekday!r}")
    calendar = feed.get("calendar", pd.DataFrame())
    if calendar.empty or weekday not in calendar:
        return None
    return set(calendar.loc[calendar[weekday].astype(int).eq(1), "service_id"].astype(str))


def services_on_date(feed: Feed, date: dt.date) -> set[str]:
    """Service IDs running on ``date``, from ``calendar`` and ``calendar_dates``.

    ``calendar_dates`` exceptions are applied on top of ``calendar``: type 1 adds a service on
    that date, type 2 removes it. Feeds with only ``calendar_dates`` are supported.
    """
    weekday = WEEKDAYS[date.weekday()]
    ymd = date.strftime("%Y%m%d")
    services: set[str] = set()

    calendar = feed.get("calendar", pd.DataFrame())
    if not calendar.empty and weekday in calendar:
        runs = pd.to_numeric(calendar[weekday], errors="coerce").eq(1)
        start = calendar["start_date"].astype(str)
        end = calendar["end_date"].astype(str)
        services |= set(calendar.loc[runs & start.le(ymd) & end.ge(ymd), "service_id"].astype(str))

    calendar_dates = feed.get("calendar_dates", pd.DataFrame())
    if not calendar_dates.empty:
        today = calendar_dates.loc[calendar_dates["date"].astype(str).eq(ymd)]
        exception = pd.to_numeric(today["exception_type"], errors="coerce")
        services |= set(today.loc[exception.eq(1), "service_id"].astype(str))
        services -= set(today.loc[exception.eq(2), "service_id"].astype(str))
    return services


def busiest_service_date(
    feed: Feed,
    weekday: int | str = "wednesday",
    horizon: int = 60,
) -> dt.date:
    """The ``weekday`` with most running services within ``horizon`` days of the feed start.

    A representative date for analyses that need one service day: it avoids holidays and
    calendar gaps that a fixed date may fall into. ``weekday`` is a name or 0 (Monday) to 6.
    """
    if isinstance(weekday, str):
        weekday = WEEKDAYS.index(weekday.lower())
    starts = []
    calendar = feed.get("calendar", pd.DataFrame())
    if not calendar.empty:
        starts.append(calendar["start_date"].astype(str).min())
    calendar_dates = feed.get("calendar_dates", pd.DataFrame())
    if not calendar_dates.empty:
        starts.append(calendar_dates["date"].astype(str).min())
    if not starts:
        raise ValueError("The feed has neither calendar nor calendar_dates")
    start = dt.datetime.strptime(min(starts), "%Y%m%d").date()
    candidates = [start + dt.timedelta(days=d) for d in range(horizon)]
    candidates = [d for d in candidates if d.weekday() == weekday]
    if not candidates:
        raise ValueError(f"No such weekday within {horizon} days of {start}")
    return max(candidates, key=lambda d: len(services_on_date(feed, d)))


def _calendars(feed: Feed | str | Path) -> Feed:
    if isinstance(feed, Mapping):
        return feed
    source = Path(feed).expanduser().resolve()
    return {table: _read_table(source, table) for table in ("calendar", "calendar_dates")}


def _feed_dates(feed: Feed) -> tuple[dt.date, dt.date]:
    starts, ends = [], []
    calendar = feed.get("calendar", pd.DataFrame())
    if not calendar.empty:
        starts.append(calendar["start_date"].astype(str).min())
        ends.append(calendar["end_date"].astype(str).max())
    calendar_dates = feed.get("calendar_dates", pd.DataFrame())
    if not calendar_dates.empty:
        starts.append(calendar_dates["date"].astype(str).min())
        ends.append(calendar_dates["date"].astype(str).max())
    if not starts:
        raise ValueError("A feed has neither calendar nor calendar_dates")
    return (
        dt.datetime.strptime(min(starts), "%Y%m%d").date(),
        dt.datetime.strptime(max(ends), "%Y%m%d").date(),
    )


def common_service_date(
    feeds: Sequence[Feed | str | Path],
    weekday: int | str = "wednesday",
    *,
    start: dt.date | None = None,
    horizon: int = 60,
) -> dt.date:
    """A ``weekday`` on which every feed runs a full service, to analyse them together.

    Feeds are published for a few weeks or months at a time, so a fixed date falls outside
    them sooner or later. This picks, among the ``weekday`` dates that all feeds cover within
    ``horizon`` days of ``start``, the one on which the feeds run the largest share of their
    services: a holiday, with fewer, loses.

    Parameters
    ----------
    feeds
        Paths of GTFS zips or folders, or feeds from :func:`read_feed`. Only their calendars
        are read.
    weekday
        A name, or 0 (Monday) to 6.
    start
        The first date to consider: by default today, or the latest start of the feeds if
        later. For feeds that have all ended (an archive), the latest start of the feeds;
        when a feed ends before the next ``weekday``, the ``horizon`` days before it ends.
    horizon
        Days after ``start`` to consider.

    Returns
    -------
    datetime.date
    """
    if isinstance(weekday, str):
        weekday = WEEKDAYS.index(weekday.lower())
    calendars = [_calendars(feed) for feed in feeds]
    spans = [_feed_dates(calendar) for calendar in calendars]
    latest_start = max(span[0] for span in spans)
    earliest_end = min(span[1] for span in spans)
    if latest_start > earliest_end:
        raise ValueError(
            f"The feeds do not overlap: one ends on {earliest_end}, another starts on "
            f"{latest_start}"
        )

    def running(first: dt.date, last: dt.date) -> pd.DataFrame:
        candidates = [
            first + dt.timedelta(days=d)
            for d in range((last - first).days + 1)
            if (first + dt.timedelta(days=d)).weekday() == weekday
        ]
        counts = pd.DataFrame(
            [[len(services_on_date(calendar, d)) for calendar in calendars] for d in candidates],
            index=candidates,
            dtype=float,
        )
        return counts.loc[counts.gt(0).all(axis=1)]

    first = max(start or dt.date.today(), latest_start)
    if start is None and first > earliest_end:
        first = latest_start  # feeds of the past: their own dates
    last = min(first + dt.timedelta(days=horizon), earliest_end)
    counts = running(first, last)
    if counts.empty and start is None and first > latest_start:
        # a feed ends within days, before the next such day: the latest days in common
        first, last = max(latest_start, earliest_end - dt.timedelta(days=horizon)), earliest_end
        counts = running(first, last).iloc[::-1]  # the most recent, of those as good
    if counts.empty:
        raise ValueError(
            f"No {WEEKDAYS[weekday]} between {first} and {last} on which every feed runs"
        )
    score = (counts / counts.max()).sum(axis=1)
    return score.idxmax()


def filter_trips_by_services(
    trips: pd.DataFrame,
    stop_times: pd.DataFrame,
    service_ids: set[str] | Sequence[str] | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the trips (and their stop times) of the given service IDs; all if ``None``."""
    if service_ids is None:
        return trips.copy(), stop_times.copy()
    service_ids = {str(service_id) for service_id in service_ids}
    kept = trips.loc[trips["service_id"].astype(str).isin(service_ids)].copy()
    return kept, stop_times.loc[stop_times["trip_id"].isin(kept["trip_id"])].copy()


def _filter_trips_by_id_patterns(
    trips: pd.DataFrame,
    stop_times: pd.DataFrame,
    patterns: Sequence[str] | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not patterns:
        return trips.copy(), stop_times.copy()
    regex = "|".join(str(pattern) for pattern in patterns)
    kept = trips.loc[trips["trip_id"].astype(str).str.contains(regex, case=False, na=False)].copy()
    return kept, stop_times.loc[stop_times["trip_id"].isin(kept["trip_id"])].copy()


def drop_one_stop_trips(
    trips: pd.DataFrame, stop_times: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove the trips with fewer than two stop times."""
    sizes = stop_times.groupby("trip_id").size()
    valid = sizes.index[sizes.gt(1)]
    return (
        trips.loc[trips["trip_id"].isin(valid)].copy(),
        stop_times.loc[stop_times["trip_id"].isin(valid)].copy(),
    )


def _service_ids(
    feed: Feed,
    service_ids: Sequence[str] | None,
    weekday: str | None,
    date: dt.date | None,
) -> set[str] | None:
    if service_ids is not None:
        return set(map(str, service_ids))
    if date is not None:
        return services_on_date(feed, date)
    if weekday is not None:
        return services_for_weekday(feed, weekday)
    return None


def stop_frequencies(stop_times: pd.DataFrame, hours: float = 1.0) -> pd.DataFrame:
    """Trips serving each stop, by route (and direction, when known).

    Returns ``stop_id``, ``route_id``, ``route_type`` (and ``direction_id``), ``trips`` and
    ``freq``, the trips per hour over a window of ``hours``.
    """
    required = {"stop_id", "route_id", "route_type", "trip_id"}
    missing = required - set(stop_times.columns)
    if missing:
        raise KeyError(f"stop_times missing columns: {sorted(missing)}")
    if not hours > 0:
        raise ValueError("hours must be positive")
    keys = ["stop_id", "route_id", "route_type"]
    if "direction_id" in stop_times.columns:
        keys.append("direction_id")
    counts = (
        stop_times.groupby(keys, dropna=False, as_index=False)["trip_id"]
        .nunique()
        .rename(columns={"trip_id": "trips"})
    )
    counts["freq"] = counts["trips"] / hours
    return counts


def _with_trip_durations(trips: pd.DataFrame, stop_times: pd.DataFrame) -> pd.DataFrame:
    """Trips with ``duration`` (minutes, first departure to last arrival)."""
    ordered = stop_times.sort_values(["trip_id", "stop_sequence"])
    first = ordered.groupby("trip_id")["departure_time"].first()
    last = ordered.groupby("trip_id")["arrival_time"].last()
    duration = gtfs_time_to_minutes(last) - gtfs_time_to_minutes(first.reindex(last.index))
    duration = duration.where(duration >= 0, duration + 24 * 60).rename("duration")
    trips = trips.merge(duration, left_on="trip_id", right_index=True, how="inner")
    return _with_whole_patterns(trips, ordered)


CIF_TRIP_ID = r"^[A-Z]?([A-Z]\d{5})\d{12}([PONC])$"
"""Trip IDs made from a CIF schedule: train UID, start and end dates, STP indicator."""


def _drop_superseded_schedules(trips: pd.DataFrame) -> pd.DataFrame:
    """Drop the permanent schedules of trains that run an overlay on the same date.

    In the National Rail timetable (CIF) a short-term overlay (STP ``O``, or a new schedule
    ``N``) replaces, on its dates, the permanent schedule (``P``) of the same train. Feeds
    converted from it can keep both, which doubles the trains on those dates. ``trips`` are
    those running on one date; their IDs must all follow ``CIF_TRIP_ID``, or nothing changes.
    """
    if trips.empty:
        return trips
    parts = trips["trip_id"].astype(str).str.extract(CIF_TRIP_ID)
    if parts[0].isna().any():
        return trips
    uid, stp = parts[0], parts[1]
    overlaid = stp.isin(["O", "N"]).groupby(uid).transform("any")
    superseded = overlaid & stp.eq("P")
    if superseded.any():
        warnings.warn(
            f"{int(superseded.sum())} permanent rail schedules replaced by overlays on the "
            "same date were dropped",
            stacklevel=4,
        )
    return trips.loc[~superseded]


def _pattern_keys(trips: pd.DataFrame) -> list[str]:
    return [key for key in ("route_id", "direction_id", "shape_id") if key in trips.columns]


def _with_whole_patterns(trips: pd.DataFrame, stop_times: pd.DataFrame) -> pd.DataFrame:
    """Trips with ``pattern`` (their stops, in order) and ``whole`` (the pattern they belong to).

    The time window keeps only the stop times inside it, and the study area only the stops
    inside it, so a trip can show part of its stops. Its ``whole`` is the longest pattern of
    its route, direction and shape that contains its own; it takes the mean duration of the
    trips that run that whole pattern, when there are any.
    """
    patterns = (
        stop_times.groupby("trip_id")["stop_id"]
        .agg(lambda ids: "|" + "|".join(map(str, ids)) + "|")
        .rename("pattern")
    )
    trips = trips.merge(patterns, left_on="trip_id", right_index=True, how="left")
    keys = _pattern_keys(trips)
    whole = pd.Series(index=trips.index, dtype=object)
    for _, group in trips.groupby(keys, dropna=False):
        unique = group["pattern"].dropna().drop_duplicates()
        longest_first = unique.loc[unique.str.len().sort_values(ascending=False).index]
        containers: list[str] = []
        mapping: dict[str, str] = {}
        for pattern in longest_first:
            container = next((entry for entry in containers if pattern in entry), None)
            if container is None:
                containers.append(pattern)
                container = pattern
            mapping[pattern] = container
        whole.loc[group.index] = group["pattern"].map(mapping)
    trips["whole"] = whole
    partial = trips["whole"].ne(trips["pattern"]) & trips["pattern"].notna()
    if partial.any():
        groups = [trips[key] for key in keys] + [trips["whole"]]
        whole_duration = trips["duration"].where(~partial).groupby(groups, dropna=False)
        filled = whole_duration.transform("mean")[partial]
        trips.loc[partial, "duration"] = filled.fillna(trips.loc[partial, "duration"])
    return trips


def _geometries_from_stops(trips: pd.DataFrame, stop_times: pd.DataFrame) -> pd.DataFrame:
    """Trip geometries from stop to stop, each trip drawn along its whole pattern."""
    points = stop_times[["trip_id", "stop_sequence", "geometry"]].dropna(subset=["geometry"])
    points = points.sort_values(["trip_id", "stop_sequence"])
    lines = points.groupby("trip_id")["geometry"].agg(list)
    lines = lines[lines.str.len().gt(1)].map(LineString).rename("line")
    trips = trips.merge(lines, left_on="trip_id", right_index=True, how="left")
    keys = [*_pattern_keys(trips), "whole"]
    runs_whole = trips.loc[trips["pattern"].eq(trips["whole"]) & trips["line"].notna()]
    drawn = runs_whole.drop_duplicates(keys)[[*keys, "line"]].rename(columns={"line": "geometry"})
    trips = trips.merge(drawn, on=keys, how="left")
    trips["geometry"] = trips["geometry"].fillna(trips["line"])
    return trips.dropna(subset=["geometry"]).drop(columns="line")


SHAPE_REPAIR_CRS = (
    "EPSG:3003",  # Monte Mario / Italy zone 1
    "EPSG:3004",  # Monte Mario / Italy zone 2
    "EPSG:27700",  # British National Grid
    "EPSG:2154",  # RGF93 / Lambert-93
    "EPSG:3857",  # Web Mercator
    "EPSG:3035",  # ETRS89 / LAEA Europe
    *(f"EPSG:{code}" for code in range(25828, 25839)),  # ETRS89 / UTM 28N-38N
    *(f"EPSG:{code}" for code in range(32628, 32639)),  # WGS 84 / UTM 28N-38N
)
"""Projected systems whose metres feeds have mistaken their shapes' degrees for."""


def _repair_shapes(shapes: pd.DataFrame, stops: pd.DataFrame, pad: float = 0.05) -> pd.DataFrame:
    """Repair, or leave out, the shapes lying away from the feed's stops."""
    xs = stops.geometry.map(lambda point: point.x)
    ys = stops.geometry.map(lambda point: point.y)
    xmin, xmax, ymin, ymax = xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad

    def inside(lon, lat):
        return (lon >= xmin) & (lon <= xmax) & (lat >= ymin) & (lat <= ymax)

    outside = ~inside(shapes["shape_pt_lon"], shapes["shape_pt_lat"])
    broken = shapes.loc[outside, "shape_id"].unique()
    if not len(broken):
        return shapes
    rows = shapes["shape_id"].isin(broken)
    lon, lat = (
        shapes.loc[rows, "shape_pt_lon"].to_numpy(),
        shapes.loc[rows, "shape_pt_lat"].to_numpy(),
    )
    for crs in SHAPE_REPAIR_CRS:
        x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
        if inside(x, y).all():
            shapes.loc[rows, "shape_pt_lon"] = x
            shapes.loc[rows, "shape_pt_lat"] = y
            warnings.warn(
                f"{len(broken)} shapes had degrees converted as if they were {crs} metres; "
                "the conversion was undone",
                stacklevel=5,
            )
            return shapes
    warnings.warn(
        f"{len(broken)} shapes lie away from the feed's stops and were ignored; "
        "their trips are drawn from stop to stop",
        stacklevel=5,
    )
    return shapes.loc[~rows]


def _geometries_from_shapes(
    trips: pd.DataFrame, shapes: pd.DataFrame, stops: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Trip geometries from ``shapes.txt``.

    With ``stops``, shapes with a point farther than about 5 km (0.05 degrees) outside the
    stops' bounding box are checked. When their coordinates are degrees that were converted
    as if they were metres of a projected system (`SHAPE_REPAIR_CRS`), the conversion is
    undone; otherwise they are left out, and their trips drawn from stop to stop.
    """
    if shapes.empty or "shape_id" not in trips:
        return pd.DataFrame(columns=[*trips.columns, "geometry"])
    shapes = shapes.dropna(subset=["shape_pt_lon", "shape_pt_lat", "shape_pt_sequence"]).copy()
    if stops is not None and len(stops):
        shapes = _repair_shapes(shapes, stops)
    if shapes.empty:
        return pd.DataFrame(columns=[*trips.columns, "geometry"])
    shapes["geometry"] = gpd.points_from_xy(shapes["shape_pt_lon"], shapes["shape_pt_lat"])
    shapes = shapes.sort_values(["shape_id", "shape_pt_sequence"])
    lines = shapes.groupby("shape_id")["geometry"].agg(list)
    lines = lines[lines.str.len().gt(1)].map(LineString).rename("geometry")
    return trips.merge(lines, left_on="shape_id", right_index=True, how="inner")


def _route_geometries(
    trips: pd.DataFrame, routes: pd.DataFrame, hours: float, stop_times: pd.DataFrame
) -> gpd.GeoDataFrame:
    """One row per route variant, with its trips in the window and its frequency.

    ``freq`` is the median, over the variant's stops, of the trips passing each stop in the
    window, per hour. Counting the trips with any stop in the window would also count those
    that started long before it or end soon after, and overstate the frequency by
    (window + trip duration) / window.
    """
    columns = ["route_id", "trips", "freq", "duration", "geometry"]
    if trips.empty:
        return gpd.GeoDataFrame(columns=columns, geometry="geometry", crs="EPSG:4326")

    trips = trips.copy()
    trips["wkt"] = trips["geometry"].map(lambda geom: geom.wkt)
    keys = ["route_id", "wkt"]
    if "shape_id" in trips.columns:
        keys.insert(1, "shape_id")
    if "direction_id" in trips.columns:
        trips["direction_id"] = trips["direction_id"].fillna("0").astype(str)
        keys.insert(1, "direction_id")

    trips["_variant"] = trips.groupby(keys, dropna=False).ngroup()
    passing = stop_times[["trip_id", "stop_id"]].merge(trips[["trip_id", "_variant"]], on="trip_id")
    per_stop = passing.groupby(["_variant", "stop_id"])["trip_id"].nunique()
    variants = (
        trips.groupby([*keys, "_variant"], dropna=False, as_index=False)
        .agg(trips=("trip_id", "nunique"), duration=("duration", "mean"))
        .merge(routes, on="route_id", how="left")
    )
    median_passing = per_stop.groupby(level="_variant").median()
    variants["freq"] = variants["_variant"].map(median_passing).fillna(0) / hours
    if "whole" in trips:
        # the stops of the variant, in order: its pattern, when its trips share one; when
        # they stop at different stops (A B D E and A C E on one line), none, and each stop
        # is placed where it is nearest to the line
        single = (
            trips.dropna(subset=["whole"])
            .groupby("_variant")["whole"]
            .agg(lambda patterns: patterns.iloc[0] if patterns.nunique() == 1 else None)
            .dropna()
        )
        variants["pattern"] = variants["_variant"].map(single.str.strip("|"))
    variants = variants.drop(columns="_variant")
    variants["geometry"] = variants["wkt"].map(load_wkt)
    return gpd.GeoDataFrame(variants.drop(columns="wkt"), geometry="geometry", crs="EPSG:4326")


def feed_to_gdfs(
    feed: Feed,
    *,
    crs: str | int | None = None,
    time_window: TimeWindow | None = None,
    weekday: str | None = None,
    date: dt.date | None = None,
    service_ids: Sequence[str] | None = None,
    trip_id_patterns: Sequence[str] | None = None,
    use_shapes: bool = True,
    study_area=None,
    feed_name: str | None = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Routes and stops of a feed, with their service frequency in a time window.

    Parameters
    ----------
    feed:
        A feed as returned by :func:`read_feed`.
    crs:
        CRS of the outputs (projected, for distances in metres); WGS84 if ``None``.
    time_window:
        ``(start, end)`` GTFS times; a stop time counts when its arrival falls in
        ``[start, end)``. ``None`` takes the whole day.
    weekday, date, service_ids:
        The services counted: given IDs, those running on ``date`` (calendar plus
        ``calendar_dates``), or those running on ``weekday`` in ``calendar``. All services
        if none is given.
    trip_id_patterns:
        Regular expressions matched against ``trip_id``, for feeds that encode service days
        in trip IDs rather than in a calendar.
    use_shapes:
        Draw routes from ``shapes.txt`` when available, otherwise from stop to stop.
    study_area:
        A polygon in ``crs``: only stop times at stops inside it are counted.
    feed_name:
        Written to a ``feed`` column of both outputs, to tell feeds apart once combined.

    Returns
    -------
    routes, stops:
        ``routes``: one row per route variant (route, direction, shape) with ``trips`` (with
        a stop in the window), ``freq`` (trips per hour past its stops: the median over
        them), ``duration`` (mean trip minutes), ``pattern`` (its stop IDs in order,
        joined by ``|``) and ``length``. ``stops``: one row per stop, route (and direction) with ``trips`` and
        ``freq``.
    """
    hours = window_hours(time_window)
    feed = dict(feed)
    feed["stop_times"] = interpolate_stop_times(feed["stop_times"])
    feed = expand_frequencies(feed)
    routes = feed["routes"].copy()
    trips = feed["trips"].copy()
    stops = feed["stops"].copy()
    if "stop_name" not in stops:  # optional for some location types
        stops["stop_name"] = stops["stop_id"]
    stop_times = filter_stop_times_by_window(feed["stop_times"], time_window)

    trips = trips.loc[trips["trip_id"].isin(stop_times["trip_id"].unique())]
    trips, stop_times = filter_trips_by_services(
        trips, stop_times, _service_ids(feed, service_ids, weekday, date)
    )
    trips, stop_times = _filter_trips_by_id_patterns(trips, stop_times, trip_id_patterns)
    if date is not None:
        trips = _drop_superseded_schedules(trips)
        stop_times = stop_times.loc[stop_times["trip_id"].isin(trips["trip_id"])]

    route_columns = [
        column
        for column in ["route_id", "route_short_name", "route_long_name", "route_type"]
        if column in routes
    ]
    routes = routes[route_columns]
    trips = trips.merge(routes, on="route_id", how="left")
    trip_columns = [c for c in ["trip_id", "route_id", "route_type", "direction_id"] if c in trips]
    stop_times = stop_times.merge(trips[trip_columns], on="trip_id", how="inner")

    stops_lookup = stops[["stop_id", "stop_name", "geometry"]]
    stop_times = stop_times.merge(stops_lookup, on="stop_id", how="inner")
    if study_area is not None:
        located = gpd.GeoDataFrame(stops_lookup, geometry="geometry", crs="EPSG:4326")
        if crs is not None:
            located = located.to_crs(crs)
        inside = located.loc[located.geometry.within(study_area), "stop_id"].astype(str)
        stop_times = stop_times.loc[stop_times["stop_id"].astype(str).isin(inside)]
        trips = trips.loc[trips["trip_id"].isin(stop_times["trip_id"].unique())]

    trips = _with_trip_durations(trips, stop_times)
    if use_shapes and not feed.get("shapes", pd.DataFrame()).empty and "shape_id" in trips:
        with_geometry = _geometries_from_shapes(trips, feed["shapes"], stops)
        missing = trips.loc[~trips["trip_id"].isin(with_geometry["trip_id"])]
        if len(missing):
            from_stops = _geometries_from_stops(missing, stop_times)
            with_geometry = pd.concat([with_geometry, from_stops], ignore_index=True)
    else:
        with_geometry = _geometries_from_stops(trips, stop_times)

    routes_gdf = _route_geometries(with_geometry, routes, hours, stop_times)
    stops_gdf = stop_frequencies(stop_times, hours).merge(stops_lookup, on="stop_id", how="left")
    stops_gdf = gpd.GeoDataFrame(stops_gdf, geometry="geometry", crs="EPSG:4326")

    if feed_name:
        routes_gdf["feed"] = feed_name
        stops_gdf["feed"] = feed_name
    if crs is not None:
        routes_gdf = routes_gdf.to_crs(crs)
        stops_gdf = stops_gdf.to_crs(crs)
    routes_gdf["length"] = routes_gdf.geometry.length
    return routes_gdf.reset_index(drop=True), stops_gdf.reset_index(drop=True)


def load_feeds(
    paths: Sequence[str | Path],
    *,
    crs: str | int | None = None,
    time_window: TimeWindow | None = None,
    weekday: str | None = None,
    date: dt.date | None = None,
    service_ids_by_feed: Mapping[str, Sequence[str]] | Sequence[Sequence[str]] | None = None,
    trip_id_patterns_by_feed: Mapping[str, Sequence[str]] | Sequence[Sequence[str]] | None = None,
    use_shapes: bool = True,
    study_area=None,
    feed_names: Sequence[str] | None = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Read one or more GTFS feeds and combine their routes and stops (see :func:`feed_to_gdfs`).

    ``feed_names`` default to the file names; the per-feed options are mappings keyed by
    feed name or sequences in the order of ``paths``.
    """
    if feed_names is None:
        feed_names = [Path(path).stem for path in paths]
    if len(feed_names) != len(paths):
        raise ValueError("feed_names must have the same length as paths")

    def per_feed(option, index: int, name: str):
        if option is None:
            return None
        return option[name] if isinstance(option, Mapping) else option[index]

    routes: list[gpd.GeoDataFrame] = []
    stops: list[gpd.GeoDataFrame] = []
    for index, (path, name) in enumerate(zip(paths, feed_names, strict=True)):
        feed_routes, feed_stops = feed_to_gdfs(
            read_feed(path, time_window=time_window, shapes=use_shapes),
            crs=crs,
            time_window=time_window,
            weekday=weekday,
            date=date,
            service_ids=per_feed(service_ids_by_feed, index, name),
            trip_id_patterns=per_feed(trip_id_patterns_by_feed, index, name),
            use_shapes=use_shapes,
            study_area=study_area,
            feed_name=name,
        )
        routes.append(feed_routes)
        stops.append(feed_stops)

    if not routes:
        empty = gpd.GeoDataFrame(geometry=[], crs=crs or "EPSG:4326")
        return empty.copy(), empty.copy()
    return (
        gpd.GeoDataFrame(pd.concat(routes, ignore_index=True), crs=routes[0].crs),
        gpd.GeoDataFrame(pd.concat(stops, ignore_index=True), crs=stops[0].crs),
    )


def _direction_key(values: pd.Series) -> pd.Series:
    """Direction IDs as text ("0", "1"), whether read as numbers or text; missing ones are "0"."""
    numeric = pd.to_numeric(values, errors="coerce")
    as_number = numeric.round().astype("Int64").astype("string")
    return values.astype("string").str.strip().where(numeric.isna(), as_number).fillna("0")


def _stops_along_routes(
    routes: gpd.GeoDataFrame, stops: gpd.GeoDataFrame, max_distance: float
) -> list[list[tuple[float, object]]]:
    """For each route, its stops within ``max_distance``: (position along the line, stop_id)."""
    keys = [key for key in ("feed", "route_id", "direction_id") if key in routes and key in stops]
    stops = stops.to_crs(routes.crs).reset_index(drop=True)
    stop_keys = stops[keys].copy()
    route_keys = routes[keys].copy()
    if "direction_id" in keys:
        stop_keys["direction_id"] = _direction_key(stop_keys["direction_id"])
        route_keys["direction_id"] = _direction_key(route_keys["direction_id"])
    stop_groups = (
        {
            key: group.index.to_numpy()
            for key, group in stop_keys.astype(str).groupby(keys, sort=False)
        }
        if keys
        else {(): stops.index.to_numpy()}
    )

    patterns = routes["pattern"] if "pattern" in routes else None
    out = []
    for position, key in enumerate(route_keys.astype(str).itertuples(index=False, name=None)):
        line = routes.geometry.iloc[position]
        if line is None or line.geom_type != "LineString":
            out.append([])  # left out when the routes are split, as before
            continue
        candidates = stops.loc[stop_groups.get(key, [])]
        near = candidates.loc[candidates.geometry.distance(line) <= max_distance]
        pattern = patterns.iloc[position] if patterns is not None else None
        if isinstance(pattern, str) and pattern:
            located = dict(zip(near["stop_id"].astype(str), near.geometry, strict=False))
            out.append(_stops_in_order(line, pattern.split("|"), located, max_distance))
            continue
        along = sorted(
            zip(line.project(near.geometry), near["stop_id"], strict=True), key=lambda x: x[0]
        )
        out.append(_close_loop(line, along, near, max_distance))
    return out


def _stops_in_order(line, stop_ids: list[str], located: dict, max_distance: float) -> list:
    """The stops of a pattern along its line, each at its first passage after the last one.

    Projecting each stop on the whole line would place a stop served twice (a loop, a
    route that comes back along the same street) at one of its passages only; following
    the pattern places each call in turn.
    """
    along: list[tuple[float, object]] = []
    position = 0.0
    for stop_id in stop_ids:
        point = located.get(stop_id)
        if point is None or position >= line.length:
            continue
        rest = substring(line, position, line.length)
        if rest.is_empty or rest.geom_type != "LineString":
            continue
        reach = rest.intersection(point.buffer(max_distance))
        pieces = [
            piece
            for piece in getattr(reach, "geoms", [reach])
            if not piece.is_empty and piece.geom_type == "LineString"
        ]
        if not pieces:
            continue  # passed already, or too far from the rest of the line
        first = min(pieces, key=lambda piece: rest.project(Point(piece.coords[0])))
        position = position + rest.project(first.interpolate(first.project(point)))
        along.append((position, stop_id))
    return along


def _close_loop(line, along: list, near: gpd.GeoDataFrame, max_distance: float) -> list:
    """On a circular route, the stop at the start is also its last stop.

    A stop projects once on a line, at its first passage: on a route that ends where it
    starts, the stop there would only open it, and the last segment would be lost.
    """
    if len(along) < 2 or line.length <= 2 * max_distance:
        return along
    start, end = Point(line.coords[0]), Point(line.coords[-1])
    if start.distance(end) > max_distance:
        return along
    position, stop_id = along[0]
    point = near.geometry[near["stop_id"].eq(stop_id)].iloc[0]
    if position <= max_distance and point.distance(end) <= max_distance and along[-1][1] != stop_id:
        along = [*along, (line.length, stop_id)]
    return along


def split_routes_at_stops(
    routes_gdf: gpd.GeoDataFrame,
    stops_gdf: gpd.GeoDataFrame | None = None,
    *,
    max_distance: float = 50.0,
) -> gpd.GeoDataFrame:
    """Split routes into one segment per pair of consecutive stops.

    The stops of a route are those of ``stops_gdf`` (as returned by :func:`load_feeds`) with
    its ``route_id`` (and ``direction_id`` and ``feed``, when both have them) within
    ``max_distance`` of its line, in their order along it. Without ``stops_gdf``, the
    vertices of the line stand for the stops, as in routes drawn from stop to stop
    (``use_shapes=False``). Routes from :func:`load_feeds` carry their ``pattern`` (the
    stop IDs in order, joined by ``|``): their stops are placed in that order, each at its
    first passage after the previous one, so that loops and routes that serve a stop twice
    keep every call. Without it, each stop is placed where it is nearest to the line; on a
    circular route, the stop where it starts is then also its last.

    Each segment keeps the route's columns, plus ``route_index`` (the route's position in
    ``routes_gdf``), ``seq`` (the segment's position along the route), ``from_stop`` and
    ``to_stop``, ``route_length``, ``length`` and, when the route has a ``duration``,
    ``time``: minutes, the duration prorated by length between the first and last stops.
    The ``duration`` of :func:`load_feeds` covers the stops in its study area and time
    window, so ``stops_gdf`` should come from the same call. GTFS times are in whole
    minutes: a duration of 0 counts as half a minute.
    """
    if routes_gdf.empty:
        return routes_gdf.copy()
    routes = routes_gdf.reset_index(drop=True)
    along_routes = None
    if stops_gdf is not None:
        along_routes = _stops_along_routes(routes, stops_gdf, max_distance)

    has_duration = "duration" in routes
    durations = (
        pd.to_numeric(routes["duration"], errors="coerce").to_numpy()
        if has_duration
        else np.full(len(routes), np.nan)
    )
    parts: dict[str, list] = {
        key: [] for key in ("route_index", "seq", "from_stop", "to_stop", "route_length")
    }
    parts.update(geometry=[], length=[], time=[])
    for index, line in enumerate(routes.geometry):
        if line is None or line.is_empty or line.geom_type != "LineString":
            continue
        if along_routes is None:
            along = [(line.project(Point(xy)), None) for xy in line.coords]
        else:
            along = along_routes[index]
        pairs = [
            (start, end, from_stop, to_stop)
            for (start, from_stop), (end, to_stop) in zip(along[:-1], along[1:], strict=True)
            if end - start > 1e-6  # not two stops at the same point
        ]
        if not pairs:
            continue
        span = along[-1][0] - along[0][0]
        duration = max(durations[index], 0.5)  # 0: under a minute
        timed = has_duration and pd.notna(durations[index]) and span > 0
        cuts = _cut_line(line, [(start, end) for start, end, _, _ in pairs])
        for seq, ((start, end, from_stop, to_stop), piece) in enumerate(
            zip(pairs, cuts, strict=True)
        ):
            parts["route_index"].append(index)
            parts["seq"].append(seq)
            parts["from_stop"].append(from_stop)
            parts["to_stop"].append(to_stop)
            parts["route_length"].append(line.length)
            parts["geometry"].append(piece)
            parts["length"].append(end - start)
            parts["time"].append((end - start) * duration / span if timed else np.nan)
    if not parts["geometry"]:
        return gpd.GeoDataFrame(columns=routes_gdf.columns, geometry="geometry", crs=routes_gdf.crs)
    attributes = pd.DataFrame(routes.drop(columns="geometry")).iloc[parts["route_index"]]
    segments = attributes.reset_index(drop=True)
    for key in ("route_index", "seq", "from_stop", "to_stop", "route_length"):
        segments[key] = parts[key]
    segments["geometry"] = parts["geometry"]
    segments["length"] = parts["length"]
    if not np.isnan(np.asarray(parts["time"], dtype=float)).all():
        segments["time"] = parts["time"]
    order = list(dict.fromkeys([*routes.columns, *segments.columns]))
    return gpd.GeoDataFrame(segments[order], geometry="geometry", crs=routes_gdf.crs)


def _cut_line(line: LineString, cuts: list[tuple[float, float]]) -> list[LineString]:
    """The pieces of ``line`` between each pair of distances along it (as ``substring``)."""
    coords = np.asarray(line.coords)[:, :2]
    steps = np.hypot(*np.diff(coords, axis=0).T)
    cumulative = np.r_[0.0, np.cumsum(steps)]

    def point_at(distance: float) -> np.ndarray:
        k = int(np.clip(np.searchsorted(cumulative, distance, side="right") - 1, 0, len(steps) - 1))
        share = (distance - cumulative[k]) / steps[k] if steps[k] > 0 else 0.0
        return coords[k] + min(max(share, 0.0), 1.0) * (coords[k + 1] - coords[k])

    pieces = []
    for start, end in cuts:
        first = np.searchsorted(cumulative, start, side="right")
        last = np.searchsorted(cumulative, end, side="left")
        pieces.append(LineString(np.vstack([point_at(start), coords[first:last], point_at(end)])))
    return pieces
