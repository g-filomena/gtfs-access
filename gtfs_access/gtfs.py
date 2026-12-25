"""Functions for reading GTFS feeds and their calendars, and for extracting routes and stops."""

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
    """Read a GTFS table as text. When ``keep`` is provided, read it in chunks and filter the rows."""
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
    """Read a GTFS feed from a ZIP archive or from an unzipped folder.

    Parameters
    ----------
    path:
        The path of the GTFS ``.zip`` archive, or of the folder that contains the ``*.txt``
        files.
    time_window:
        When provided, only the stop times with an arrival in ``[start, end)`` are kept. They are
        filtered while reading the file, so that large feeds fit in memory (the buses of a city
        can have tens of millions of stop times). The results for this window are the same as
        with the whole feed.
    require_core_tables:
        When ``True``, an error is raised if routes, trips, stops or stop_times are missing.
    shapes:
        When ``False``, ``shapes.txt`` is not read and ``shapes`` is empty. This is often the
        largest table (millions of points in a national feed).

    Returns
    -------
    dict[str, pandas.DataFrame]
        One DataFrame for each GTFS table. The optional tables that are missing are returned as
        empty DataFrames. The stops have a ``geometry`` column with points in WGS84. The times
        that are blank at stops that are not timepoints are interpolated
        (:func:`interpolate_stop_times`). The trips of ``frequencies.txt`` are converted into one
        trip per departure (:func:`expand_frequencies`); for this reason, ``frequencies`` is
        returned empty.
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
    """Convert a table to GTFS text: without geometry, and with whole numbers without decimal point."""
    table = pd.DataFrame(table).drop(columns="geometry", errors="ignore")
    for column in table.columns:
        values = table[column]
        if pd.api.types.is_float_dtype(values):
            present = values.dropna()
            if len(present) and np.equal(np.mod(present, 1), 0).all():
                table[column] = values.astype("Int64")
    return table


def write_feed(feed: Feed, path: str | Path) -> Path:
    """Write a feed, as returned by :func:`read_feed`, to a GTFS ZIP archive at ``path``.

    Each table that is not empty is written as ``<name>.txt``. The ``geometry`` of the stops is
    not included, and the numbers that were read as decimals (``stop_sequence``) are written as
    whole numbers. The same feed always generates the same bytes. The function returns the path.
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
    """Convert minutes after midnight to GTFS ``HH:MM:SS`` times, rounded to the second.

    The hours may exceed 24. The function accepts a number or a Series; NaN results in a missing
    value.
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
    """Fill the stop times that are blank (stops that are not timepoints) by interpolation.

    In GTFS, the times are only required at timepoints. The blank ones are interpolated between
    the nearest stops of the same trip that have a time. The interpolation is based on
    ``shape_dist_traveled``, when the trip has it at every stop, otherwise on the order of the
    stops. The blank times that are not both preceded and followed by a stop with a time remain
    blank.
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

    A trip listed in ``frequencies.txt`` is a template. It runs every ``headway_secs`` from
    ``start_time`` until before ``end_time``, and its times are shifted to each departure. The
    IDs of the new trips have the form ``<trip_id>#<HH:MM:SS>``. The function returns a new feed
    with an empty ``frequencies`` table. The feeds without this table are returned unchanged.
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
    """Convert GTFS 'HH:MM:SS' times to minutes after midnight. The hours may exceed 24.

    The function accepts a string or a pandas Series; invalid values become NaN.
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
    """Return the length of a GTFS time window in hours (24 without a window), also across midnight."""
    if not time_window:
        return 24.0
    start, end = (gtfs_time_to_minutes(value) for value in time_window)
    if np.isnan(start) or np.isnan(end):
        raise ValueError(f"Invalid GTFS time window: {time_window}")
    minutes = end - start if end > start else end + 24 * 60 - start
    return minutes / 60.0


def _stop_time(stop_times: pd.DataFrame, column: str) -> pd.Series:
    """Return ``column`` (arrival or departure) of the stop times, or the other one where blank.

    GTFS allows both to be blank at stops that are not timepoints, but most feeds provide at
    least one.
    """
    other = "departure_time" if column == "arrival_time" else "arrival_time"
    times = stop_times[column]
    if other in stop_times:
        times = times.where(times.notna() & times.astype(str).str.strip().ne(""), stop_times[other])
    return times


def _spans_cross(first: np.ndarray, last: np.ndarray, time_window: TimeWindow) -> np.ndarray:
    """Check whether each interval of minutes, ``first`` to ``last``, meets the window."""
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
    """Keep the stop times whose ``time_column`` is in ``[start, end)``.

    The times past midnight (e.g. ``25:10:00``) are considered as the same time of day.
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
    """Return the IDs of the services that run on a weekday, from ``calendar.txt``, or None."""
    weekday = weekday.lower()
    if weekday not in WEEKDAYS:
        raise ValueError(f"weekday must be one of {WEEKDAYS}; got {weekday!r}")
    calendar = feed.get("calendar", pd.DataFrame())
    if calendar.empty or weekday not in calendar:
        return None
    return set(calendar.loc[calendar[weekday].astype(int).eq(1), "service_id"].astype(str))


def services_on_date(feed: Feed, date: dt.date) -> set[str]:
    """Return the IDs of the services that run on ``date``.

    The function uses ``calendar`` and ``calendar_dates``. The exceptions in ``calendar_dates``
    are applied to ``calendar``: type 1 adds a service on that date, while type 2 removes it. The
    feeds that only include ``calendar_dates`` are also supported.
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
    """Return the ``weekday`` with the highest number of services.

    The function considers the dates within ``horizon`` days of the feed start. This date can be
    used when the analysis requires one representative day. In fact, a fixed date may be a
    holiday or fall into a gap of the calendar. ``weekday`` is a name or a number from 0 (Monday)
    to 6.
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
    """Return a ``weekday`` on which every feed runs a full service, to analyse the feeds together.

    Feeds are usually published for a few weeks or months; therefore, a fixed date is sooner or
    later outside their calendars. The function considers the dates, on the given ``weekday``,
    that all the feeds cover within ``horizon`` days of ``start``. Among these, it returns the
    one on which the feeds run the largest share of their services, so that holidays are avoided.

    When ``start`` is not provided, the remaining dates of a feed may all be holidays (e.g. in
    the last week of December). In this case, if any feed runs less than half of its usual
    services, the function returns the most recent date with a full service, among the
    ``horizon`` days before.

    Parameters
    ----------
    feeds
        The paths of the GTFS zips or folders, or the feeds returned by :func:`read_feed`. Only
        their calendars are read.
    weekday
        A name, or a number from 0 (Monday) to 6.
    start
        The first date to consider. By default, this is today, or the latest start of the feeds
        when it comes later. When all the feeds have ended (e.g. in an archive), the latest start
        of the feeds is used. When a feed ends before the next ``weekday``, the ``horizon`` days
        before its end are considered.
    horizon
        The number of days to consider after ``start``.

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

    def fullest(counts: pd.DataFrame) -> dt.date:
        return (counts / counts.max()).sum(axis=1).idxmax()

    date = fullest(counts)
    if start is None and first > latest_start:
        # the days left in a feed may all be holidays (the last week of December)
        since = max(latest_start, first - dt.timedelta(days=horizon))
        past = running(since, first - dt.timedelta(days=1)).iloc[::-1]  # the most recent first
        if not past.empty and (counts.loc[date] / past.max()).min() < 0.5:
            date = fullest(past)
    return date


def filter_trips_by_services(
    trips: pd.DataFrame,
    stop_times: pd.DataFrame,
    service_ids: set[str] | Sequence[str] | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the trips (and their stop times) of the given service IDs, or all of them when ``None``."""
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
    """Compute the number of trips that serve each stop, by route (and direction, when available).

    The function returns ``stop_id``, ``route_id``, ``route_type`` (and ``direction_id``),
    ``trips`` and ``freq``, that is, the trips per hour over a window of ``hours``.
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
    """Add to the trips their ``duration`` (minutes from the first departure to the last arrival)."""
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
    """Drop the permanent schedules of the trains that run an overlay on the same date.

    In the National Rail timetable (CIF), a short-term overlay (STP ``O``, or a new schedule
    ``N``) replaces the permanent schedule (``P``) of the same train on certain dates. The feeds
    converted from this timetable may include both, so that the trains on those dates are counted
    twice. ``trips`` should only include the trips of one date. The function has no effect unless
    all their IDs follow ``CIF_TRIP_ID``.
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
    """Add to the trips their ``pattern`` (the stops, in order) and their ``whole`` pattern.

    The time window only keeps the stop times inside it, and the study area only the stops inside
    it. As a consequence, a trip may only include some of its stops. Its ``whole`` pattern is the
    longest one, with the same route, direction and shape, that contains its own. When some trips
    run the whole pattern, the trip is assigned their mean duration.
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
    """Create the geometries of the trips from stop to stop, along their whole pattern."""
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
    """Repair the shapes that are located away from the stops of the feed, or leave them out."""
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
    """Create the geometries of the trips from ``shapes.txt``.

    When ``stops`` is provided, the function checks the shapes with a point that is more than
    about 5 km (0.05 degrees) outside the bounding box of the stops. In some feeds, the
    coordinates in degrees were converted as if they were metres of a projected system
    (`SHAPE_REPAIR_CRS`); in this case, the conversion is reversed. The other shapes are left
    out, and their trips are drawn from stop to stop.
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
    """Return one row per route variant, with its trips in the window and its frequency.

    ``freq`` is computed from the trips per hour that pass each stop of the variant in the
    window, as the median over the stops. Counting all the trips with any stop in the window
    would also include the ones that started long before it, or end soon after. The frequency
    would therefore be overestimated by (window + trip duration) / window.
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
    """Extract the routes and the stops of a feed, with their frequency in a time window.

    Parameters
    ----------
    feed:
        A feed returned by :func:`read_feed`.
    crs:
        The CRS of the outputs (projected, for distances in metres). When ``None``, WGS84 is
        used.
    time_window:
        The ``(start, end)`` GTFS times. A stop time is counted when its arrival is in ``[start,
        end)``. When ``None``, the whole day is considered.
    weekday, date, service_ids:
        The services to consider: the given IDs, the ones that run on ``date`` (from the calendar
        and ``calendar_dates``), or the ones that run on ``weekday`` according to ``calendar``.
        When none of these is provided, all the services are considered.
    trip_id_patterns:
        Regular expressions for selecting the trips by ``trip_id``. They are useful for the feeds
        that include the service days in the IDs of the trips rather than in a calendar.
    use_shapes:
        When ``True``, the routes are drawn from ``shapes.txt``, if available. Otherwise, they
        are drawn from stop to stop.
    study_area:
        A polygon in ``crs``. When provided, only the stop times at the stops inside it are
        counted.
    feed_name:
        The name written in the column ``feed`` of both outputs, to distinguish the feeds when
        they are combined.

    Returns
    -------
    routes, stops:
        ``routes`` contains one row per route variant (route, direction, shape), with ``trips``
        (the ones with a stop in the window), ``freq`` (the trips per hour that pass its stops,
        as the median over the stops), ``duration`` (mean duration of the trips, in minutes),
        ``pattern`` (the IDs of its stops, in order, joined by ``|``) and ``length``. ``stops``
        contains one row per stop and route (and direction), with ``trips`` and ``freq``.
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

    By default, ``feed_names`` are the names of the files. The options that refer to single feeds
    can be provided as mappings, with the names of the feeds as keys, or as sequences, in the
    order of ``paths``.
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
    """Return the direction IDs as text ("0", "1"), however they were read. Missing ones become "0"."""
    numeric = pd.to_numeric(values, errors="coerce")
    as_number = numeric.round().astype("Int64").astype("string")
    return values.astype("string").str.strip().where(numeric.isna(), as_number).fillna("0")


def _stops_along_routes(
    routes: gpd.GeoDataFrame, stops: gpd.GeoDataFrame, max_distance: float
) -> list[list[tuple[float, object]]]:
    """Return, for each route, its stops within ``max_distance``: (position, stop_id)."""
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
    """Place the stops of a pattern along its line, one after the other.

    Each stop is placed at its first passage after the previous one. A stop can be served twice,
    for example in a loop or when a route returns along the same street. If each stop was
    projected on the entire line, it would only be placed at one of its passages. For this
    reason, the function follows the pattern and places the calls one by one.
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
    """Add the first stop of a circular route also as its last stop.

    A stop is only projected once on a line, at its first passage. When a route ends where it
    starts, this stop would only be the first one and the last segment would be lost.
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
    """Split the routes into one segment for each pair of consecutive stops.

    The stops of each route are identified as follows:

    - When ``stops_gdf`` is provided (as returned by :func:`load_feeds`), the function uses the
      stops with the ``route_id`` of the route (and its ``direction_id`` and ``feed``, when
      available in both) that are within ``max_distance`` of its line, in their order along it.
    - When it is not provided, the vertices of the line are used as stops. This is appropriate
      for the routes drawn from stop to stop (``use_shapes=False``).

    The routes returned by :func:`load_feeds` include their ``pattern`` (the IDs of the stops, in
    order, joined by ``|``). In this case, the stops are placed in that order, each at its first
    passage after the previous one. Therefore, loops and routes that serve a stop twice keep all
    their calls. Without the pattern, each stop is placed at the point of the line that is
    nearest to it; on a circular route, the first stop is also used as the last one.

    Each segment keeps the columns of the route, with the addition of:

    - ``route_index``: the position of the route in ``routes_gdf``;
    - ``seq``: the position of the segment along the route;
    - ``from_stop`` and ``to_stop``;
    - ``route_length`` and ``length``;
    - ``time``, when the route has a ``duration``: the minutes obtained by dividing the duration
      between the first and the last stop in proportion to the length of the segments.

    The ``duration`` computed by :func:`load_feeds` refers to the stops within its study area and
    time window; therefore, ``stops_gdf`` should be obtained from the same call. Since GTFS times
    are in whole minutes, a duration of 0 is considered as half a minute.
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
    """Cut ``line`` at each pair of distances along it, and return the parts (as ``substring``)."""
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
