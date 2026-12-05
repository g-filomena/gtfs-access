"""GTFS ingestion and route/stop preparation utilities."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from pathlib import Path
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString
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
)

REQUIRED_TABLES: tuple[str, ...] = ("routes", "trips", "stops", "stop_times")
WEEKDAY_COLUMNS: tuple[str, ...] = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)


def _as_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _read_csv_from_source(source: Path, table: str) -> pd.DataFrame:
    filename = f"{table}.txt"
    if source.is_dir():
        file_path = source / filename
        if not file_path.exists():
            return pd.DataFrame()
        return pd.read_csv(file_path, dtype=str, low_memory=False)

    if source.suffix.lower() != ".zip":
        raise ValueError(f"GTFS source must be a .zip file or directory: {source}")

    with ZipFile(source) as gtfs_zip:
        try:
            with gtfs_zip.open(filename) as fh:
                return pd.read_csv(fh, dtype=str, low_memory=False)
        except KeyError:
            return pd.DataFrame()


def _coerce_gtfs_types(feed: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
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
        for col in WEEKDAY_COLUMNS:
            if col in feed["calendar"]:
                feed["calendar"][col] = pd.to_numeric(feed["calendar"][col], errors="coerce").fillna(0).astype(int)

    if not feed["calendar_dates"].empty and "exception_type" in feed["calendar_dates"]:
        feed["calendar_dates"]["exception_type"] = pd.to_numeric(
            feed["calendar_dates"]["exception_type"], errors="coerce"
        ).astype("Int64")

    return feed


def read_feed(path: str | Path, *, require_required_tables: bool = True) -> dict[str, pd.DataFrame]:
    """Read a GTFS ZIP archive or unzipped GTFS folder.

    Parameters
    ----------
    path:
        Path to a GTFS ``.zip`` archive or directory containing ``*.txt`` GTFS files.
    require_required_tables:
        If ``True``, raise an error when core GTFS tables are missing.

    Returns
    -------
    dict[str, pandas.DataFrame]
        A dictionary keyed by GTFS table name. Missing optional tables are empty DataFrames.
    """
    source = _as_path(path)
    if not source.exists():
        raise FileNotFoundError(source)

    feed = {table: _read_csv_from_source(source, table) for table in GTFS_TABLES}

    if require_required_tables:
        missing = [table for table in REQUIRED_TABLES if feed[table].empty]
        if missing:
            raise ValueError(f"Missing required GTFS table(s) in {source}: {', '.join(missing)}")

    return _coerce_gtfs_types(feed)


def read_gtfs_zips(zip_path: str | Path) -> dict[str, pd.DataFrame]:
    """Backward-compatible alias for :func:`read_feed`."""
    return read_feed(zip_path)


def parse_gtfs_time(value: str | float | int | None) -> float:
    """Convert a GTFS time string (including values beyond 24:00:00) to seconds."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip()
    if not text:
        return np.nan
    parts = text.split(":")
    if len(parts) != 3:
        return np.nan
    try:
        hours, minutes, seconds = (int(float(part)) for part in parts)
    except ValueError:
        return np.nan
    return float(hours * 3600 + minutes * 60 + seconds)


def _time_window_mask(times: pd.Series, start: str, end: str) -> pd.Series:
    seconds = times.map(parse_gtfs_time)
    start_seconds = parse_gtfs_time(start)
    end_seconds = parse_gtfs_time(end)
    if np.isnan(start_seconds) or np.isnan(end_seconds):
        raise ValueError(f"Invalid GTFS time window: {(start, end)}")
    if end_seconds <= start_seconds:
        return (seconds >= start_seconds) | (seconds < end_seconds)
    return (seconds >= start_seconds) & (seconds < end_seconds)


def filter_stop_times_by_window(
    stop_times: pd.DataFrame,
    time_window: tuple[str, str] | list[str] | None,
    *,
    time_column: str = "arrival_time",
) -> pd.DataFrame:
    """Filter ``stop_times`` to a GTFS time window."""
    if not time_window:
        return stop_times.copy()
    if len(time_window) != 2:
        raise ValueError("time_window must be a two-item tuple/list, e.g. ('08:00:00', '09:00:00')")
    if time_column not in stop_times:
        raise KeyError(f"Missing {time_column!r} in stop_times")
    mask = _time_window_mask(stop_times[time_column], time_window[0], time_window[1])
    return stop_times.loc[mask].copy()


def services_for_weekday(feed: Mapping[str, pd.DataFrame], weekday: str | None) -> set[str] | None:
    """Return service IDs operating on a weekday according to ``calendar.txt``."""
    if weekday is None:
        return None
    weekday = weekday.lower()
    if weekday not in WEEKDAY_COLUMNS:
        raise ValueError(f"weekday must be one of {WEEKDAY_COLUMNS}; got {weekday!r}")
    calendar = feed.get("calendar", pd.DataFrame())
    if calendar.empty or weekday not in calendar:
        return None
    return set(calendar.loc[calendar[weekday].astype(int).eq(1), "service_id"].astype(str))


def services_on_date(feed: Mapping[str, pd.DataFrame], date: dt.date) -> set[str]:
    """Return the service IDs running on ``date``, from ``calendar`` and ``calendar_dates``.

    ``calendar_dates`` exceptions are applied on top of ``calendar``: type 1 adds a service on
    that date, type 2 removes it. Feeds with only ``calendar_dates`` are supported.
    """
    weekday = WEEKDAY_COLUMNS[date.weekday()]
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
    feed: Mapping[str, pd.DataFrame],
    weekday: int | str = "wednesday",
    horizon: int = 60,
) -> dt.date:
    """The ``weekday`` with most running services within ``horizon`` days of the feed start.

    A representative date for analyses that need one service day: it avoids holidays and
    calendar gaps that a fixed date may fall into. ``weekday`` is a name or 0 (Monday) to 6.
    """
    if isinstance(weekday, str):
        weekday = WEEKDAY_COLUMNS.index(weekday.lower())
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


def filter_trips_by_services(
    trips: pd.DataFrame,
    stop_times: pd.DataFrame,
    service_ids: set[str] | Sequence[str] | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter trips and stop times to a set of GTFS service IDs."""
    if not service_ids:
        return trips.copy(), stop_times.copy()
    service_ids = {str(service_id) for service_id in service_ids}
    trips_filtered = trips.loc[trips["service_id"].astype(str).isin(service_ids)].copy()
    stop_times_filtered = stop_times.loc[stop_times["trip_id"].isin(trips_filtered["trip_id"])].copy()
    return trips_filtered, stop_times_filtered


def filter_trips_by_trip_id_patterns(
    trips: pd.DataFrame,
    stop_times: pd.DataFrame,
    patterns: Sequence[str] | Sequence[Sequence[str]] | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter trips by one or more regex fragments matched against ``trip_id``.

    This keeps compatibility with the previous ``filter_service_strings`` behaviour. If a nested
    list is provided, all fragments are flattened and combined as one regex.
    """
    if not patterns:
        return trips.copy(), stop_times.copy()

    flattened: list[str] = []
    for item in patterns:
        if isinstance(item, str):
            flattened.append(item)
        else:
            flattened.extend(str(value) for value in item)

    if not flattened:
        return trips.copy(), stop_times.copy()

    regex = "|".join(flattened)
    ids = stop_times.loc[stop_times["trip_id"].astype(str).str.contains(regex, case=False, na=False), "trip_id"]
    trips_filtered = trips.loc[trips["trip_id"].isin(ids.unique())].copy()
    stop_times_filtered = stop_times.loc[stop_times["trip_id"].isin(trips_filtered["trip_id"])].copy()
    return trips_filtered, stop_times_filtered


def filter_week_days_trips(
    trips: pd.DataFrame,
    calendar: pd.DataFrame | None = None,
    stop_times: pd.DataFrame | None = None,
    filter_strings: Sequence[str] | Sequence[Sequence[str]] | None = None,
    *,
    weekday: str = "wednesday",
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Backward-compatible weekday/service-pattern trip filter."""
    stop_times_out = None if stop_times is None else stop_times.copy()
    if calendar is not None and not calendar.empty and weekday in calendar:
        services = set(calendar.loc[calendar[weekday].astype(int).eq(1), "service_id"].astype(str))
        trips_out, stop_times_out = filter_trips_by_services(trips, stop_times_out, services)
        return trips_out, stop_times_out
    if filter_strings:
        if stop_times_out is None:
            mask = trips["trip_id"].astype(str).str.contains("|".join(filter_strings), case=False, na=False)
            return trips.loc[mask].copy(), None
        return filter_trips_by_trip_id_patterns(trips, stop_times_out, filter_strings)
    return trips.copy(), stop_times_out


def _merged_trip_tables(
    feed: Mapping[str, pd.DataFrame],
    *,
    time_window: tuple[str, str] | list[str] | None = None,
    service_ids: Sequence[str] | None = None,
    service_patterns: Sequence[str] | Sequence[Sequence[str]] | None = None,
    weekday: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    routes = feed["routes"].copy()
    trips = feed["trips"].copy()
    stops = feed["stops"].copy()
    stop_times = feed["stop_times"].copy()

    stop_times = filter_stop_times_by_window(stop_times, time_window)
    trips = trips.loc[trips["trip_id"].isin(stop_times["trip_id"].unique())].copy()

    weekday_services = services_for_weekday(feed, weekday)
    if service_ids is None and weekday_services:
        service_ids = weekday_services
    trips, stop_times = filter_trips_by_services(trips, stop_times, service_ids)
    trips, stop_times = filter_trips_by_trip_id_patterns(trips, stop_times, service_patterns)

    route_cols = [col for col in ["route_id", "route_short_name", "route_long_name", "route_type"] if col in routes]
    routes = routes[route_cols].copy()
    trips = trips.merge(routes, on="route_id", how="left")
    stop_times = stop_times.merge(trips[["trip_id", "route_id", "route_type"]], on="trip_id", how="inner")
    return trips, stop_times, stops


def frequencies_at_stops(stop_times: pd.DataFrame) -> pd.DataFrame:
    """Count trips serving each stop/route/route type combination."""
    required = {"stop_id", "route_id", "route_type", "trip_id"}
    missing = required - set(stop_times.columns)
    if missing:
        raise KeyError(f"stop_times missing columns: {sorted(missing)}")
    groups = (
        stop_times.groupby(["stop_id", "route_id", "route_type"], dropna=False, as_index=False)["trip_id"]
        .nunique()
        .rename(columns={"trip_id": "freq"})
    )
    return groups


def assign_duration(trips: pd.DataFrame, stop_times: pd.DataFrame) -> pd.DataFrame:
    """Assign trip duration in minutes using first departure and last arrival."""
    required = {"trip_id", "stop_sequence", "arrival_time", "departure_time"}
    missing = required - set(stop_times.columns)
    if missing:
        raise KeyError(f"stop_times missing columns: {sorted(missing)}")

    ordered = stop_times.sort_values(["trip_id", "stop_sequence"]).copy()
    first = ordered.groupby("trip_id", as_index=False).first()[["trip_id", "departure_time"]]
    last = ordered.groupby("trip_id", as_index=False).last()[["trip_id", "arrival_time"]]
    times = first.merge(last, on="trip_id", how="inner")
    dep = times["departure_time"].map(parse_gtfs_time)
    arr = times["arrival_time"].map(parse_gtfs_time)
    times["duration"] = (arr - dep) / 60.0
    times.loc[times["duration"] < 0, "duration"] += 24 * 60
    return trips.merge(times[["trip_id", "duration"]], on="trip_id", how="inner")


def _form_geometries_from_stops(trips: pd.DataFrame, stop_times: pd.DataFrame) -> pd.DataFrame:
    stop_times_shapes = stop_times[["trip_id", "stop_sequence", "geometry"]].dropna(subset=["geometry"]).copy()
    stop_times_shapes = stop_times_shapes.sort_values(["trip_id", "stop_sequence"])
    grouped = stop_times_shapes.groupby("trip_id", as_index=False).agg({"geometry": list})
    grouped = grouped.loc[grouped["geometry"].str.len().gt(1)].copy()
    grouped["geometry"] = grouped["geometry"].map(LineString)
    return trips.merge(grouped, on="trip_id", how="inner")


def _form_geometries_from_shapes(trips: pd.DataFrame, shapes: pd.DataFrame) -> pd.DataFrame:
    if shapes.empty or "shape_id" not in trips:
        return pd.DataFrame(columns=[*trips.columns, "geometry"])
    shapes = shapes.dropna(subset=["shape_pt_lon", "shape_pt_lat", "shape_pt_sequence"]).copy()
    shapes["geometry"] = gpd.points_from_xy(shapes["shape_pt_lon"], shapes["shape_pt_lat"])
    shapes = shapes.sort_values(["shape_id", "shape_pt_sequence"])
    grouped = shapes.groupby("shape_id", as_index=False).agg({"geometry": list})
    grouped = grouped.loc[grouped["geometry"].str.len().gt(1)].copy()
    grouped["geometry"] = grouped["geometry"].map(LineString)
    return trips.merge(grouped, on="shape_id", how="inner")


def _aggregate_route_geometries(trips: pd.DataFrame, routes: pd.DataFrame) -> gpd.GeoDataFrame:
    if trips.empty:
        return gpd.GeoDataFrame(columns=["route_id", "freq", "duration", "geometry"], geometry="geometry", crs="EPSG:4326")

    trips = trips.copy()
    trips["wkt"] = trips["geometry"].map(lambda geom: geom.wkt)
    group_cols = ["route_id", "wkt"]
    if "shape_id" in trips.columns:
        group_cols.insert(1, "shape_id")
    if "direction_id" in trips.columns:
        trips["direction_id"] = trips["direction_id"].fillna("0").astype(str)
        group_cols.insert(1, "direction_id")

    agg = (
        trips.groupby(group_cols, dropna=False, as_index=False)
        .agg(freq=("trip_id", "nunique"), duration=("duration", "mean"))
        .merge(routes, on="route_id", how="left")
    )
    agg["geometry"] = agg["wkt"].map(load_wkt)
    agg = agg.drop(columns=["wkt"])
    return gpd.GeoDataFrame(agg, geometry="geometry", crs="EPSG:4326")


def feed_to_geodataframes(
    feed: Mapping[str, pd.DataFrame],
    *,
    provider: str | None = None,
    target_crs: str | int | None = None,
    time_window: tuple[str, str] | list[str] | None = None,
    service_ids: Sequence[str] | None = None,
    service_patterns: Sequence[str] | Sequence[Sequence[str]] | None = None,
    weekday: str | None = None,
    use_shapes: bool = True,
    study_area=None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Convert a GTFS feed dictionary to route and stop GeoDataFrames."""
    trips, stop_times, stops = _merged_trip_tables(
        feed,
        time_window=time_window,
        service_ids=service_ids,
        service_patterns=service_patterns,
        weekday=weekday,
    )

    stops_lookup = stops[["stop_id", "stop_name", "geometry"]].copy()
    stop_times = stop_times.merge(stops_lookup, on="stop_id", how="inner")

    if study_area is not None:
        stops_gdf_tmp = gpd.GeoDataFrame(stops_lookup, geometry="geometry", crs="EPSG:4326")
        if target_crs is not None:
            stops_gdf_tmp = stops_gdf_tmp.to_crs(target_crs)
        in_area_stop_ids = stops_gdf_tmp.loc[stops_gdf_tmp.geometry.within(study_area), "stop_id"].astype(str)
        stop_times = stop_times.loc[stop_times["stop_id"].astype(str).isin(in_area_stop_ids)].copy()
        trips = trips.loc[trips["trip_id"].isin(stop_times["trip_id"].unique())].copy()

    trips = assign_duration(trips, stop_times)
    if use_shapes and not feed.get("shapes", pd.DataFrame()).empty and "shape_id" in trips:
        trips_with_geom = _form_geometries_from_shapes(trips, feed["shapes"])
        if trips_with_geom.empty:
            trips_with_geom = _form_geometries_from_stops(trips, stop_times)
    else:
        trips_with_geom = _form_geometries_from_stops(trips, stop_times)

    route_cols = [col for col in ["route_id", "route_short_name", "route_long_name", "route_type"] if col in feed["routes"]]
    routes = feed["routes"][route_cols].copy()
    routes_gdf = _aggregate_route_geometries(trips_with_geom, routes)

    stop_freq = frequencies_at_stops(stop_times)
    stops_gdf = stop_freq.merge(stops_lookup, on="stop_id", how="left")
    stops_gdf = gpd.GeoDataFrame(stops_gdf, geometry="geometry", crs="EPSG:4326")

    if provider:
        routes_gdf["provider"] = provider
        stops_gdf["provider"] = provider

    if target_crs is not None:
        routes_gdf = routes_gdf.to_crs(target_crs)
        stops_gdf = stops_gdf.to_crs(target_crs)

    routes_gdf["length"] = routes_gdf.geometry.length
    return routes_gdf.reset_index(drop=True), stops_gdf.reset_index(drop=True)


def load_feeds(
    feed_paths: Sequence[str | Path],
    *,
    provider_names: Sequence[str] | None = None,
    target_crs: str | int | None = None,
    time_window: tuple[str, str] | list[str] | None = None,
    service_ids_by_feed: Mapping[str, Sequence[str]] | Sequence[Sequence[str]] | None = None,
    service_patterns_by_feed: Mapping[str, Sequence[str]] | Sequence[Sequence[str]] | None = None,
    weekday: str | None = None,
    use_shapes: bool = True,
    study_area=None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Read one or more GTFS feeds and return combined route/stop GeoDataFrames."""
    if provider_names is None:
        provider_names = [Path(path).stem for path in feed_paths]
    if len(provider_names) != len(feed_paths):
        raise ValueError("provider_names must have the same length as feed_paths")

    routes: list[gpd.GeoDataFrame] = []
    stops: list[gpd.GeoDataFrame] = []
    for idx, (feed_path, provider) in enumerate(zip(feed_paths, provider_names, strict=True)):
        feed = read_feed(feed_path)
        service_ids = None
        if service_ids_by_feed is not None:
            service_ids = service_ids_by_feed[provider] if isinstance(service_ids_by_feed, Mapping) else service_ids_by_feed[idx]
        service_patterns = None
        if service_patterns_by_feed is not None:
            service_patterns = service_patterns_by_feed[provider] if isinstance(service_patterns_by_feed, Mapping) else service_patterns_by_feed[idx]

        r_gdf, s_gdf = feed_to_geodataframes(
            feed,
            provider=provider,
            target_crs=target_crs,
            time_window=time_window,
            service_ids=service_ids,
            service_patterns=service_patterns,
            weekday=weekday,
            use_shapes=use_shapes,
            study_area=study_area,
        )
        routes.append(r_gdf)
        stops.append(s_gdf)

    if not routes:
        empty = gpd.GeoDataFrame(geometry=[], crs=target_crs or "EPSG:4326")
        return empty.copy(), empty.copy()
    return pd.concat(routes, ignore_index=True), pd.concat(stops, ignore_index=True)


def GTFS_to_gpd(
    companies,
    crs,
    input_path,
    filter_service_strings=None,
    route_shape_geometries=False,
    times=None,
):
    """Backward-compatible wrapper around :func:`load_feeds`."""
    base = Path(input_path)
    feed_paths = [base / f"{company}.zip" for company in companies]
    service_patterns_by_feed = None
    if filter_service_strings:
        service_patterns_by_feed = list(filter_service_strings)
    return load_feeds(
        feed_paths,
        provider_names=list(companies),
        target_crs=crs,
        time_window=tuple(times) if times else None,
        service_patterns_by_feed=service_patterns_by_feed,
        use_shapes=route_shape_geometries,
        weekday="wednesday" if not filter_service_strings else None,
    )


def GTFS_to_pd(
    companies,
    input_path,
    filter_service_strings=None,
    times=None,
    study_area_polygon=None,
    crs=None,
):
    """Backward-compatible function returning non-geospatial trip and stop-frequency tables."""
    routes_gdf, stops_gdf = GTFS_to_gpd(
        companies,
        crs=crs or "EPSG:4326",
        input_path=input_path,
        filter_service_strings=filter_service_strings,
        route_shape_geometries=False,
        times=times,
    )
    if study_area_polygon is not None:
        stops_gdf = stops_gdf.loc[stops_gdf.geometry.within(study_area_polygon)].copy()
        routes_gdf = routes_gdf.loc[routes_gdf.intersects(study_area_polygon)].copy()
    trips_df = pd.DataFrame(routes_gdf.drop(columns="geometry"))
    stops_df = pd.DataFrame(stops_gdf.drop(columns="geometry"))
    return trips_df, stops_df


def disregard_one_stop_trips(trips: pd.DataFrame, stop_times: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove trips represented by fewer than two stops."""
    trip_sizes = stop_times.groupby("trip_id").size()
    valid_trip_ids = trip_sizes.loc[trip_sizes.gt(1)].index
    return trips.loc[trips["trip_id"].isin(valid_trip_ids)].copy(), stop_times.loc[stop_times["trip_id"].isin(valid_trip_ids)].copy()


def filter_trips_by_area(trips, stops, stop_times, study_area_polygon, crs):
    """Restrict trips and stop_times to stops inside a polygon."""
    stops_gdf = gpd.GeoDataFrame(stops.copy(), geometry="geometry", crs="EPSG:4326")
    if crs is not None:
        stops_gdf = stops_gdf.to_crs(crs)
    stops_gdf = stops_gdf.loc[stops_gdf.geometry.within(study_area_polygon)]
    stop_times = stop_times.loc[stop_times.stop_id.isin(stops_gdf.stop_id.unique())].copy()
    trips = trips.loc[trips.trip_id.isin(stop_times.trip_id.unique())].copy()
    return trips, stop_times


def split_routes_at_stops(routes_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Split LineString routes into one edge per consecutive coordinate pair."""
    if routes_gdf.empty:
        return routes_gdf.copy()
    rows: list[pd.Series] = []
    for _, row in routes_gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty or geom.geom_type != "LineString":
            continue
        coords = list(geom.coords)
        if len(coords) < 2:
            continue
        route_length = geom.length
        for start, end in zip(coords[:-1], coords[1:], strict=False):
            segment = LineString([start, end])
            new_row = row.copy()
            new_row["route_length"] = route_length
            new_row["geometry"] = segment
            new_row["length"] = segment.length
            if "duration" in row and pd.notna(row["duration"]) and route_length > 0:
                new_row["time"] = segment.length * float(row["duration"]) / route_length
            rows.append(new_row)
    if not rows:
        return gpd.GeoDataFrame(columns=routes_gdf.columns, geometry="geometry", crs=routes_gdf.crs)
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=routes_gdf.crs).reset_index(drop=True)
