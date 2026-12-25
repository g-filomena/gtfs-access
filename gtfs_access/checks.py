"""Check of a GTFS feed before an analysis, to identify what is missing or would be ignored."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from .gtfs import (
    GTFS_TABLES,
    REQUIRED_TABLES,
    _blank,
    _feed_dates,
    _read_table,
    _stop_time,
    gtfs_time_to_minutes,
)
from .modes import basic_route_type

REQUIRED_COLUMNS = {
    "routes": ("route_id", "route_type"),
    "trips": ("route_id", "service_id", "trip_id"),
    "stops": ("stop_id", "stop_lat", "stop_lon"),
    "stop_times": ("trip_id", "stop_id", "stop_sequence"),
}


def validate_feed(feed: Mapping[str, pd.DataFrame] | str | Path, *, today: dt.date | None = None):
    """Identify the issues of a GTFS feed that affect the results of this package.

    The function lists the data that would be ignored, dropped or misinterpreted in the analysis.
    It is not a complete validator; for that purpose, see MobilityData's GTFS Validator. ``feed``
    can be either a path or a feed returned by :func:`read_feed`. In the latter case, the feed
    should be read without a time window, otherwise the counts are not complete.

    Returns
    -------
    pandas.DataFrame
        One row per issue, with the columns ``severity``, ``table``, ``issue`` and ``count``. The
        severity can be ``error`` (some data are left out or wrong), ``warning`` (the data should
        be checked) or ``info``. The DataFrame is empty when no issue is found.
    """
    if not isinstance(feed, Mapping):
        # the tables as published: read_feed would fill blank times and expand frequencies
        source = Path(feed).expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(source)
        feed = {table: _read_table(source, table) for table in GTFS_TABLES}
    issues: list[tuple[str, str, str, int]] = []

    def add(severity, table, issue, count=1):
        if count:
            issues.append((severity, table, issue, int(count)))

    for table in REQUIRED_TABLES:
        frame = feed.get(table, pd.DataFrame())
        if frame.empty:
            add("error", table, "missing or empty")
            continue
        for column in REQUIRED_COLUMNS[table]:
            if column not in frame:
                add("error", table, f"no {column} column")
    if issues:  # a table or a column the checks below need is missing: report that first
        return _table(issues)

    stops, routes, trips, stop_times = (
        feed["stops"],
        feed["routes"],
        feed["trips"],
        feed["stop_times"],
    )
    if "stop_lat" in stops and "stop_lon" in stops:
        lat = pd.to_numeric(stops["stop_lat"], errors="coerce")
        lon = pd.to_numeric(stops["stop_lon"], errors="coerce")
        add(
            "error",
            "stops",
            "stops without coordinates (left out)",
            (lat.isna() | lon.isna()).sum(),
        )
        add("error", "stops", "stops at 0, 0", (lat.eq(0) & lon.eq(0)).sum())
        add(
            "error",
            "stops",
            "coordinates out of range",
            (lat.abs().gt(90) | lon.abs().gt(180)).sum(),
        )
    if "stop_name" not in stops:
        add("info", "stops", "no stop_name column (stop IDs used as names)")
    if "route_type" in routes:
        unknown = routes["route_type"].map(basic_route_type).isna()
        add("warning", "routes", "route types of no known mode", unknown.sum())

    add(
        "error",
        "stop_times",
        "stop times of trips not in trips.txt",
        (~stop_times["trip_id"].isin(trips["trip_id"])).sum(),
    )
    add(
        "error",
        "stop_times",
        "stop times at stops not in stops.txt",
        (~stop_times["stop_id"].isin(stops["stop_id"])).sum(),
    )
    stop_times = stop_times.assign(
        stop_sequence=pd.to_numeric(stop_times["stop_sequence"], errors="coerce")
    )
    sizes = stop_times.groupby("trip_id").size()
    add("warning", "trips", "trips without stop times", (~trips["trip_id"].isin(sizes.index)).sum())
    add("warning", "trips", "trips with one stop (no ride)", sizes.eq(1).sum())
    add(
        "error",
        "routes",
        "trips of routes not in routes.txt",
        (~trips["route_id"].isin(routes["route_id"])).sum(),
    )
    add(
        "error",
        "stop_times",
        "repeated stop_sequence in a trip",
        stop_times.duplicated(["trip_id", "stop_sequence"]).sum(),
    )

    if {"arrival_time", "departure_time"} <= set(stop_times):
        both_blank = _blank(stop_times["arrival_time"]) & _blank(stop_times["departure_time"])
        add("info", "stop_times", "blank times (interpolated on reading)", both_blank.sum())
        ordered = stop_times.sort_values(["trip_id", "stop_sequence"])
        minutes = gtfs_time_to_minutes(_stop_time(ordered, "arrival_time"))
        back = minutes.groupby(ordered["trip_id"]).diff().lt(0)
        add("error", "stop_times", "times going back within a trip", back.sum())
    frequencies = feed.get("frequencies", pd.DataFrame())
    add("info", "frequencies", "trips run by headway (expanded on reading)", len(frequencies))

    if "service_id" in trips:
        try:
            start, end = _feed_dates(feed)
        except ValueError:
            add("error", "calendar", "no calendar nor calendar_dates")
        else:
            today = today or dt.date.today()
            if end < today:
                add("warning", "calendar", f"the feed ended on {end}")
            elif start > today:
                add("info", "calendar", f"the feed starts on {start}")
            known = set()
            for table in ("calendar", "calendar_dates"):
                frame = feed.get(table, pd.DataFrame())
                if "service_id" in frame:
                    known |= set(frame["service_id"].astype(str))
            add(
                "error",
                "trips",
                "trips of services in no calendar (never run)",
                (~trips["service_id"].astype(str).isin(known)).sum(),
            )

    shapes = feed.get("shapes", pd.DataFrame())
    if not shapes.empty and {"shape_pt_lat", "shape_pt_lon"} <= set(shapes):
        lat = pd.to_numeric(stops.get("stop_lat"), errors="coerce")
        lon = pd.to_numeric(stops.get("stop_lon"), errors="coerce")
        pad = 0.05
        shape_lat = pd.to_numeric(shapes["shape_pt_lat"], errors="coerce")
        shape_lon = pd.to_numeric(shapes["shape_pt_lon"], errors="coerce")
        outside = ~(
            shape_lat.between(lat.min() - pad, lat.max() + pad)
            & shape_lon.between(lon.min() - pad, lon.max() + pad)
        )
        far = (
            shapes.loc[outside, "shape_id"].nunique()
            if "shape_id" in shapes
            else int(outside.any())
        )
        add("warning", "shapes", "shapes far from the stops (repaired or ignored)", far)
    return _table(issues)


def _table(issues) -> pd.DataFrame:
    table = pd.DataFrame(issues, columns=["severity", "table", "issue", "count"])
    order = {"error": 0, "warning": 1, "info": 2}
    return table.sort_values("severity", key=lambda s: s.map(order), kind="stable").reset_index(
        drop=True
    )


__all__ = ["validate_feed"]
