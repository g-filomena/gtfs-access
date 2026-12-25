"""Public transport supply as a route-stop graph, for one service date and time window.

The supply is represented through route-stop nodes, that is, one node for each combination of
route, direction and stop. The nodes are connected by directed ride edges, whose weight is the
median in-vehicle time between consecutive stops. Each route-stop has its own headway in the
window. Therefore, the cost of boarding can be computed as an expected waiting time (e.g. half
the headway). Since each route has its own nodes, transfers have a cost too.

This representation is suitable for frequency-based routing, and for the accessibility models
that rely on it. It is lighter than a complete timetable graph and does not depend on the
departure time.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from .gtfs import (
    _stop_time,
    _window_mask,
    busiest_service_date,
    expand_frequencies,
    gtfs_time_to_minutes,
    interpolate_stop_times,
    minutes_to_gtfs_time,
    read_feed,
    services_on_date,
    window_hours,
)
from .modes import route_type_to_mode

DEFAULT_MODE_RANKING: tuple[str, ...] = ("metro", "rail", "tram", "bus")


@dataclass
class TransitSupply:
    """Route-stop graph of a GTFS feed in a time window.

    Attributes
    ----------
    stops:
        The physical stops that are served in the window, with ``stop_id``, ``stop_name``,
        ``mode`` (the highest-ranked mode that serves the stop), ``dep_per_hour`` and
        ``geometry``.
    route_stops:
        One row per route-stop node, with ``rs`` (the id of the node), ``route_id``,
        ``direction_id``, ``stop_id``, ``mode``, ``departures`` (the rides that leave the stop in
        the window), ``headway`` (minutes) and the point of the stop. The stops where rides only
        arrive, such as a terminus, have 0 departures and no headway.
    rides:
        The directed ride edges, with ``from_rs``, ``to_rs`` and ``time`` (minutes, median over
        the trips), as straight lines between the two stops.
    """

    stops: gpd.GeoDataFrame
    route_stops: gpd.GeoDataFrame
    rides: gpd.GeoDataFrame
    date: dt.date
    window: tuple[str, str]

    def clip(self, area) -> TransitSupply:
        """Keep the stops within ``area`` (a polygon in the CRS of the supply) and their links."""
        keep = set(self.stops.loc[self.stops.within(area), "stop_id"])
        route_stops = self.route_stops[self.route_stops["stop_id"].isin(keep)]
        nodes = set(route_stops["rs"])
        rides = self.rides[self.rides["from_rs"].isin(nodes) & self.rides["to_rs"].isin(nodes)]
        stops = self.stops[self.stops["stop_id"].isin(keep)]
        return TransitSupply(stops, route_stops, rides, self.date, self.window)


def build_route_stop_graph(
    feed: Mapping[str, pd.DataFrame] | str | Path,
    crs,
    date: dt.date | None = None,
    window: tuple[str, str] = ("08:00:00", "10:00:00"),
    *,
    mode_of: Callable[[object], str] = route_type_to_mode,
    mode_ranking: Sequence[str] = DEFAULT_MODE_RANKING,
    min_ride_time: float = 0.25,
) -> TransitSupply:
    """Build the route-stop graph of a GTFS feed for one service date and time window.

    Parameters
    ----------
    feed:
        A feed returned by :func:`read_feed`, or the path of a GTFS zip or folder.
    crs:
        The CRS of the stops returned.
    date:
        The service date. By default, the busiest Wednesday in the first 60 days of the feed is
        used (:func:`busiest_service_date`).
    window:
        The ``(start, end)`` GTFS times. Only the ride segments that depart within the window are
        kept. The window can include midnight (``("23:00:00", "01:00:00")``), and the times past
        24:00 are considered as the same time of day.
    mode_of:
        The function that converts a ``route_type`` to a mode (:func:`route_type_to_mode` by
        default).
    mode_ranking:
        The modes, from the most to the least important. When a stop is served by several modes,
        the first one in this order is assigned to it. The modes that are not listed come last.
    min_ride_time:
        The minimum ride time, in minutes. In fact, timetables often include rides of 0 minutes
        between stops that are close to each other.
    """
    if not isinstance(feed, Mapping):
        # an hour past the window, for the arrival of the rides that leave near its end, and
        # an hour before it, for the vehicles that arrive before it and leave in it (the
        # reading keeps stop times by their arrival)
        start_minutes = (gtfs_time_to_minutes(window[0]) - 60) % (24 * 60)
        end_minutes = gtfs_time_to_minutes(window[1]) + 60
        reading = (minutes_to_gtfs_time(start_minutes), minutes_to_gtfs_time(end_minutes))
        if window_hours(window) >= 22:
            reading = None  # nearly the whole day: read it all
        feed = read_feed(feed, time_window=reading, shapes=False)
    feed = dict(feed)
    feed["stop_times"] = interpolate_stop_times(feed["stop_times"])
    feed = expand_frequencies(feed)
    date = date or busiest_service_date(feed)
    services = services_on_date(feed, date)

    trips = feed["trips"].loc[feed["trips"]["service_id"].astype(str).isin(services)]
    if "direction_id" in trips:
        trips = trips.assign(direction_id=trips["direction_id"].fillna("0").astype(str))
    else:
        trips = trips.assign(direction_id="0")
    routes = feed["routes"][["route_id", "route_type"]].copy()
    routes["mode"] = routes["route_type"].map(mode_of)
    trips = trips[["trip_id", "route_id", "direction_id"]].merge(routes, on="route_id")

    columns = ["trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"]
    stop_times = feed["stop_times"][columns].merge(trips, on="trip_id")
    stop_times["arr"] = gtfs_time_to_minutes(_stop_time(stop_times, "arrival_time"))
    stop_times["dep"] = gtfs_time_to_minutes(_stop_time(stop_times, "departure_time"))
    stop_times["stop_sequence"] = pd.to_numeric(stop_times["stop_sequence"])
    hours = window_hours(window)

    # ride segments between consecutive stops, departing within the window (past midnight
    # too: 25:10 is 01:10)
    stop_times = stop_times.sort_values(["trip_id", "stop_sequence"])
    following = stop_times.groupby("trip_id")[["stop_id", "arr"]].shift(-1)
    stop_times["next_stop"], stop_times["next_arr"] = following["stop_id"], following["arr"]
    # the departure, or the arrival where the departure is blank (as _stop_time reads it)
    leaving = stop_times["next_stop"].notna() & _window_mask(
        _stop_time(stop_times, "departure_time"), tuple(window)
    )
    segments = stop_times.loc[leaving]
    key = ["route_id", "direction_id", "stop_id"]

    # route-stop nodes: where rides leave from (departures), and where they arrive
    route_stops = segments.groupby([*key, "mode"]).size().rename("departures").reset_index()
    arrivals = (
        segments[["route_id", "direction_id", "next_stop", "mode"]]
        .rename(columns={"next_stop": "stop_id"})
        .drop_duplicates()
    )
    route_stops = (
        pd.concat([route_stops, arrivals.assign(departures=0)], ignore_index=True)
        .drop_duplicates(key)
        .reset_index(drop=True)
    )
    route_stops["headway"] = (hours * 60 / route_stops["departures"]).where(
        route_stops["departures"].gt(0)
    )
    route_stops["rs"] = np.arange(len(route_stops))
    rs_index = route_stops.set_index(key)["rs"]

    segments = segments.assign(
        time=(segments["next_arr"] - segments["dep"]).clip(lower=min_ride_time)
    )
    segments = segments.groupby([*key, "next_stop"])["time"].median().reset_index()
    segments["from_rs"] = rs_index.reindex(pd.MultiIndex.from_frame(segments[key])).values
    to_key = segments[["route_id", "direction_id", "next_stop"]].set_axis(key, axis=1)
    segments["to_rs"] = rs_index.reindex(pd.MultiIndex.from_frame(to_key)).values
    rides = segments.dropna(subset=["to_rs"]).astype({"to_rs": int})[["from_rs", "to_rs", "time"]]

    # physical stops served in the window, with their highest ranked mode and frequency
    rank = {mode: i for i, mode in enumerate(mode_ranking)}
    served = route_stops.assign(rank=route_stops["mode"].map(rank).fillna(len(rank)))
    per_stop = (
        served.sort_values("rank")
        .groupby("stop_id")
        .agg(mode=("mode", "first"), departures=("departures", "sum"))
    )
    per_stop["dep_per_hour"] = per_stop["departures"] / hours
    stops = feed["stops"]
    if "stop_name" not in stops:
        stops = stops.assign(stop_name=stops["stop_id"])
    stops = stops.merge(per_stop[["mode", "dep_per_hour"]], left_on="stop_id", right_index=True)
    stops = gpd.GeoDataFrame(
        stops[["stop_id", "stop_name", "mode", "dep_per_hour"]],
        geometry=gpd.points_from_xy(
            pd.to_numeric(stops["stop_lon"]), pd.to_numeric(stops["stop_lat"])
        ),
        crs="EPSG:4326",
    ).to_crs(crs)

    points = (
        gpd.GeoSeries(
            gpd.points_from_xy(
                pd.to_numeric(feed["stops"]["stop_lon"]), pd.to_numeric(feed["stops"]["stop_lat"])
            ),
            index=feed["stops"]["stop_id"].to_numpy(),
            crs="EPSG:4326",
        )
        .to_crs(crs)
        .groupby(level=0)
        .first()
    )
    route_stops = gpd.GeoDataFrame(
        route_stops, geometry=points.reindex(route_stops["stop_id"]).to_numpy(), crs=crs
    )
    rs_points = route_stops.set_index("rs").geometry
    lines = (
        shapely.linestrings(
            [
                [a.coords[0], b.coords[0]]
                for a, b in zip(
                    rs_points.loc[rides["from_rs"]], rs_points.loc[rides["to_rs"]], strict=True
                )
            ]
        )
        if len(rides)
        else []
    )
    rides = gpd.GeoDataFrame(rides.reset_index(drop=True), geometry=list(lines), crs=crs)
    return TransitSupply(
        stops.reset_index(drop=True),
        route_stops,
        rides,
        date,
        tuple(window),
    )


def _trips_on(feed, date, mode_of):
    """Return the trips that run on ``date``, with route, mode, first departure and last arrival."""
    feed = dict(feed)
    feed["stop_times"] = interpolate_stop_times(feed["stop_times"])
    feed = expand_frequencies(feed)
    services = services_on_date(feed, date)
    trips = feed["trips"].loc[feed["trips"]["service_id"].astype(str).isin(services)]
    routes = feed["routes"].copy()
    routes["mode"] = routes["route_type"].map(mode_of)
    keep = [c for c in ("route_id", "route_short_name", "route_type", "mode") if c in routes]
    trips = trips[["trip_id", "route_id"]].merge(routes[keep], on="route_id")
    stop_times = feed["stop_times"].loc[feed["stop_times"]["trip_id"].isin(trips["trip_id"])]
    stop_times = stop_times.sort_values(["trip_id", "stop_sequence"])
    grouped = stop_times.groupby("trip_id")
    ends = pd.DataFrame(
        {
            "start": gtfs_time_to_minutes(grouped["departure_time"].first()),
            "end": gtfs_time_to_minutes(grouped["arrival_time"].last()),
        }
    )
    return trips.merge(ends, left_on="trip_id", right_index=True)


def service_profile(
    feed: Mapping[str, pd.DataFrame] | str | Path,
    date: dt.date | None = None,
    *,
    bin_minutes: int = 60,
    by: str = "mode",
    in_service: bool = False,
    mode_of: Callable[[object], str] = route_type_to_mode,
) -> pd.DataFrame:
    """Count the trips during the day, by mode (or route), in intervals of ``bin_minutes``.

    By default, each trip is counted in the interval of its first departure. When
    ``in_service=True``, it is counted in every interval in which it runs; the result represents
    the number of vehicles in service. The intervals continue after 24:00 for the evening trips
    that end after midnight.

    Returns
    -------
    pandas.DataFrame
        One row per interval (its start, as ``HH:MM``) and one column for each value of ``by``
        (``mode``, ``route_id``, ``route_short_name`` or ``route_type``).
    """
    if not isinstance(feed, Mapping):
        feed = read_feed(feed, shapes=False)
    date = date or busiest_service_date(feed)
    trips = _trips_on(feed, date, mode_of).dropna(subset=["start", "end"])
    if by not in trips:
        raise KeyError(f"{by!r} is not a trip or route column")
    first = (trips["start"] // bin_minutes).astype(int)
    if in_service:
        last = (trips["end"].clip(lower=trips["start"]) // bin_minutes).astype(int)
        counts = (last - first + 1).to_numpy()
        bins = np.concatenate(
            [np.arange(a, b + 1) for a, b in zip(first, last, strict=True)] or [np.array([], int)]
        )
        groups = np.repeat(trips[by].to_numpy(), counts)
    else:
        bins, groups = first.to_numpy(), trips[by].to_numpy()
    table = pd.crosstab(bins, groups)
    full = np.arange(table.index.min(), table.index.max() + 1) if len(table) else []
    table = table.reindex(full, fill_value=0)
    table.index = [minutes_to_gtfs_time(b * bin_minutes)[:5] for b in table.index]
    table.index.name = "bin"
    table.columns.name = by
    return table


def service_span(
    feed: Mapping[str, pd.DataFrame] | str | Path,
    date: dt.date | None = None,
    *,
    mode_of: Callable[[object], str] = route_type_to_mode,
) -> pd.DataFrame:
    """Return the first departure, the last arrival and the trips of each route on ``date``.

    Returns
    -------
    pandas.DataFrame
        One row per route, with ``mode``, ``trips``, ``first`` and ``last`` (GTFS times) and
        ``span`` (the hours between them).
    """
    if not isinstance(feed, Mapping):
        feed = read_feed(feed, shapes=False)
    date = date or busiest_service_date(feed)
    trips = _trips_on(feed, date, mode_of)
    keys = [c for c in ("route_id", "route_short_name", "mode") if c in trips]
    span = trips.groupby(keys, dropna=False).agg(
        trips=("trip_id", "nunique"), first=("start", "min"), last=("end", "max")
    )
    span["span"] = (span["last"] - span["first"]) / 60
    span["first"] = minutes_to_gtfs_time(span["first"]).to_numpy()
    span["last"] = minutes_to_gtfs_time(span["last"]).to_numpy()
    return span.reset_index()
