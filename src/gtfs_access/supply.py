"""Public transport supply as a route-stop graph, for one service date and time window.

The supply is represented with route-stop nodes: one node per (route, direction, stop), linked
by directed ride edges weighted by the median in-vehicle time between consecutive stops. Each
route-stop carries its headway in the window, so that boarding can be costed as an expected
wait (e.g. half the headway); because every route has its own nodes, transfers are costed too.

This representation is what frequency-based routing (and accessibility models built on it)
needs; it is lighter than a full timetable graph and stable across departure times.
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

from .gtfs import busiest_service_date, gtfs_time_to_minutes, read_feed, services_on_date
from .modes import route_type_to_mode

DEFAULT_MODE_RANKING: tuple[str, ...] = ("metro", "rail", "tram", "bus")


@dataclass
class TransitSupply:
    """Route-stop graph of a GTFS feed in a time window.

    Attributes
    ----------
    stops:
        Physical stops served in the window: ``stop_id``, ``stop_name``, ``mode`` (the highest
        ranked mode serving the stop), ``dep_per_hour``, ``geometry``.
    route_stops:
        One row per route-stop node: ``rs`` (node id), ``route_id``, ``direction_id``,
        ``stop_id``, ``mode``, ``departures``, ``headway`` (minutes), at the stop's point.
    rides:
        Directed ride edges ``from_rs``, ``to_rs``, ``time`` (minutes, median over trips), as
        straight lines between the two stops.
    """

    stops: gpd.GeoDataFrame
    route_stops: gpd.GeoDataFrame
    rides: gpd.GeoDataFrame
    date: dt.date
    window: tuple[str, str]

    def clip(self, area) -> TransitSupply:
        """Keep the stops within ``area`` (a polygon in the supply CRS) and their links."""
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
        A feed from :func:`read_feed`, or the path of a GTFS zip/folder.
    crs:
        CRS of the returned stops.
    date:
        Service date; by default the busiest Wednesday in the first 60 days of the feed
        (:func:`busiest_service_date`).
    window:
        ``(start, end)`` GTFS times; ride segments departing within it are kept.
    mode_of:
        Maps a ``route_type`` to a mode label (default :func:`route_type_to_mode`).
    mode_ranking:
        Modes from most to least important; a stop served by several modes takes the first.
        Modes not listed rank last.
    min_ride_time:
        Lower bound, in minutes, for ride times (timetables often give 0 between close stops).
    """
    if not isinstance(feed, Mapping):
        feed = read_feed(feed)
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
    stop_times["arr"] = gtfs_time_to_minutes(stop_times["arrival_time"])
    stop_times["dep"] = gtfs_time_to_minutes(stop_times["departure_time"])
    stop_times["stop_sequence"] = pd.to_numeric(stop_times["stop_sequence"])
    start, end = (gtfs_time_to_minutes(t) for t in window)

    # ride segments between consecutive stops, departing within the window
    stop_times = stop_times.sort_values(["trip_id", "stop_sequence"])
    following = stop_times.groupby("trip_id")[["stop_id", "arr"]].shift(-1)
    stop_times["next_stop"], stop_times["next_arr"] = following["stop_id"], following["arr"]
    in_window = stop_times[(stop_times["dep"] >= start) & (stop_times["dep"] < end)]
    key = ["route_id", "direction_id", "stop_id"]

    route_stops = in_window.groupby([*key, "mode"]).size().rename("departures").reset_index()
    route_stops["headway"] = (end - start) / route_stops["departures"]
    route_stops["rs"] = np.arange(len(route_stops))
    rs_index = route_stops.set_index(key)["rs"]

    segments = in_window.dropna(subset=["next_stop"])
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
    per_stop["dep_per_hour"] = per_stop["departures"] / ((end - start) / 60)
    stops = feed["stops"].merge(
        per_stop[["mode", "dep_per_hour"]], left_on="stop_id", right_index=True
    )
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
