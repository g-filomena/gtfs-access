"""Travel times based on the timetable, i.e. on the actual departures rather than on expected waits.

In :func:`build_multiplex`, the waiting time is half the headway of each route. This is a
reasonable average, but it does not consider timed connections, gaps in the service and the time
of departure. :func:`timetable_travel_time_matrix`, instead, follows the trips of a day, as
journey planners do. The journeys start from each origin every ``step`` minutes within a
departure window, and the function returns the median (and other percentiles) of the travel times
to each destination.

Choose between the following backends, which return the same table:

- ``"raptor"`` (the default) is an implementation of RAPTOR (Delling, Pajor and Werneck, 2015) in
  NumPy. It uses the walking network provided by the user (as returned by :func:`walk_network`).
- ``"r5py"`` uses Conveyal's R5 through r5py (``pip install gtfs-access[r5]``). It requires Java
  21 and an OpenStreetMap ``.pbf`` extract of the area. R5 builds its own walking network from
  the extract, and the journeys start every minute of the window.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry.base import BaseGeometry

from .grid import create_hex_grid, create_square_grid
from .gtfs import (
    _stop_time,
    common_service_date,
    expand_frequencies,
    gtfs_time_to_minutes,
    interpolate_stop_times,
    minutes_to_gtfs_time,
    read_feed,
    services_on_date,
    write_feed,
)
from .modes import route_type_to_mode
from .network import _mainland, _point_keys, _snap, _walks, _with_endpoints, step_free

_OFFSET = 1.0e5  # minutes: larger than any time of a day's timetable


@dataclass
class _Pattern:
    stops: np.ndarray  # stop indices, in order (a stop may come twice)
    departures: np.ndarray  # trips x stops, minutes, each column ascending
    arrivals: np.ndarray  # trips x stops, minutes, each column ascending
    padded: np.ndarray  # the arrivals, and a row of inf for "no trip"
    flat: np.ndarray  # departures column by column, column j offset by j * _OFFSET
    trips: np.ndarray  # the trip key of each row


def _fifo_groups(departures: np.ndarray, arrivals: np.ndarray) -> list[np.ndarray]:
    """Divide the trips of a pattern (sorted by first departure) into groups without overtaking."""
    if (np.diff(departures, axis=0) >= 0).all() and (np.diff(arrivals, axis=0) >= 0).all():
        return [np.arange(len(departures))]
    groups: list[list[int]] = []
    for trip in range(len(departures)):
        for group in groups:
            last = group[-1]
            if (departures[trip] >= departures[last]).all() and (
                arrivals[trip] >= arrivals[last]
            ).all():
                group.append(trip)
                break
        else:
            groups.append([trip])
    return [np.asarray(group) for group in groups]


def _pattern(stops, departures, arrivals, trips) -> _Pattern:
    offsets = np.arange(len(stops)) * _OFFSET
    flat = (departures + offsets).T.ravel()
    padded = np.vstack([arrivals, np.full((1, len(stops)), np.inf)])
    return _Pattern(stops, departures, arrivals, padded, flat, np.asarray(trips))


_MARGIN = 180.0  # minutes read beyond the window, so that the trips crossing it are whole


def _wheelchair_ok(codes: pd.Series, wheelchair) -> pd.Series:
    """Check the GTFS wheelchair values: 1 is accessible, 2 is not, 0 or blank is unknown.

    The unknown ones are considered as accessible, unless the option is ``"strict"``.
    """
    return codes.eq(1) if wheelchair == "strict" else codes.ne(2)


def _wheelchair_codes(table: pd.DataFrame, column: str) -> pd.Series:
    if column not in table:
        return pd.Series(0, index=table.index)
    return pd.to_numeric(table[column], errors="coerce").fillna(0).astype(int)


def _stop_wheelchair(stops: pd.DataFrame) -> pd.Series:
    """Return ``wheelchair_boarding`` of each stop or, when unknown, of its station (as in GTFS)."""
    own = _wheelchair_codes(stops, "wheelchair_boarding")
    if "parent_station" in stops:
        by_id = pd.Series(own.to_numpy(), index=stops["stop_id"].astype(str))
        by_id = by_id[~by_id.index.duplicated()]
        parent = stops["parent_station"].astype(str).map(by_id).fillna(0).astype(int)
        own = own.where(own.ne(0), parent)
    return own


def _read_timetable(feeds, date: dt.date, window: tuple[float, float], wheelchair=False):
    """Read the stops, the stop times, the trips and the listed transfers of ``feeds``.

    The stop times refer to the trips that run on ``date`` and cross ``window``. The trips are
    kept entirely. In fact, if they were cut at the window, each of them would have its own
    sequence of stops (pattern), and RAPTOR scans every pattern once per round.

    The trips of the day before are also included, with their times past midnight (``25:10:00``
    is 01:10 on ``date``), e.g. night buses, or a train that left before midnight. When
    ``window`` continues past midnight, the trips of the day after are included as well, 24 hours
    later (``00:20:00`` becomes ``24:20:00`` on ``date``).

    When ``wheelchair`` is true, the trips and the stops that are known not to be accessible are
    left out. With ``"strict"``, only the ones that are known to be accessible are kept.
    """
    start, end = window
    gtfs_window = None
    if end - start + 2 * _MARGIN < 24 * 60:
        # times are matched modulo 24 hours, so this keeps the day before's past midnight
        gtfs_window = (
            minutes_to_gtfs_time((start - _MARGIN) % (24 * 60)),
            minutes_to_gtfs_time(end + _MARGIN),
        )
    days = [(0, date), (1, date - dt.timedelta(days=1))]  # how many days before ``date``
    if end > 24 * 60:
        days.append((-1, date + dt.timedelta(days=1)))
    stop_frames, time_frames, trip_frames, transfer_frames = [], [], [], []
    for number, feed in enumerate(feeds):
        if isinstance(feed, Mapping):
            feed = dict(feed)
            feed["stop_times"] = interpolate_stop_times(feed["stop_times"])
            feed = expand_frequencies(feed)
        else:
            feed = read_feed(feed, time_window=gtfs_window, shapes=False)
        trips = feed["trips"]
        stops = feed["stops"]
        if wheelchair:
            trips = trips.loc[
                _wheelchair_ok(_wheelchair_codes(trips, "wheelchair_accessible"), wheelchair)
            ]
            stops = stops.loc[_wheelchair_ok(_stop_wheelchair(stops), wheelchair)]
        running = {back: services_on_date(feed, day) for back, day in days}
        either = trips["service_id"].astype(str).isin(set().union(*running.values()))
        stop_times = feed["stop_times"]
        stop_times = stop_times.loc[
            stop_times["trip_id"].isin(trips.loc[either, "trip_id"])
            & stop_times["stop_id"].astype(str).isin(stops["stop_id"].astype(str))
        ]
        stop_times = pd.DataFrame(
            {
                "trip_id": stop_times["trip_id"].astype(str),
                "stop": f"{number}:" + stop_times["stop_id"].astype(str),
                "sequence": pd.to_numeric(stop_times["stop_sequence"], errors="coerce"),
                "arrival": gtfs_time_to_minutes(_stop_time(stop_times, "arrival_time")),
                "departure": gtfs_time_to_minutes(_stop_time(stop_times, "departure_time")),
            }
        ).dropna()
        routes = feed["routes"]
        described = trips.assign(trip_id=trips["trip_id"].astype(str)).merge(
            routes.drop(columns=[c for c in ("agency_id",) if c in routes]),
            on="route_id",
            how="left",
        )
        for back, services in running.items():
            ids = trips.loc[trips["service_id"].astype(str).isin(services), "trip_id"]
            day = stop_times.loc[stop_times["trip_id"].isin(ids.astype(str))]
            shift = back * 24 * 60
            day = day.assign(
                trip=f"{number}:{back}:" + day["trip_id"],
                arrival=day["arrival"] - shift,
                departure=day["departure"] - shift,
            ).drop(columns="trip_id")
            span = day.groupby("trip").agg(first=("departure", "min"), last=("arrival", "max"))
            crossing = span.index[span["first"].le(end) & span["last"].ge(start)]
            time_frames.append(day.loc[day["trip"].isin(crossing)])
            keys = pd.Series(crossing, dtype=str)
            trip_ids = keys.str.split(":", n=2).str[2]
            info = described.drop_duplicates("trip_id").set_index("trip_id").reindex(trip_ids)
            trip_frames.append(
                pd.DataFrame(
                    {
                        "trip": keys.to_numpy(),
                        "trip_id": trip_ids.to_numpy(),
                        "route_id": info.get("route_id", pd.Series(index=info.index)).to_numpy(),
                        "route_short_name": info.get(
                            "route_short_name", pd.Series(index=info.index)
                        ).to_numpy(),
                        "route_type": info.get(
                            "route_type", pd.Series(index=info.index)
                        ).to_numpy(),
                        "headsign": info.get(
                            "trip_headsign", pd.Series(index=info.index)
                        ).to_numpy(),
                    }
                )
            )
        stop_frames.append(
            pd.DataFrame(
                {
                    "stop": f"{number}:" + stops["stop_id"].astype(str),
                    "stop_id": stops["stop_id"].astype(str),
                    "stop_name": stops["stop_name"].astype(str)
                    if "stop_name" in stops
                    else stops["stop_id"].astype(str),
                    "lon": pd.to_numeric(stops["stop_lon"], errors="coerce"),
                    "lat": pd.to_numeric(stops["stop_lat"], errors="coerce"),
                }
            )
        )
        listed = feed.get("transfers")
        if isinstance(listed, pd.DataFrame) and not listed.empty:
            # a row for some routes or trips only (from_route_id, to_trip_id...) does not
            # apply to every journey between its stops: those are left out
            qualified = pd.Series(False, index=listed.index)
            for column in ("from_route_id", "to_route_id", "from_trip_id", "to_trip_id"):
                if column in listed:
                    qualified |= listed[column].astype("string").str.strip().fillna("").ne("")
            listed = listed.loc[~qualified]
        if isinstance(listed, pd.DataFrame) and not listed.empty:
            rules = _station_rules(
                pd.DataFrame(
                    {
                        "from": listed["from_stop_id"].astype(str).to_numpy(),
                        "to": listed["to_stop_id"].astype(str).to_numpy(),
                        "type": pd.to_numeric(_column(listed, "transfer_type"), errors="coerce")
                        .fillna(0)
                        .astype(int)
                        .to_numpy(),
                        "min_time": pd.to_numeric(
                            _column(listed, "min_transfer_time"), errors="coerce"
                        ).to_numpy(),
                    }
                ),
                feed["stops"],
            )
            transfer_frames.append(
                rules.assign(from_=f"{number}:" + rules["from"], to_=f"{number}:" + rules["to"])
                .drop(columns=["from", "to"])
                .rename(columns={"from_": "from", "to_": "to"})[["from", "to", "type", "min_time"]]
            )
    stop_times = pd.concat(time_frames, ignore_index=True)
    stops = pd.concat(stop_frames, ignore_index=True).dropna(subset=["lon", "lat"])
    stops = stops.loc[stops["stop"].isin(stop_times["stop"].unique())].drop_duplicates("stop")
    stops = gpd.GeoDataFrame(
        stops[["stop", "stop_id", "stop_name"]].reset_index(drop=True),
        geometry=gpd.points_from_xy(stops["lon"], stops["lat"]),
        crs=4326,
    )
    stop_times = stop_times.loc[stop_times["stop"].isin(stops["stop"])]
    trips = pd.concat(trip_frames, ignore_index=True).drop_duplicates("trip")
    transfers = (
        pd.concat(transfer_frames, ignore_index=True)
        if transfer_frames
        else pd.DataFrame(columns=["from", "to", "type", "min_time"])
    )
    return stops, stop_times, trips.set_index("trip"), transfers


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    """Return a column of ``frame``, or a column of NaN when it does not exist."""
    return frame[name] if name in frame else pd.Series(np.nan, index=frame.index)


def _station_rules(rules: pd.DataFrame, stops: pd.DataFrame) -> pd.DataFrame:
    """Return the transfer rules by stop. The rules of a station are applied to each of its stops.

    When a stop has its own rule, this prevails over the one of its station.
    """
    if "parent_station" not in stops:
        return rules
    parents = stops["parent_station"].astype("string").str.strip()
    children = (
        pd.DataFrame({"station": parents, "stop": stops["stop_id"].astype(str)})
        .loc[lambda frame: frame["station"].fillna("").ne("")]
        .groupby("station")["stop"]
        .agg(list)
    )
    if children.empty:
        return rules
    rules = rules.assign(specific=0)
    for end in ("from", "to"):
        station = rules[end].isin(children.index)
        rules.loc[~station, "specific"] += 1
        rules[end] = rules[end].map(lambda stop: children.get(stop, [stop]))
        rules = rules.explode(end)
    rules = rules.sort_values("specific", kind="stable")
    rules = rules.drop_duplicates(["from", "to"], keep="last")
    return rules.drop(columns="specific").reset_index(drop=True)


def _patterns(stop_times: pd.DataFrame, stop_index: pd.Index) -> list[_Pattern]:
    """Group the trips by sequence of stops (the routes of RAPTOR), without overtaking."""
    stop_times = stop_times.sort_values(["trip", "sequence"]).copy()
    stop_times["s"] = stop_index.get_indexer(stop_times["stop"])
    grouped = stop_times.groupby("trip", sort=False)
    sequences = grouped["s"].agg(lambda values: " ".join(map(str, values)))
    sequences = sequences.loc[grouped.size().gt(1)]
    first = grouped["departure"].first()
    codes = pd.Series(pd.factorize(sequences)[0], index=sequences.index)
    order = pd.DataFrame({"pattern": codes, "first": first.reindex(codes.index)})
    order = order.sort_values(["pattern", "first"])
    stop_times = stop_times.loc[stop_times["trip"].isin(order.index)]
    rank = pd.Series(np.arange(len(order)), index=order.index)
    stop_times = stop_times.assign(_rank=stop_times["trip"].map(rank)).sort_values(
        ["_rank", "sequence"]
    )
    departures_all = stop_times["departure"].to_numpy(float)
    arrivals_all = stop_times["arrival"].to_numpy(float)
    stops_all = stop_times["s"].to_numpy()

    keys = order.index.to_numpy()
    patterns = []
    sizes = order.groupby("pattern", sort=True).size()
    lengths = stop_times.groupby("_rank", sort=True).size().to_numpy()
    position = 0
    trip = 0
    for count in sizes.to_numpy():
        length = lengths[trip]
        rows = count * length
        departures = departures_all[position : position + rows].reshape(count, length)
        arrivals = arrivals_all[position : position + rows].reshape(count, length)
        stops = stops_all[position : position + length]
        arrivals = np.minimum(arrivals, departures)  # a vehicle leaves once it has come
        trips = keys[trip : trip + count]
        for group in _fifo_groups(departures, arrivals):
            patterns.append(_pattern(stops, departures[group], arrivals[group], trips[group]))
        position += rows
        trip += count
    return patterns


def _min_plus(labels, source, target, weight, width: int, *, active=None, budget=1.0e7):
    """Compute ``out[q, t] = min over edges (s, t, w) of labels[q, s] + w``.

    The result is inf when there is no edge. The edges are sorted by target. When ``active`` is
    provided (a mask of the sources), only the edges from the active sources are considered. The
    edges are processed in blocks of about ``budget`` values.
    """
    out = np.full((labels.shape[0], width), np.inf)
    if active is not None:
        keep = active[source]
        source, target, weight = source[keep], target[keep], weight[keep]
    if len(source) == 0:
        return out
    starts = np.flatnonzero(np.r_[True, target[1:] != target[:-1]])
    block = max(1, int(budget // max(labels.shape[0], 1)))
    cuts = starts[np.r_[True, np.diff(starts // block) > 0]]
    for first, last in zip(cuts, np.r_[cuts[1:], len(source)], strict=True):
        local = starts[(starts >= first) & (starts < last)]
        candidates = labels[:, source[first:last]] + weight[first:last]
        out[:, target[local]] = np.minimum.reduceat(candidates, local - first, axis=1)
    return out


def _sorted_edges(frame: pd.DataFrame, minutes: pd.Series):
    order = np.lexsort((frame["a"].to_numpy(), frame["b"].to_numpy()))
    return (
        frame["a"].to_numpy()[order],
        frame["b"].to_numpy()[order],
        minutes.to_numpy()[order],
    )


def _raptor(access, patterns, transfers, departures, max_rides, deadline, n_stops, slack=0.0):
    """Compute the earliest arrival at every stop, for each query (row of ``access``), with RAPTOR.

    Each round only scans the patterns that serve a stop whose arrival improved in the previous
    round (marked), starting from the first of these stops, and only for the queries that marked
    one. The others would obtain the same arrivals as in the previous round. A trip can be
    boarded ``slack`` minutes or more after reaching its stop.
    """
    best = departures[:, None] + access
    marks = np.isfinite(best)
    t_source, t_target, t_weight = transfers
    for _ in range(max_rides):
        new = best.copy()
        marked = marks.any(axis=0)
        for pattern in patterns:
            here = marked[pattern.stops]
            if not here.any():
                continue
            first = int(np.argmax(here))
            stops = pattern.stops[first:]
            rows = np.flatnonzero(marks[:, stops].any(axis=1))
            count = pattern.departures.shape[0]
            columns = first + np.arange(len(stops))
            labels = best[np.ix_(rows, stops)]
            found = np.searchsorted(pattern.flat, labels + slack + columns * _OFFSET, side="left")
            board = np.minimum(found - columns * count, count)
            riding = np.minimum.accumulate(board, axis=1)
            riding = np.concatenate([np.full((len(rows), 1), count), riding[:, :-1]], axis=1)
            reached = pattern.padded[riding, columns]
            reached[reached > deadline[rows, None]] = np.inf
            if len(np.unique(stops)) == len(stops):
                cells = np.ix_(rows, stops)
                new[cells] = np.minimum(new[cells], reached)
            else:
                for column, stop in enumerate(stops):
                    new[rows, stop] = np.minimum(new[rows, stop], reached[:, column])
        improved = new < best
        if not improved.any():
            break
        walked = _min_plus(
            np.where(improved, new, np.inf),
            t_source,
            t_target,
            t_weight,
            n_stops,
            active=improved.any(axis=0),
        )
        walked[walked > deadline[:, None]] = np.inf
        new = np.minimum(new, walked)
        marks = new < best
        best = new
    return best


def _prune(access, patterns, transfers, egress, start, deadline, max_rides, n_stops, slack):
    """Drop the stops that no query can reach in time, and the patterns left with one stop.

    The function runs one query with less strict conditions: it leaves at the first departure,
    with the shortest access walk to every stop. This query arrives at each stop no later than
    any actual query. Therefore, the stops that it does not reach by the last deadline cannot be
    reached by any other query.
    """
    shortest = np.full(n_stops, np.inf)
    np.minimum.at(shortest, access[0], access[1])
    relaxed = _raptor(
        shortest[None, :],
        patterns,
        transfers,
        np.array([start]),
        max_rides,
        np.array([deadline]),
        n_stops,
        slack,
    )[0]
    keep = relaxed <= deadline
    index = np.full(n_stops, -1)
    index[keep] = np.arange(keep.sum())
    kept = []
    for pattern in patterns:
        columns = keep[pattern.stops]
        if columns.sum() >= 2:
            kept.append(
                _pattern(
                    index[pattern.stops[columns]],
                    pattern.departures[:, columns],
                    pattern.arrivals[:, columns],
                    pattern.trips,
                )
            )

    def remap(edges, sources_only=False):
        source, target, weight = edges
        ok = keep[source] if sources_only else keep[source] & keep[target]
        return (
            index[source[ok]],
            target[ok] if sources_only else index[target[ok]],
            weight[ok],
        )

    return keep, index, kept, remap(transfers), remap(egress, sources_only=True)


@dataclass(repr=False)
class Timetable:
    """The timetable of a day on a walking network, as returned by :func:`prepare_timetable`.

    The feeds are read, the trips are grouped and the walks between stops are computed only once.
    Afterwards, :func:`timetable_travel_time_matrix`, :func:`timetable_itinerary` and
    :func:`timetable_isochrone_grid` can use the timetable for any time within ``span``.
    """

    date: dt.date
    span: tuple[float, float]  # minutes after midnight: the trips running between the two
    stops: gpd.GeoDataFrame  # stop (key), stop_id, stop_name
    trips: pd.DataFrame  # by trip key: trip_id, route_id, route_short_name, route_type
    patterns: list
    transfers: tuple  # walks between stops: source, target, minutes (sorted by target)
    nodes: gpd.GeoDataFrame
    edges: gpd.GeoDataFrame
    streets: gpd.GeoDataFrame  # the edges off the network's islands
    snapped_stops: pd.DataFrame
    node_id: str
    walking_speed: float
    wheelchair: bool | str

    def __repr__(self) -> str:
        first, last = (minutes_to_gtfs_time(value) for value in self.span)
        return (
            f"Timetable({self.date}, {first}-{last}: {len(self.stops)} stops, "
            f"{len(self.trips)} trips, {len(self.patterns)} patterns)"
        )


def _listed_transfers(
    footpaths, listed, stop_index, nodes, edges, snapped, metres, node_id, to_minutes
):
    """Combine the walks between stops with the transfers listed in ``transfers.txt``.

    Type 3 (not possible) removes a walk. Types 0, 1 and 2 ensure that there is one, up to
    ``metres``; with type 2, the walk lasts at least ``min_transfer_time``. The transfers at the
    same stop are left out, since ``board_slack`` is used for them in RAPTOR.
    """
    if listed.empty:
        return footpaths
    listed = listed.assign(
        a=stop_index.get_indexer(listed["from"]), b=stop_index.get_indexer(listed["to"])
    )
    listed = listed.loc[listed["a"].ge(0) & listed["b"].ge(0) & listed["a"].ne(listed["b"])]
    if listed.empty:
        return footpaths
    pairs = pd.MultiIndex.from_frame(footpaths[["a", "b"]])
    forbidden = pd.MultiIndex.from_frame(listed.loc[listed["type"].eq(3), ["a", "b"]])
    allowed = listed.loc[listed["type"].isin([0, 1, 2])].drop_duplicates(["a", "b"], keep="last")
    if not allowed.empty:
        walks = _walks(
            nodes,
            edges,
            snapped.loc[snapped["label"].isin(allowed["a"])],
            snapped.loc[snapped["label"].isin(allowed["b"])],
            metres,
            node_id,
        )
        allowed = allowed.merge(walks, on=["a", "b"], how="left")
        least = (allowed["min_time"] / 60.0).where(allowed["type"].eq(2)).fillna(0.0)
        # no walk within ``metres`` (or to an island): no transfer, whatever its type
        allowed["minutes"] = (allowed["metres"] * to_minutes).clip(lower=least)
        allowed = allowed.dropna(subset=["minutes"])
    else:
        allowed = allowed.assign(minutes=pd.Series(dtype=float))
    replaced = forbidden.append(pd.MultiIndex.from_frame(allowed[["a", "b"]]))
    footpaths = footpaths.loc[~pairs.isin(replaced)]
    return pd.concat([footpaths, allowed[["a", "b", "minutes"]]], ignore_index=True)


def prepare_timetable(
    feeds: Sequence[str | Path | Mapping[str, pd.DataFrame]],
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    *,
    date: dt.date | None = None,
    start: str | float = "06:00:00",
    end: str | float = "10:00:00",
    walking_speed: float = 4800.0,
    transfer_distance: float = 500.0,
    wheelchair: bool | str = False,
    node_id: str = "nodeID",
) -> Timetable:
    """Read the timetable of a day and place its stops on the walking network.

    Use this function when the same timetable is needed for more than one computation, so that
    the feeds are only read once.

    Parameters
    ----------
    feeds
        The GTFS archives or folders, or the feeds returned by ``read_feed``. The trips of the
        day before ``date`` are also included, with their times past midnight (``25:10:00`` is
        01:10).
    nodes_gdf, edges_gdf
        The walking network, in a projected CRS, as returned by :func:`walk_network` (the edges
        need ``u`` and ``v``). The stops, and later the origins and the destinations, are placed
        on their nearest street, and the walk to the street is included. The small disconnected
        parts of the network (less than 1% of the nodes, or 40 nodes) are not considered, since
        nothing can be reached from them.
    date
        The service date. By default, a weekday on which all the feeds run a full service
        (:func:`common_service_date`).
    start, end
        The times (GTFS times or minutes after midnight) between which the trips are kept. The
        journeys computed from this timetable, from departure to arrival, have to be within these
        times.
    walking_speed
        The walking speed, in metres per hour (4.8 km/h, as in PTAL).
    transfer_distance
        The longest walk between two stops when changing, in metres. The transfers listed in
        ``transfers.txt`` are also included when they are longer (up to 1 km more), and they last
        at least ``min_transfer_time``. The ones marked as impossible are removed.
    wheelchair
        When ``True``, the stops and the trips that are known not to be accessible are left out
        (``wheelchair_boarding`` and ``wheelchair_accessible`` equal to 2; when the value of a
        stop is unknown, the one of its station is used). With ``"strict"``, only the ones that
        are known to be accessible (1) are kept. In both cases, the walks avoid steps (see
        :func:`step_free`). When the edges have no ``highway`` column, the steps cannot be
        identified and a warning is raised.
    """
    feeds = list(feeds)
    if date is None:
        date = common_service_date(feeds)
    if not nodes_gdf.crs or not nodes_gdf.crs.is_projected:
        raise ValueError("the walking network must be in a projected CRS, in metres")
    if wheelchair not in (False, True, "strict"):
        raise ValueError("wheelchair must be False, True or 'strict'")
    span = (_minutes(start), _minutes(end))
    if span[1] <= span[0]:
        raise ValueError("end must come after start")
    if wheelchair:
        if "highway" not in edges_gdf.columns:
            warnings.warn(
                "the walking network has no 'highway' column: its steps cannot be left out",
                stacklevel=2,
            )
        edges_gdf = step_free(edges_gdf)
    edges_gdf = _with_endpoints(nodes_gdf, edges_gdf, node_id=node_id)
    stops, stop_times, trips, listed = _read_timetable(feeds, date, span, wheelchair)
    stop_index = pd.Index(stops["stop"])
    patterns = _patterns(stop_times, stop_index)
    streets = _mainland(nodes_gdf, edges_gdf, node_id)
    snapped = _snap(stops, nodes_gdf, streets, node_id)
    to_minutes = 60.0 / walking_speed
    footpaths = _walks(nodes_gdf, edges_gdf, snapped, snapped, transfer_distance, node_id)
    footpaths = footpaths.loc[footpaths["a"].ne(footpaths["b"])]
    footpaths = footpaths.assign(minutes=footpaths["metres"] * to_minutes)
    footpaths = _listed_transfers(
        footpaths[["a", "b", "minutes"]],
        listed,
        stop_index,
        nodes_gdf,
        edges_gdf,
        snapped,
        transfer_distance + 1000.0,
        node_id,
        to_minutes,
    )
    used = {key for pattern in patterns for key in pattern.trips}
    return Timetable(
        date=date,
        span=span,
        stops=stops.to_crs(nodes_gdf.crs),
        trips=trips.loc[trips.index.isin(used)],
        patterns=patterns,
        transfers=_sorted_edges(footpaths, footpaths["minutes"]),
        nodes=nodes_gdf,
        edges=edges_gdf,
        streets=streets,
        snapped_stops=snapped,
        node_id=node_id,
        walking_speed=float(walking_speed),
        wheelchair=wheelchair,
    )


def _minutes(value) -> float:
    minutes = gtfs_time_to_minutes(value) if isinstance(value, str) else float(value)
    if np.isnan(minutes):
        raise ValueError(f"invalid time {value!r}")
    return float(minutes)


def _window(departure, window: float) -> tuple[float, float]:
    start = _minutes(departure)
    return start, start + float(window)


def _as_points(places, crs) -> gpd.GeoDataFrame:
    """Convert places (a geometry in ``crs``, a GeoSeries or a GeoDataFrame) to a GeoDataFrame."""
    if isinstance(places, BaseGeometry):
        return gpd.GeoDataFrame(geometry=[places], crs=crs)
    if isinstance(places, gpd.GeoSeries):
        return gpd.GeoDataFrame(geometry=places)
    return places


def _ends_of(timetable: Timetable, points: gpd.GeoDataFrame) -> pd.DataFrame:
    return _snap(points, timetable.nodes, timetable.streets, timetable.node_id)


def _access(
    timetable: Timetable, snapped_origins, snapped_destinations, origins, destinations, walk_limit
):
    """Compute the walks between origins and stops, stops and destinations, and between both."""
    tt = timetable
    to_minutes = 60.0 / tt.walking_speed
    access = _walks(tt.nodes, tt.edges, snapped_origins, tt.snapped_stops, walk_limit, tt.node_id)
    egress = _walks(
        tt.nodes, tt.edges, snapped_destinations, tt.snapped_stops, walk_limit, tt.node_id
    ).rename(columns={"a": "b", "b": "a"})
    direct = _walks(
        tt.nodes, tt.edges, snapped_origins, snapped_destinations, walk_limit, tt.node_id
    )
    direct["minutes"] = direct["metres"] * to_minutes
    # an origin that is also a destination is reached at once
    crs = tt.nodes.crs
    here = pd.DataFrame({"a": np.arange(len(origins)), "key": _point_keys(origins, crs)}).merge(
        pd.DataFrame({"b": np.arange(len(destinations)), "key": _point_keys(destinations, crs)}),
        on="key",
    )
    direct = pd.concat(
        [direct, here[["a", "b"]].assign(metres=0.0, minutes=0.0)], ignore_index=True
    )
    access = access.assign(minutes=access["metres"] * to_minutes)
    egress = egress.assign(minutes=egress["metres"] * to_minutes)
    return access, egress, direct


def _query(
    timetable: Timetable,
    origins: gpd.GeoDataFrame,
    destinations: gpd.GeoDataFrame,
    *,
    start: float,
    end: float,
    step: float,
    max_time: float,
    max_rides: int,
    board_slack: float,
    max_walk: float | None,
    percentiles: Sequence[int],
    chunk_size: int | None,
    n_jobs: int,
) -> pd.DataFrame:
    tt = timetable
    if not step > 0:
        raise ValueError("step must be positive")
    if end < start:
        raise ValueError("window must not be negative")
    first, last = tt.span
    if start < first - 1e-9 or end + max_time > last + 1e-9:
        raise ValueError(
            f"departures from {minutes_to_gtfs_time(start)} to {minutes_to_gtfs_time(end)} "
            f"with up to {max_time:g} minutes need the trips from {minutes_to_gtfs_time(start)} "
            f"to {minutes_to_gtfs_time(end + max_time)}: the timetable has those from "
            f"{minutes_to_gtfs_time(first)} to {minutes_to_gtfs_time(last)}"
        )
    walk_limit = max_time * tt.walking_speed / 60.0
    if max_walk is not None:
        walk_limit = min(walk_limit, float(max_walk))
    access, egress, direct = _access(
        tt, _ends_of(tt, origins), _ends_of(tt, destinations), origins, destinations, walk_limit
    )
    egress = _sorted_edges(egress, egress["minutes"])
    # window=0: the departure alone
    times_of_day = np.arange(start, end, float(step)) if end > start else np.array([start])
    n_stops, n_destinations = len(tt.stops), len(destinations)
    keep, index, patterns, transfers, egress = _prune(
        (access["b"].to_numpy(), access["minutes"].to_numpy()),
        tt.patterns,
        tt.transfers,
        egress,
        start,
        end + max_time,
        max_rides,
        n_stops,
        board_slack,
    )
    access = access.loc[keep[access["b"].to_numpy()]].assign(
        b=lambda frame: index[frame["b"].to_numpy()]
    )
    n_stops = int(keep.sum())
    if chunk_size is None:
        width = max(n_stops, n_destinations, 1)
        chunk_size = max(1, int(1.0e7 // (width * len(times_of_day))))
    access_by_origin = access.groupby("a")
    direct_by_origin = direct.groupby("a")
    columns = _columns(percentiles)

    def route(chunk: np.ndarray) -> pd.DataFrame:
        walk = np.full((len(chunk), n_stops), np.inf)
        on_foot = np.full((len(chunk), n_destinations), np.inf)
        for row, origin in enumerate(chunk):
            if origin in access_by_origin.groups:
                reach = access_by_origin.get_group(origin)
                np.minimum.at(walk[row], reach["b"].to_numpy(), reach["minutes"].to_numpy())
            if origin in direct_by_origin.groups:
                reach = direct_by_origin.get_group(origin)
                np.minimum.at(on_foot[row], reach["b"].to_numpy(), reach["minutes"].to_numpy())
        query_access = np.repeat(walk, len(times_of_day), axis=0)
        query_departures = np.tile(times_of_day, len(chunk))
        best = _raptor(
            query_access,
            patterns,
            transfers,
            query_departures,
            max_rides,
            query_departures + max_time,
            n_stops,
            board_slack,
        )
        arrival = _min_plus(best, *egress, n_destinations)
        times = (arrival - query_departures[:, None]).reshape(
            len(chunk), len(times_of_day), n_destinations
        )
        times = np.minimum(times, on_foot[:, None, :])
        summary = _summarise(times, percentiles, max_time)
        frame = pd.DataFrame(
            {
                "origin": np.repeat(chunk, n_destinations),
                "destination": np.tile(np.arange(n_destinations), len(chunk)),
                **{columns[p]: summary[p].ravel() for p in percentiles},
            }
        )
        return frame.dropna(subset=list(columns.values()), how="all")

    chunks = [
        np.arange(first_row, min(first_row + chunk_size, len(origins)))
        for first_row in range(0, len(origins), chunk_size)
    ]
    if n_jobs > 1 and len(chunks) > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=n_jobs) as pool:
            out = list(pool.map(route, chunks))
    else:
        out = [route(chunk) for chunk in chunks]
    if not out:
        return pd.DataFrame(columns=["origin", "destination", *columns.values()])
    matrix = pd.concat(out, ignore_index=True)
    matrix["origin"] = origins.index.to_numpy()[matrix["origin"].to_numpy()]
    matrix["destination"] = destinations.index.to_numpy()[matrix["destination"].to_numpy()]
    return matrix.reset_index(drop=True)


def _summarise(times: np.ndarray, percentiles: Sequence[int], max_time: float) -> dict:
    """Compute the percentiles over the departures (axis 1) of origins x departures x destinations.

    The travel times over ``max_time`` are considered as not reached, as when there is no route.
    """
    finite = np.where(times <= max_time, times, 1.0e9)
    values = np.percentile(finite, list(percentiles), axis=1, method="linear")
    return {
        p: np.where(value <= max_time, value, np.nan)
        for p, value in zip(percentiles, values, strict=True)
    }


def _columns(percentiles: Sequence[int]) -> dict[int, str]:
    return {p: "time" if p == 50 else f"time_p{p}" for p in percentiles}


def timetable_travel_time_matrix(
    feeds: Timetable | Sequence[str | Path | Mapping[str, pd.DataFrame]],
    nodes_gdf: gpd.GeoDataFrame | None,
    edges_gdf: gpd.GeoDataFrame | None,
    origins: gpd.GeoDataFrame,
    destinations: gpd.GeoDataFrame,
    *,
    date: dt.date | None = None,
    departure: str | float | Sequence[str | float] = "08:00:00",
    window: float = 60.0,
    step: float = 5.0,
    max_time: float = 60.0,
    max_rides: int = 4,
    board_slack: float = 1.0,
    walking_speed: float = 4800.0,
    max_walk: float | None = None,
    transfer_distance: float = 500.0,
    wheelchair: bool | str = False,
    percentiles: Sequence[int] = (50,),
    node_id: str = "nodeID",
    backend: str = "raptor",
    osm_pbf: str | Path | None = None,
    chunk_size: int | None = None,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Compute the travel times on the timetable, in minutes, from each origin to each destination.

    The journeys start from each origin every ``step`` minutes, from ``departure`` and for
    ``window`` minutes. For each of them, the function finds the earliest arrival at each
    destination, with walks and up to ``max_rides`` rides on the trips that run on ``date``. The
    travel times are then summarised over the departures through their ``percentiles``. The
    destinations that can be reached on foot are also included.

    Parameters
    ----------
    feeds
        A :class:`Timetable` returned by :func:`prepare_timetable`, so that the feeds are not
        read again. Alternatively, the GTFS archives or folders, or the feeds returned by
        ``read_feed``, as in :func:`prepare_timetable`. With ``"r5py"``, the feeds already read
        are written to a temporary archive.
    nodes_gdf, edges_gdf
        The walking network, as in :func:`prepare_timetable`. It is not needed with a
        :class:`Timetable`, which includes its own, or with ``"r5py"``.
    origins, destinations
        Points, or polygons (e.g. grid cells), whose centroids are used. They are identified by
        their index.
    date, walking_speed, transfer_distance, wheelchair
        See :func:`prepare_timetable`. A :class:`Timetable` already includes its own values.
    departure, window, step
        The first departure (a GTFS time or minutes after midnight), the length of the window and
        the interval between departures, in minutes (with R5, there is a departure every minute).
        When several departures are provided (``["07:30:00", "12:00:00", "18:00:00"]``), one
        window is computed for each of them, and the column ``departure`` is added to the result.
        This makes it possible to analyse how accessibility changes during the day.
    max_time, max_rides
        The longest travel time, in minutes, and the maximum number of rides.
    board_slack
        The minutes between reaching a stop and boarding a trip there (1, as in R5).
    max_walk
        The longest walk, in metres, to the first stop, from the last stop, or entirely on foot.
        By default, it is only limited by ``max_time``.
    percentiles
        The percentiles of the travel times over the departures. The column of the 50th is
        ``time``; the others are named ``time_p<percentile>``.
    backend
        ``"raptor"`` or ``"r5py"``. The latter requires ``osm_pbf``. r5py keeps a copy of each
        file under the name of the file, and then reads that copy. Therefore, when an extract or
        a GTFS file changes, the user should also change its name. The feeds already read are
        named on the basis of their content.
    chunk_size, n_jobs
        The number of origins processed at once, which limits the memory needed (when ``None``,
        it is chosen on the basis of the network), and the number of chunks processed in parallel
        threads.

    Returns
    -------
    pandas.DataFrame
        ``origin`` and ``destination`` (index labels), ``departure`` when several departures are
        provided, and the columns of the percentiles. The table includes the pairs that are
        reached within ``max_time`` in at least one of the percentiles (the others are NaN).
    """
    percentiles = [int(p) for p in percentiles]
    percentiles = sorted(set(percentiles) | ({50} if len(percentiles) == 0 else set()))
    several = not np.isscalar(departure)  # a time, or minutes (NumPy's too)
    departures = list(departure) if several else [departure]
    if not departures:
        raise ValueError("no departure given")
    windows = [_window(value, window) for value in departures]
    if backend not in ("raptor", "r5py"):
        raise ValueError("backend must be 'raptor' or 'r5py'")
    if isinstance(feeds, Timetable):
        if backend == "r5py":
            raise ValueError("the r5py backend reads the feeds: pass them, not a Timetable")
        timetable = feeds
    else:
        feeds = list(feeds)
        if date is None:
            date = common_service_date(feeds)
        if backend == "r5py":
            if wheelchair:
                raise ValueError("the r5py backend does not take wheelchair")
            frames = [
                _r5py_matrix(
                    feeds,
                    origins,
                    destinations,
                    osm_pbf=osm_pbf,
                    date=date,
                    start=start,
                    window=window,
                    max_time=max_time,
                    max_rides=max_rides,
                    walking_speed=walking_speed,
                    max_walk=max_walk,
                    percentiles=percentiles,
                )
                for start, _ in windows
            ]
            return _labelled(frames, departures, several)
        if nodes_gdf is None or edges_gdf is None:
            raise ValueError("the raptor backend needs the walking network (nodes_gdf, edges_gdf)")
        timetable = prepare_timetable(
            feeds,
            nodes_gdf,
            edges_gdf,
            date=date,
            start=min(start for start, _ in windows),
            end=max(end for _, end in windows) + max_time,
            walking_speed=walking_speed,
            transfer_distance=transfer_distance,
            wheelchair=wheelchair,
            node_id=node_id,
        )
    frames = [
        _query(
            timetable,
            origins,
            destinations,
            start=start,
            end=end,
            step=step,
            max_time=max_time,
            max_rides=max_rides,
            board_slack=board_slack,
            max_walk=max_walk,
            percentiles=percentiles,
            chunk_size=chunk_size,
            n_jobs=n_jobs,
        )
        for start, end in windows
    ]
    return _labelled(frames, departures, several)


def _labelled(frames, departures, several: bool) -> pd.DataFrame:
    if not several:
        return frames[0]
    labelled = [
        frame.assign(
            departure=value if isinstance(value, str) else minutes_to_gtfs_time(float(value))
        )
        for frame, value in zip(frames, departures, strict=True)
    ]
    matrix = pd.concat(labelled, ignore_index=True)
    columns = ["origin", "destination", "departure"]
    return matrix[columns + [c for c in matrix.columns if c not in columns]]


def _raptor_paths(access, patterns, transfers, departure, max_rides, deadline, slack):
    """Run RAPTOR for one query, as in :func:`_raptor`, and keep how each stop was reached.

    For each round, the function returns the arrivals after the rides and after the walks. It
    also returns the rides (pattern, trip, boarding and alighting columns) and the walks (the
    previous stop and the minutes) that correspond to them.
    """
    n_stops = len(access)
    best = departure + access
    rides_label, labels, rides, walks = [best.copy()], [best.copy()], [{}], [{}]
    source, target, weight = transfers
    order = np.argsort(source, kind="stable")
    source, target, weight = source[order], target[order], weight[order]
    first_edge = np.searchsorted(source, np.arange(n_stops), side="left")
    last_edge = np.searchsorted(source, np.arange(n_stops), side="right")
    marked = np.isfinite(best)
    for _ in range(max_rides):
        new = best.copy()
        rode: dict[int, tuple] = {}
        for number, pattern in enumerate(patterns):
            here = marked[pattern.stops]
            if not here.any():
                continue
            count = len(pattern.departures)
            trip, board = count, -1
            for column in range(int(np.argmax(here)), len(pattern.stops)):
                stop = int(pattern.stops[column])
                if trip < count:
                    arrival = pattern.arrivals[trip, column]
                    if arrival <= deadline and arrival < new[stop]:
                        new[stop] = arrival
                        rode[stop] = (number, trip, board, column)
                if np.isfinite(best[stop]):
                    found = int(
                        np.searchsorted(
                            pattern.departures[:, column], best[stop] + slack, side="left"
                        )
                    )
                    if found < trip:
                        trip, board = found, column
        improved = np.flatnonzero(new < best)
        if not len(improved):
            break
        walked = new.copy()
        walked_from: dict[int, tuple] = {}
        for stop in improved:
            for edge in range(first_edge[stop], last_edge[stop]):
                arrival = new[stop] + weight[edge]
                to = int(target[edge])
                if arrival <= deadline and arrival < walked[to]:
                    walked[to] = arrival
                    walked_from[to] = (int(stop), float(weight[edge]))
        rides_label.append(new)
        labels.append(walked)
        rides.append(rode)
        walks.append(walked_from)
        marked = walked < best
        best = walked
    return rides_label, labels, rides, walks


def timetable_itinerary(
    timetable: Timetable,
    origin,
    destination,
    departure: str | float = "08:00:00",
    *,
    max_time: float = 60.0,
    max_rides: int = 4,
    board_slack: float = 1.0,
    max_walk: float | None = None,
) -> pd.DataFrame:
    """Return the fastest journey from ``origin`` to ``destination``, leg by leg.

    The journey leaves at ``departure``. It is the one considered in
    :func:`timetable_travel_time_matrix`. When several journeys are equally fast, the one with
    the fewest rides is returned. The function is useful for identifying the routes behind a
    travel time, or the reasons for a difference with another journey planner.

    Parameters
    ----------
    timetable
        The timetable returned by :func:`prepare_timetable`.
    origin, destination
        A point (a geometry in the CRS of the network, or a GeoDataFrame or GeoSeries with one
        point).
    departure
        A GTFS time, or minutes after midnight.
    max_time, max_rides, board_slack, max_walk
        See :func:`timetable_travel_time_matrix`.

    Returns
    -------
    pandas.DataFrame
        One row per leg, with ``mode`` (``walk`` or the mode of the route), ``route`` (its short
        name), ``trip_id``, ``headsign``, ``from`` and ``to`` (names of the stops; ``origin`` and
        ``destination`` at the ends), ``departure`` and ``arrival`` (GTFS times), ``minutes`` and
        ``wait`` (the minutes at the stop before a ride). The table is empty when ``destination``
        is not reached within ``max_time``.
    """
    tt = timetable
    start = _minutes(departure)
    if start < tt.span[0] - 1e-9 or start + max_time > tt.span[1] + 1e-9:
        raise ValueError("the journey falls outside the timetable's span")
    origins = _as_points(origin, tt.nodes.crs).iloc[:1]
    destinations = _as_points(destination, tt.nodes.crs).iloc[:1]
    walk_limit = max_time * tt.walking_speed / 60.0
    if max_walk is not None:
        walk_limit = min(walk_limit, float(max_walk))
    access, egress, direct = _access(
        tt, _ends_of(tt, origins), _ends_of(tt, destinations), origins, destinations, walk_limit
    )
    n_stops = len(tt.stops)
    walk = np.full(n_stops, np.inf)
    np.minimum.at(walk, access["b"].to_numpy(), access["minutes"].to_numpy())
    leave = np.full(n_stops, np.inf)
    np.minimum.at(leave, egress["a"].to_numpy(), egress["minutes"].to_numpy())
    deadline = start + max_time
    rides_label, labels, rides, walks = _raptor_paths(
        walk, tt.patterns, tt.transfers, start, max_rides, deadline, board_slack
    )
    on_foot = direct["minutes"].min() if len(direct) else np.inf
    best, best_round, best_stop = start + on_foot, -1, -1
    for number, label in enumerate(labels):
        arrival = label + leave
        stop = int(np.argmin(arrival))
        if arrival[stop] < best - 1e-9:
            best, best_round, best_stop = float(arrival[stop]), number, stop
    columns = ["mode", "route", "trip_id", "headsign", "from", "to", "departure", "arrival"]
    if best - start > max_time + 1e-9:
        return pd.DataFrame(columns=[*columns, "minutes", "wait"])
    if best_round < 0:
        legs = [("walk", None, None, None, "origin", "destination", start, best)]
    else:
        names = tt.stops["stop_name"].to_numpy()
        legs = [
            (
                "walk",
                None,
                None,
                None,
                names[best_stop],
                "destination",
                labels[best_round][best_stop],
                best,
            )
        ]
        stop, number = best_stop, best_round
        while True:
            while number > 0 and stop not in rides[number] and stop not in walks[number]:
                number -= 1
            if number == 0:
                legs.append(
                    ("walk", None, None, None, "origin", names[stop], start, start + walk[stop])
                )
                break
            if stop in walks[number]:
                came_from, minutes = walks[number][stop]
                arrived = rides_label[number][came_from]
                legs.append(
                    (
                        "walk",
                        None,
                        None,
                        None,
                        names[came_from],
                        names[stop],
                        arrived,
                        arrived + minutes,
                    )
                )
                stop = came_from
            pattern_number, trip, board, alight = rides[number][stop]
            pattern = tt.patterns[pattern_number]
            key = pattern.trips[trip]
            info = tt.trips.loc[key] if key in tt.trips.index else pd.Series(dtype=object)
            route_type = info.get("route_type")
            legs.append(
                (
                    route_type_to_mode(route_type) if pd.notna(route_type) else "transit",
                    info.get("route_short_name")
                    if pd.notna(info.get("route_short_name"))
                    else info.get("route_id"),
                    info.get("trip_id"),
                    info.get("headsign"),
                    names[pattern.stops[board]],
                    names[pattern.stops[alight]],
                    pattern.departures[trip, board],
                    pattern.arrivals[trip, alight],
                )
            )
            stop, number = int(pattern.stops[board]), number - 1
        legs.reverse()
    out = pd.DataFrame(legs, columns=columns)
    out["minutes"] = out["arrival"] - out["departure"]
    previous = out["arrival"].shift(1).fillna(start)
    out["wait"] = (out["departure"] - previous).where(out["mode"].ne("walk"), 0.0)
    # a walk leaves as soon as the last leg ends: shown so, its wait is the next ride's
    for column in ("departure", "arrival"):
        out[column] = minutes_to_gtfs_time(out[column].round(4))
    return out


def timetable_isochrone_grid(
    timetable: Timetable,
    origins,
    *,
    side_length: float = 100.0,
    study_area=None,
    shape: str = "hex",
    departure: str | float = "08:00:00",
    window: float = 60.0,
    step: float = 5.0,
    max_time: float = 60.0,
    max_rides: int = 4,
    board_slack: float = 1.0,
    max_walk: float | None = None,
    percentiles: Sequence[int] = (50,),
    n_jobs: int = 1,
) -> gpd.GeoDataFrame:
    """Compute the travel times on the timetable from the nearest origin to each cell of a grid.

    The function is similar to :func:`isochrone_grid`, but the journeys start every ``step``
    minutes of the window and are based on the timetable, as in
    :func:`timetable_travel_time_matrix`. The grid (hexagons or squares with side
    ``side_length``) covers the cells that are crossed by a street, within ``study_area`` when
    provided. For each departure, the fastest origin is considered. Each cell is assigned the
    percentiles of the travel time to its centre, or NaN beyond ``max_time``.
    """
    if shape not in {"hex", "square"}:
        raise ValueError("shape must be 'hex' or 'square'")
    make_grid = create_hex_grid if shape == "hex" else create_square_grid
    streets = timetable.streets
    extent = gpd.GeoDataFrame(
        geometry=[shapely.box(*streets.total_bounds).buffer(side_length, join_style="mitre")],
        crs=streets.crs,
    )
    grid = make_grid(extent, side_length=side_length, study_area=study_area)
    has_street = gpd.sjoin(grid, streets[["geometry"]], how="inner", predicate="intersects")
    grid = grid.loc[grid.index.isin(has_street.index)].reset_index(drop=True)
    start, end = _window(departure, window)
    matrix = _query(
        timetable,
        _as_points(origins, timetable.nodes.crs),
        grid,
        start=start,
        end=end,
        step=step,
        max_time=max_time,
        max_rides=max_rides,
        board_slack=board_slack,
        max_walk=max_walk,
        percentiles=sorted({int(p) for p in percentiles} or {50}),
        chunk_size=None,
        n_jobs=n_jobs,
    )
    columns = [c for c in matrix.columns if c.startswith("time")]
    fastest = matrix.groupby("destination")[columns].min()
    return grid.join(fastest)


def _with_stop_times(feed: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Remove from the feed the trips without stop times (e.g. the ones left out by a time window)."""
    feed = dict(feed)
    trips = feed["trips"]
    feed["trips"] = trips.loc[trips["trip_id"].isin(feed["stop_times"]["trip_id"])]
    return feed


def _r5py_matrix(
    feeds,
    origins,
    destinations,
    *,
    osm_pbf,
    date,
    start,
    window,
    max_time,
    max_rides,
    walking_speed,
    max_walk,
    percentiles,
) -> pd.DataFrame:
    try:
        import r5py
    except ImportError as error:
        raise ImportError(
            "the r5py backend needs r5py and Java 21: pip install gtfs-access[r5]"
        ) from error
    if osm_pbf is None:
        raise ValueError("the r5py backend needs an OpenStreetMap extract (osm_pbf)")

    def points(gdf):
        metric = gdf.to_crs(gdf.estimate_utm_crs()) if not gdf.crs.is_projected else gdf
        return gpd.GeoDataFrame(
            {"id": np.arange(len(gdf))},
            geometry=metric.geometry.centroid.to_crs(4326).to_numpy(),
            crs=4326,
        )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        files = []
        for number, feed in enumerate(feeds):
            if isinstance(feed, Mapping):  # read already: written out for R5
                written = write_feed(_with_stop_times(feed), Path(folder) / f"feed_{number}.zip")
                # r5py keeps a copy of each GTFS file by its name: name it by its contents
                digest = hashlib.sha256(written.read_bytes()).hexdigest()[:20]
                feed = written.rename(written.with_name(f"gtfs_{digest}.zip"))
            files.append(str(feed))
        network = r5py.TransportNetwork(str(osm_pbf), files)
        extra = {}
        if max_walk is not None:
            extra["max_time_walking"] = dt.timedelta(minutes=float(max_walk) * 60.0 / walking_speed)
        first = dt.datetime.combine(date, dt.time()) + dt.timedelta(minutes=start)
        matrix = r5py.TravelTimeMatrix(
            network,
            origins=points(origins),
            destinations=points(destinations),
            departure=first,
            departure_time_window=dt.timedelta(minutes=window),
            percentiles=list(percentiles),
            transport_modes=[r5py.TransportMode.TRANSIT, r5py.TransportMode.WALK],
            max_time=dt.timedelta(minutes=max_time),
            speed_walking=walking_speed / 1000.0,
            max_public_transport_rides=max_rides,
            **extra,
        )
    matrix = pd.DataFrame(matrix)
    columns = _columns(percentiles)
    if len(percentiles) == 1:
        renames = {"travel_time": columns[percentiles[0]]}
    else:
        renames = {f"travel_time_p{p}": columns[p] for p in percentiles}
    matrix = matrix.rename(columns={"from_id": "origin", "to_id": "destination", **renames})
    matrix = matrix.dropna(subset=list(columns.values()), how="all")
    matrix["origin"] = origins.index.to_numpy()[matrix["origin"].to_numpy(int)]
    matrix["destination"] = destinations.index.to_numpy()[matrix["destination"].to_numpy(int)]
    keep = ["origin", "destination", *(columns[p] for p in percentiles)]
    return matrix[keep].astype({columns[p]: float for p in percentiles}).reset_index(drop=True)
