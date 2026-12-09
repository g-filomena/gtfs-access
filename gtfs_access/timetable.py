"""Travel times on the timetable: when the vehicles actually leave, rather than expected waits.

:func:`build_multiplex` charges half the headway of each route as the wait: a fair average,
but blind to timed connections, to gaps in service and to the time of departure.
:func:`timetable_travel_time_matrix` instead follows the trips of a day, as journey
planners do, from each origin at every ``step`` minutes of a departure window, and gives
the median (and other percentiles) of the travel times to each destination.

Two backends give the same table:

- ``"raptor"`` (the default): RAPTOR (Delling, Pajor and Werneck, 2015), in NumPy, on the
  walking network given (as :func:`walk_network` returns);
- ``"r5py"``: Conveyal's R5 through r5py (``pip install gtfs-access[r5]``; it needs Java 21
  and an OpenStreetMap ``.pbf`` extract of the area). R5 routes walking on its own
  network, built from the extract, and departs every minute of the window.
"""

from __future__ import annotations

import datetime as dt
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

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
from .network import _ends, _mainland, _point_keys, _snap, network_distances

_OFFSET = 1.0e5  # minutes: larger than any time of a day's timetable


@dataclass
class _Pattern:
    stops: np.ndarray  # stop indices, in order (a stop may come twice)
    departures: np.ndarray  # trips x stops, minutes, each column ascending
    arrivals: np.ndarray  # trips x stops, minutes, each column ascending
    padded: np.ndarray  # the arrivals, and a row of inf for "no trip"
    flat: np.ndarray  # departures column by column, column j offset by j * _OFFSET


def _fifo_groups(departures: np.ndarray, arrivals: np.ndarray) -> list[np.ndarray]:
    """Split the trips of a pattern (sorted by first departure) into groups none overtakes in."""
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


def _pattern(stops: np.ndarray, departures: np.ndarray, arrivals: np.ndarray) -> _Pattern:
    offsets = np.arange(len(stops)) * _OFFSET
    flat = (departures + offsets).T.ravel()
    padded = np.vstack([arrivals, np.full((1, len(stops)), np.inf)])
    return _Pattern(stops, departures, arrivals, padded, flat)


_MARGIN = 180.0  # minutes read beyond the window, so that the trips crossing it are whole


def _read_timetable(feeds, date: dt.date, window: tuple[float, float]):
    """The stops, and the stop times of the trips running on ``date`` that cross ``window``.

    Trips are kept whole: cut at the window, each would follow a sequence of stops of its
    own, and RAPTOR scans each sequence (pattern) once per round. The trips of the day
    before count too, at their times past midnight (``25:10:00`` is 01:10 on ``date``):
    the night buses of the evening before, a train that left before midnight.
    """
    start, end = window
    gtfs_window = None
    if end - start + 2 * _MARGIN < 24 * 60:
        # times are matched modulo 24 hours, so this keeps the day before's past midnight
        gtfs_window = (
            minutes_to_gtfs_time((start - _MARGIN) % (24 * 60)),
            minutes_to_gtfs_time(end + _MARGIN),
        )
    days = ((0, date), (1, date - dt.timedelta(days=1)))  # how many days before ``date``
    stop_frames, time_frames = [], []
    for number, feed in enumerate(feeds):
        if isinstance(feed, Mapping):
            feed = dict(feed)
            feed["stop_times"] = interpolate_stop_times(feed["stop_times"])
            feed = expand_frequencies(feed)
        else:
            feed = read_feed(feed, time_window=gtfs_window, shapes=False)
        trips = feed["trips"]
        running = {back: services_on_date(feed, day) for back, day in days}
        either = trips["service_id"].astype(str).isin(set().union(*running.values()))
        stop_times = feed["stop_times"]
        stop_times = stop_times.loc[stop_times["trip_id"].isin(trips.loc[either, "trip_id"])]
        stop_times = pd.DataFrame(
            {
                "trip_id": stop_times["trip_id"].astype(str),
                "stop": f"{number}:" + stop_times["stop_id"].astype(str),
                "sequence": pd.to_numeric(stop_times["stop_sequence"], errors="coerce"),
                "arrival": gtfs_time_to_minutes(_stop_time(stop_times, "arrival_time")),
                "departure": gtfs_time_to_minutes(_stop_time(stop_times, "departure_time")),
            }
        ).dropna()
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
        stops = feed["stops"]
        stop_frames.append(
            pd.DataFrame(
                {
                    "stop": f"{number}:" + stops["stop_id"].astype(str),
                    "lon": pd.to_numeric(stops["stop_lon"], errors="coerce"),
                    "lat": pd.to_numeric(stops["stop_lat"], errors="coerce"),
                }
            )
        )
    stop_times = pd.concat(time_frames, ignore_index=True)
    stops = pd.concat(stop_frames, ignore_index=True).dropna()
    stops = stops.loc[stops["stop"].isin(stop_times["stop"].unique())].drop_duplicates("stop")
    stops = gpd.GeoDataFrame(
        stops[["stop"]].reset_index(drop=True),
        geometry=gpd.points_from_xy(stops["lon"], stops["lat"]),
        crs=4326,
    )
    stop_times = stop_times.loc[stop_times["stop"].isin(stops["stop"])]
    return stops, stop_times


def _patterns(stop_times: pd.DataFrame, stop_index: pd.Index) -> list[_Pattern]:
    """Group the trips by their sequence of stops, as RAPTOR's routes, FIFO within each."""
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
        for group in _fifo_groups(departures, arrivals):
            patterns.append(_pattern(stops, departures[group], arrivals[group]))
        position += rows
        trip += count
    return patterns


def _walks(nodes, edges, start: pd.DataFrame, end: pd.DataFrame, metres: float, node_id: str):
    """Walking distances, in metres, between two sets of snapped points, within ``metres``.

    Through the ends of their streets, or along the street when both are on the same one.
    A pair may come more than once: the shortest counts. Points farther than ``metres``
    from any street (stops outside the network) are out of reach.
    """
    start = start.loc[start["off"].le(metres)]
    end = end.loc[end["off"].le(metres)]
    start_ends, end_ends = _ends(start), _ends(end)
    reach = network_distances(
        nodes,
        edges,
        start_ends["node"].unique(),
        cutoff=metres,
        targets=end_ends["node"].unique(),
        node_id=node_id,
        oneway=None,
    )
    pairs = start_ends.merge(reach, left_on="node", right_on="source").merge(
        end_ends, left_on="target", right_on="node", suffixes=("_a", "_b")
    )
    pairs["metres"] = pairs["snap_a"] + pairs["distance"] + pairs["snap_b"]
    same = start.merge(end, on="edge", suffixes=("_a", "_b"))
    same["metres"] = same["off_a"] + (same["along_a"] - same["along_b"]).abs() + same["off_b"]
    pairs = pd.concat(
        [pairs[["label_a", "label_b", "metres"]], same[["label_a", "label_b", "metres"]]],
        ignore_index=True,
    )
    pairs = pairs.loc[pairs["metres"].le(metres)]
    pairs = pairs.groupby(["label_a", "label_b"], as_index=False)["metres"].min()
    return pairs.rename(columns={"label_a": "a", "label_b": "b"})


def _min_plus(labels, source, target, weight, width: int, *, active=None, budget=1.0e7):
    """``out[q, t] = min over edges (s, t, w) of labels[q, s] + w``; inf where no edge.

    The edges are sorted by target; with ``active`` (a mask of the sources), only those
    from active sources count. They are taken in blocks of about ``budget`` values.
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
    """Earliest arrival at every stop, for each query (row of ``access``), with RAPTOR.

    Each round scans the patterns that serve a stop improved in the round before (marked),
    from the first such stop, for the queries that marked one: the others would only find
    the arrivals of the round before again. A trip is boarded ``slack`` minutes or more
    after reaching its stop.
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
    """Drop the stops that no query reaches in time, and the patterns left with one stop.

    One relaxed query, leaving at the first departure with the shortest access walk to every
    stop, arrives everywhere no later than any real query: a stop it does not reach by the
    last deadline is out of reach for all.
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


def _window(departure, window: float) -> tuple[float, float]:
    start = gtfs_time_to_minutes(departure) if isinstance(departure, str) else float(departure)
    if np.isnan(start):
        raise ValueError(f"invalid departure time {departure!r}")
    return start, start + float(window)


def _summarise(times: np.ndarray, percentiles: Sequence[int], max_time: float) -> dict:
    """Percentiles over the departures (axis 1) of origins x departures x destinations."""
    finite = np.where(np.isfinite(times), times, 1.0e9)
    values = np.percentile(finite, list(percentiles), axis=1, method="linear")
    return {
        p: np.where(value <= max_time, value, np.nan)
        for p, value in zip(percentiles, values, strict=True)
    }


def _columns(percentiles: Sequence[int]) -> dict[int, str]:
    return {p: "time" if p == 50 else f"time_p{p}" for p in percentiles}


def timetable_travel_time_matrix(
    feeds: Sequence[str | Path | Mapping[str, pd.DataFrame]],
    nodes_gdf: gpd.GeoDataFrame | None,
    edges_gdf: gpd.GeoDataFrame | None,
    origins: gpd.GeoDataFrame,
    destinations: gpd.GeoDataFrame,
    *,
    date: dt.date | None = None,
    departure: str | float = "08:00:00",
    window: float = 60.0,
    step: float = 5.0,
    max_time: float = 60.0,
    max_rides: int = 4,
    board_slack: float = 1.0,
    walking_speed: float = 4800.0,
    max_walk: float | None = None,
    transfer_distance: float = 500.0,
    percentiles: Sequence[int] = (50,),
    node_id: str = "nodeID",
    backend: str = "raptor",
    osm_pbf: str | Path | None = None,
    chunk_size: int | None = None,
) -> pd.DataFrame:
    """Travel times on the timetable, in minutes, from each origin to each destination.

    Leaving each origin every ``step`` minutes from ``departure`` for ``window`` minutes,
    the earliest arrival at each destination is found with walks and up to ``max_rides``
    rides on the trips that run on ``date``; the travel times are then summarised over the
    departures by their ``percentiles``. A destination reached on foot alone counts too.

    Parameters
    ----------
    feeds
        GTFS archives or folders, or feeds already read (``read_feed``; ``"r5py"`` gets
        them written to a temporary archive). The trips of the day before ``date`` count
        at their times past midnight (``25:10:00`` is 01:10).
    nodes_gdf, edges_gdf
        The walking network (as :func:`walk_network` returns: edges with ``u`` and ``v``),
        in a projected CRS. Origins, destinations and stops are placed on their nearest
        street, and the way to it is walked; not on the network's islands (parts with less
        than 1% of its nodes, or 40), from which nothing is reached. Not used by ``"r5py"``.
    origins, destinations
        Points, or polygons at their centroid (grid cells); identified by their index.
    date
        The day of the timetable; by default, a weekday on which all the feeds run in full
        (:func:`common_service_date`).
    departure, window, step
        The first departure (a GTFS time or minutes after midnight), the minutes of the
        window, and the minutes between departures (R5 departs every minute).
    max_time, max_rides
        The longest trip, in minutes, and the most rides in it.
    board_slack
        Minutes between reaching a stop and boarding a trip there, as R5's (1).
    walking_speed
        Metres per hour (4.8 km/h, as PTAL).
    max_walk
        The longest walk, in metres, to the first stop, from the last stop, or on foot alone;
        by default as far as ``max_time`` allows.
    transfer_distance
        The longest walk between two stops, in metres, to change.
    percentiles
        Of the travel times over the departures; 50 gives ``time``, others
        ``time_p<percentile>``.
    backend
        ``"raptor"`` or ``"r5py"`` (which needs ``osm_pbf``).
    chunk_size
        The origins routed at once, which bounds memory; chosen from the network if
        ``None``.

    Returns
    -------
    pandas.DataFrame
        ``origin``, ``destination`` (index labels) and the percentile columns, for the
        pairs reached within ``max_time`` at any of them (NaN at the others).
    """
    percentiles = sorted({int(p) for p in percentiles} | ({50} if not percentiles else set()))
    feeds = list(feeds)
    if date is None:
        date = common_service_date(feeds)
    start, end = _window(departure, window)
    if backend == "r5py":
        return _r5py_matrix(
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
    if backend != "raptor":
        raise ValueError("backend must be 'raptor' or 'r5py'")
    if nodes_gdf is None or edges_gdf is None:
        raise ValueError("the raptor backend needs the walking network (nodes_gdf, edges_gdf)")
    if not nodes_gdf.crs or not nodes_gdf.crs.is_projected:
        raise ValueError("the walking network must be in a projected CRS, in metres")

    walk_limit = max_time * walking_speed / 60.0
    if max_walk is not None:
        walk_limit = min(walk_limit, float(max_walk))
    stops, stop_times = _read_timetable(feeds, date, (start, end + max_time))
    stop_index = pd.Index(stops["stop"])
    patterns = _patterns(stop_times, stop_index)

    mainland = _mainland(nodes_gdf, edges_gdf, node_id)
    snapped_stops = _snap(stops, nodes_gdf, mainland, node_id)
    snapped_origins = _snap(origins, nodes_gdf, mainland, node_id)
    snapped_destinations = _snap(destinations, nodes_gdf, mainland, node_id)
    to_minutes = 60.0 / walking_speed

    transfers = _walks(
        nodes_gdf, edges_gdf, snapped_stops, snapped_stops, transfer_distance, node_id
    )
    transfers = transfers.loc[transfers["a"].ne(transfers["b"])]
    transfers = _sorted_edges(transfers, transfers["metres"] * to_minutes)
    access = _walks(nodes_gdf, edges_gdf, snapped_origins, snapped_stops, walk_limit, node_id)
    egress = _walks(
        nodes_gdf, edges_gdf, snapped_destinations, snapped_stops, walk_limit, node_id
    ).rename(columns={"a": "b", "b": "a"})
    egress = _sorted_edges(egress, egress["metres"] * to_minutes)
    direct = _walks(
        nodes_gdf, edges_gdf, snapped_origins, snapped_destinations, walk_limit, node_id
    )
    direct["minutes"] = direct["metres"] * to_minutes
    # an origin that is also a destination is reached at once
    here = pd.DataFrame(
        {"a": np.arange(len(origins)), "key": _point_keys(origins, nodes_gdf.crs)}
    ).merge(
        pd.DataFrame(
            {"b": np.arange(len(destinations)), "key": _point_keys(destinations, nodes_gdf.crs)}
        ),
        on="key",
    )
    direct = pd.concat(
        [direct, here[["a", "b"]].assign(metres=0.0, minutes=0.0)], ignore_index=True
    )

    times_of_day = np.arange(start, end, float(step))
    n_stops, n_destinations = len(stops), len(destinations)
    access_minutes = access["metres"].to_numpy() * to_minutes
    keep, index, patterns, transfers, egress = _prune(
        (access["b"].to_numpy(), access_minutes),
        patterns,
        transfers,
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
    out = []
    for first in range(0, len(origins), chunk_size):
        chunk = np.arange(first, min(first + chunk_size, len(origins)))
        walk = np.full((len(chunk), n_stops), np.inf)
        on_foot = np.full((len(chunk), n_destinations), np.inf)
        for row, origin in enumerate(chunk):
            if origin in access_by_origin.groups:
                reach = access_by_origin.get_group(origin)
                np.minimum.at(walk[row], reach["b"].to_numpy(), reach["metres"] * to_minutes)
            if origin in direct_by_origin.groups:
                reach = direct_by_origin.get_group(origin)
                np.minimum.at(on_foot[row], reach["b"].to_numpy(), reach["minutes"].to_numpy())
        query_access = np.repeat(walk, len(times_of_day), axis=0)
        query_departures = np.tile(times_of_day, len(chunk))
        deadline = query_departures + max_time
        best = _raptor(
            query_access,
            patterns,
            transfers,
            query_departures,
            max_rides,
            deadline,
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
        out.append(frame.dropna(subset=list(columns.values()), how="all"))
    matrix = pd.concat(out, ignore_index=True)
    matrix["origin"] = origins.index.to_numpy()[matrix["origin"].to_numpy()]
    matrix["destination"] = destinations.index.to_numpy()[matrix["destination"].to_numpy()]
    return matrix.reset_index(drop=True)


def _with_stop_times(feed: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """The feed without the trips that have no stop times (cut off by a time window)."""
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
                feed = write_feed(_with_stop_times(feed), Path(folder) / f"feed_{number}.zip")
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
