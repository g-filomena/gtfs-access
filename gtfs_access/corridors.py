"""Public transport frequency along street segments, and origin-destination desire lines.

These functions generalise the methods developed for the Cyprus public transport study (MIC). The
frequency of the routes is transferred to a street network, so that corridors can be mapped and
compared. The OD demand between stops is represented through straight desire lines.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString


def _perpendicular_at_midpoint(line, half_length: float):
    if line is None or line.is_empty or line.length == 0:
        return line
    mid = line.interpolate(0.5, normalized=True)
    step = min(line.length / 100.0, 1.0)
    before = line.interpolate(max(line.length / 2 - step, 0))
    after = line.interpolate(min(line.length / 2 + step, line.length))
    dx, dy = after.x - before.x, after.y - before.y
    norm = np.hypot(dx, dy)
    if norm == 0:
        return line
    nx_, ny_ = -dy / norm * half_length, dx / norm * half_length
    return LineString([(mid.x - nx_, mid.y - ny_), (mid.x + nx_, mid.y + ny_)])


def segment_transects(edges_gdf: gpd.GeoDataFrame, half_length: float) -> gpd.GeoSeries:
    """Create a short line perpendicular to each segment, at its midpoint.

    Each transect extends ``half_length`` on both sides of the segment. When the routes are
    intersected with the transect, rather than with the entire segment, only the routes that run
    *along* the segment are counted. The ones that touch its end nodes or cross it at a junction
    are not. ``half_length`` should be large enough to include the distance between the geometry
    of the routes and the centre line of the street (e.g. 20-40 m when the routes are drawn from
    the coordinates of the stops).
    """
    return edges_gdf.geometry.map(lambda line: _perpendicular_at_midpoint(line, half_length))


def route_frequency_on(
    targets: gpd.GeoDataFrame,
    routes_gdf: gpd.GeoDataFrame,
    *,
    freq_column: str = "freq",
    line_column: str = "route_id",
    direction_column: str | None = None,
    group_column: str | None = None,
    transect: float | None = None,
    buffer: float = 0.0,
) -> pd.DataFrame:
    """Compute the public transport frequency on each target (street segments, stops, areas).

    A route is assigned to a target when their geometries intersect. The frequency is computed as
    follows:

    1. The frequencies of the variants of each line are summed (e.g. the shape variants returned
       by :func:`load_feeds`).
    2. When ``direction_column`` is provided, the sum is computed for each direction, and then
       averaged across the directions of the line. In this case, the result is the frequency *per
       direction* of the corridor.
    3. The values of the lines are summed.

    Parameters
    ----------
    targets:
        The geometries for which the frequency is computed, in the same CRS as ``routes_gdf``.
    routes_gdf:
        The routes, one row per route (or variant), with a frequency column.
    freq_column, line_column, direction_column:
        The columns of ``routes_gdf`` that contain the frequency, the identifier of the line and,
        optionally, the direction.
    group_column:
        An optional column of ``routes_gdf`` (e.g. ``route_type``, the agency, a service class).
        When provided, one column per value is returned, in addition to the total.
    transect:
        When provided, the targets are lines, and each of them is replaced by its transect with
        this half length (see :func:`segment_transects`).
    buffer:
        The buffer applied to the targets before the intersection (e.g. around the stops).

    Returns
    -------
    pandas.DataFrame
        The frequencies, with the index of ``targets``: ``freq`` (all the routes) and, when
        ``group_column`` is provided, one column ``freq_<value>`` for each group. The value is 0
        for the targets without routes.
    """
    missing = {freq_column, line_column} - set(routes_gdf.columns)
    if direction_column:
        missing |= {direction_column} - set(routes_gdf.columns)
    if group_column:
        missing |= {group_column} - set(routes_gdf.columns)
    if missing:
        raise KeyError(f"routes_gdf missing columns: {sorted(missing)}")
    if targets.crs != routes_gdf.crs:
        raise ValueError("targets and routes_gdf must share the same CRS")

    geometry = targets.geometry
    if transect is not None:
        geometry = segment_transects(targets, transect)
    if buffer:
        geometry = geometry.buffer(buffer)
    probes = gpd.GeoDataFrame({"_target": targets.index}, geometry=geometry.values, crs=targets.crs)

    keep = [c for c in (freq_column, line_column, direction_column, group_column) if c] + [
        "geometry"
    ]
    hits = gpd.sjoin(probes, routes_gdf[keep], how="inner", predicate="intersects")

    def corridor_frequency(frame: pd.DataFrame) -> pd.Series:
        if direction_column:
            per_direction = frame.groupby(["_target", line_column, direction_column])[
                freq_column
            ].sum()
            per_line = per_direction.groupby(level=["_target", line_column]).mean()
        else:
            per_line = frame.groupby(["_target", line_column])[freq_column].sum()
        return per_line.groupby(level="_target").sum()

    out = pd.DataFrame(index=targets.index)
    out["freq"] = corridor_frequency(hits).reindex(targets.index, fill_value=0)
    if group_column:
        for value, frame in hits.groupby(group_column):
            out[f"freq_{value}"] = corridor_frequency(frame).reindex(targets.index, fill_value=0)
    return out


def desire_lines(
    od: pd.DataFrame,
    stops_gdf: gpd.GeoDataFrame,
    *,
    origin: str = "origin",
    destination: str = "destination",
    value: str = "trips",
    stop_id: str = "stop_id",
    aggfunc: str = "sum",
    directed: bool = True,
) -> gpd.GeoDataFrame:
    """Create straight lines between pairs of OD stops, with the aggregated demand.

    The pairs whose stops are missing from ``stops_gdf``, and the ones with the same origin and
    destination, are dropped.

    Parameters
    ----------
    od:
        The demand, one row per observation (e.g. passengers by day), with origin, destination
        and value.
    stops_gdf:
        The stops, with ``stop_id`` and a point geometry.
    aggfunc:
        It indicates how the observations of the same pair are combined (``"sum"``, ``"mean"``,
        ...).
    directed:
        When ``False``, A->B and B->A are merged into one line.
    """
    od = od[[origin, destination, value]].copy()
    od = od.loc[od[origin] != od[destination]]
    if not directed:
        swap = od[origin].astype(str) > od[destination].astype(str)
        od.loc[swap, [origin, destination]] = od.loc[swap, [destination, origin]].values
    pairs = od.groupby([origin, destination], as_index=False)[value].agg(aggfunc)

    points = stops_gdf.drop_duplicates(stop_id).set_index(stop_id).geometry
    start = points.reindex(pairs[origin]).values
    end = points.reindex(pairs[destination]).values
    valid = ~(pd.isna(start) | pd.isna(end))
    pairs = pairs.loc[valid].reset_index(drop=True)
    lines = [LineString([a, b]) for a, b in zip(start[valid], end[valid], strict=True)]
    return gpd.GeoDataFrame(pairs, geometry=lines, crs=stops_gdf.crs)
