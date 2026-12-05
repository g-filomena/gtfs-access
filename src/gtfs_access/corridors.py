"""Public transport service along street segments, and origin-destination desire lines.

Generalised from the Cyprus public transport study (MIC): route frequencies are transferred onto
a street network, so that corridors can be mapped and compared, and OD demand between stops is
drawn as straight desire lines.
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
    """Short lines perpendicular to each segment at its midpoint, ``half_length`` per side.

    Intersecting routes with a transect, instead of with the whole segment, counts only the
    routes that run *along* the segment, not those that merely touch its end nodes or cross it
    at a junction. ``half_length`` should cover the offset between the route geometries and the
    street centreline (e.g. 20-40 m when routes are drawn from stop coordinates).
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
    """Public transport frequency on each target geometry (street segments, stops, areas).

    A route counts for a target when its geometry intersects the target. Frequencies are
    summed over the route variants of each line (e.g. the shape variants in the output of
    :func:`load_feeds`); with ``direction_column`` they are summed per direction and then
    averaged over the directions of the line, i.e. the result is the frequency *per direction*
    of the corridor. Lines are then summed.

    Parameters
    ----------
    targets:
        Geometries to compute the frequency on, in the same CRS as ``routes_gdf``.
    routes_gdf:
        One row per route (variant), with a frequency column.
    freq_column, line_column, direction_column:
        Columns of ``routes_gdf``: frequency, line identifier, optional direction.
    group_column:
        Optional column of ``routes_gdf`` (e.g. ``route_type``, an agency, a service class):
        one output column per value, plus the total.
    transect:
        If given, targets are lines replaced by their midpoint transect of this half-length
        (see :func:`segment_transects`).
    buffer:
        Buffer applied to the targets before intersecting (e.g. around stop points).

    Returns
    -------
    pandas.DataFrame
        Indexed like ``targets``: ``freq`` (all routes) and, with ``group_column``, one
        ``freq_<value>`` column per group. Targets with no route have 0.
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
    """Straight lines between OD stop pairs, carrying the aggregated demand.

    Parameters
    ----------
    od:
        One row per observation (e.g. passengers by day) with origin, destination and value.
    stops_gdf:
        Stops with ``stop_id`` and point geometry.
    aggfunc:
        How observations of the same pair are combined (``"sum"``, ``"mean"``, ...).
    directed:
        If ``False``, A->B and B->A are merged into one line.

    Pairs whose stops are missing from ``stops_gdf`` and intra-stop pairs are dropped.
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
