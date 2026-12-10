"""Travel times and isochrones on a multiplex network (walking plus public transport)."""

from __future__ import annotations

from collections.abc import Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry.base import BaseGeometry

from .grid import assign_values_to_grid_cells, create_hex_grid, create_square_grid
from .network import _snap, _street_ends, _two_way_on_foot, _walkable, network_distances


def _sources(
    nodes_gdf, edges_gdf, origins, *, node_id: str, layer: str | None, weight: str, to_minutes
):
    """The nodes the origins start from, with the minutes to reach each.

    Origins given as node IDs start there, at 0; geometries are put on their nearest
    street of ``layer`` and start from both its ends (see :func:`travel_time_matrix`).
    Returns the edges (with ``weight``) and a frame of ``node`` and ``snap``.
    """
    if isinstance(origins, BaseGeometry):
        origins = gpd.GeoSeries([origins], crs=nodes_gdf.crs)
    if isinstance(origins, gpd.GeoSeries):
        origins = gpd.GeoDataFrame(geometry=origins)
    if isinstance(origins, gpd.GeoDataFrame):
        if origins.crs is None:
            origins = origins.set_crs(nodes_gdf.crs)
        edges, streets, cost = _walkable(
            nodes_gdf, edges_gdf, layer=layer, node_id=node_id, weight=weight, to_minutes=to_minutes
        )
        ends = _street_ends(_snap(origins, nodes_gdf, streets, node_id), cost, to_minutes)
        return edges, ends[["node", "snap"]]
    ids = pd.unique(np.asarray(origins))
    missing = set(ids) - set(nodes_gdf[node_id])
    if missing:
        raise KeyError(f"origins not in nodes_gdf: {sorted(missing)[:5]}")
    return _two_way_on_foot(edges_gdf, layer), pd.DataFrame({"node": ids, "snap": 0.0})


def travel_times(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    origins: Sequence | BaseGeometry | gpd.GeoSeries | gpd.GeoDataFrame,
    *,
    weight: str = "time_wt",
    cutoff: float | None = None,
    layer: str | None = "ped",
    node_id: str = "m_nodeID",
    to_origins: bool = False,
    walking_speed: float = 4800.0,
) -> gpd.GeoDataFrame:
    """Shortest travel time from the nearest origin to every node of a network.

    Parameters
    ----------
    nodes_gdf, edges_gdf:
        A multiplex network from :func:`build_multiplex` (or any network with ``u``/``v``
        edges and ``weight`` in minutes).
    origins:
        Node IDs, or points (geometries, a GeoSeries or a GeoDataFrame, polygons at their
        centroid) put on their nearest street of ``layer`` (all two-way edges if ``None``):
        the way to the street is walked at ``walking_speed`` (metres per hour), and the
        way along it to either end costs its share of the street's ``weight``, as in
        :func:`travel_time_matrix`.
    weight:
        Edge cost in minutes: ``time_wt`` includes the expected waits of
        :func:`build_multiplex`; ``time`` leaves them out.
    cutoff:
        Longest time computed (minutes); nodes farther away get NaN.
    to_origins:
        Times from every node *to* the nearest origin instead. Rides run one way, so the
        two differ where routes take different streets in each direction.
    walking_speed:
        Metres per hour, to the street from origins given as geometries.

    Returns
    -------
    geopandas.GeoDataFrame
        A copy of ``nodes_gdf`` with ``time``: minutes from the nearest origin (or to it),
        NaN if not reached.
    """
    edges, sources = _sources(
        nodes_gdf,
        edges_gdf,
        origins,
        node_id=node_id,
        layer=layer,
        weight=weight,
        to_minutes=60.0 / walking_speed,
    )
    limit = np.inf if cutoff is None else cutoff
    reach = network_distances(
        nodes_gdf,
        edges,
        sources["node"].unique(),
        cutoff=limit,
        node_id=node_id,
        weight=weight,
        reverse=to_origins,
    )
    reach = reach.merge(
        sources.groupby("node", as_index=False)["snap"].min(), left_on="source", right_on="node"
    )
    reach["time"] = reach["distance"] + reach["snap"]
    times = reach.loc[reach["time"].le(limit)].groupby("target")["time"].min()
    out = nodes_gdf.copy()
    out["time"] = out[node_id].map(times).astype(float).to_numpy()
    return out


def isochrone_grid(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    origins,
    *,
    side_length: float = 100.0,
    study_area=None,
    shape: str = "hex",
    weight: str = "time_wt",
    cutoff: float | None = None,
    layer: str | None = "ped",
    node_id: str = "m_nodeID",
    to_origins: bool = False,
    walking_speed: float = 4800.0,
) -> gpd.GeoDataFrame:
    """Travel time from the nearest origin, averaged over the ``layer`` nodes of each grid cell.

    The grid (hexagons or squares of ``side_length``) covers the ``layer`` nodes, within
    ``study_area`` if given; cells without nodes take the time of the nearest cell that has
    one. See :func:`travel_times` for the other parameters.
    """
    if shape not in {"hex", "square"}:
        raise ValueError("shape must be 'hex' or 'square'")
    times = travel_times(
        nodes_gdf,
        edges_gdf,
        origins,
        weight=weight,
        cutoff=cutoff,
        layer=layer,
        node_id=node_id,
        to_origins=to_origins,
        walking_speed=walking_speed,
    )
    if layer is not None and "layer" in times.columns:
        times = times.loc[times["layer"].eq(layer)]
    times = times.dropna(subset=["time"])
    flat = gpd.GeoDataFrame(
        {"time": times["time"].to_numpy()},
        geometry=gpd.points_from_xy(times.geometry.x, times.geometry.y),
        crs=times.crs,
    )
    make_grid = create_hex_grid if shape == "hex" else create_square_grid
    grid = make_grid(flat, side_length=side_length, study_area=study_area)
    return assign_values_to_grid_cells(grid, flat, "time")


__all__ = ["isochrone_grid", "travel_times"]
