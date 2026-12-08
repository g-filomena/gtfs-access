"""Travel times and isochrones on a multiplex network (walking plus public transport)."""

from __future__ import annotations

from collections.abc import Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry.base import BaseGeometry

from .grid import assign_values_to_grid_cells, create_hex_grid, create_square_grid
from .network import assign_nearest_node, network_distances


def _origin_nodes(
    nodes_gdf: gpd.GeoDataFrame, origins, *, node_id: str, layer: str | None
) -> np.ndarray:
    """Node IDs of the origins: given as IDs, or as geometries snapped to ``layer``'s nodes."""
    if isinstance(origins, BaseGeometry):
        origins = gpd.GeoSeries([origins], crs=nodes_gdf.crs)
    if isinstance(origins, gpd.GeoSeries):
        origins = gpd.GeoDataFrame(geometry=origins)
    if isinstance(origins, gpd.GeoDataFrame):
        candidates = nodes_gdf
        if layer is not None and "layer" in nodes_gdf.columns:
            candidates = nodes_gdf.loc[nodes_gdf["layer"].eq(layer)]
        points = origins.to_crs(nodes_gdf.crs) if origins.crs is not None else origins
        points = gpd.GeoDataFrame(geometry=points.geometry.centroid.values, crs=nodes_gdf.crs)
        return assign_nearest_node(points, candidates, node_id=node_id)["node"].unique()
    ids = pd.unique(np.asarray(origins))
    missing = set(ids) - set(nodes_gdf[node_id])
    if missing:
        raise KeyError(f"origins not in nodes_gdf: {sorted(missing)[:5]}")
    return ids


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
) -> gpd.GeoDataFrame:
    """Shortest travel time from the nearest origin to every node of a network.

    Parameters
    ----------
    nodes_gdf, edges_gdf:
        A multiplex network from :func:`build_multiplex` (or any network with ``u``/``v``
        edges and ``weight`` in minutes).
    origins:
        Node IDs, or points (geometries, a GeoSeries or a GeoDataFrame) snapped to the nearest
        node of ``layer`` (all nodes if ``None``).
    weight:
        Edge cost in minutes: ``time_wt`` includes the expected waits of
        :func:`build_multiplex`; ``time`` leaves them out.
    cutoff:
        Longest time computed (minutes); nodes farther away get NaN.
    to_origins:
        Times from every node *to* the nearest origin instead. Rides run one way, so the
        two differ where routes take different streets in each direction.

    Returns
    -------
    geopandas.GeoDataFrame
        A copy of ``nodes_gdf`` with ``time``: minutes from the nearest origin (or to it),
        NaN if not reached.
    """
    sources = _origin_nodes(nodes_gdf, origins, node_id=node_id, layer=layer)
    reach = network_distances(
        nodes_gdf,
        edges_gdf,
        sources,
        cutoff=np.inf if cutoff is None else cutoff,
        node_id=node_id,
        weight=weight,
        reverse=to_origins,
    )
    times = reach.groupby("target")["distance"].min()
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
