"""Accessibility to opportunities: travel time matrices, cumulative and gravity measures.

PTAL measures the service near a place, not where it leads. These measures count the
opportunities (jobs, schools, hospitals, shops) a place reaches in a given time, on a
multiplex network (:func:`build_multiplex`) or on the walking network alone:

- :func:`travel_time_matrix`: minutes from each origin to each destination;
- :func:`cumulative_opportunities`: the opportunities within each time threshold;
- :func:`gravity_accessibility`: all opportunities, each weighted by a decay of the time;
- :func:`nearest_opportunity`: the time to the nearest one.
"""

from __future__ import annotations

from collections.abc import Sequence

import geopandas as gpd
import numpy as np
import pandas as pd

from .network import assign_nearest_node, network_distances


def _snapped(points: gpd.GeoDataFrame, nodes: gpd.GeoDataFrame, node_id: str) -> pd.DataFrame:
    located = gpd.GeoDataFrame(
        {"label": points.index.to_numpy()},
        geometry=points.to_crs(nodes.crs).geometry.centroid.to_numpy(),
        crs=nodes.crs,
    )
    located = assign_nearest_node(located, nodes, node_id=node_id, distance_column="snap")
    return pd.DataFrame(located[["label", "node", "snap"]])


def travel_time_matrix(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    origins: gpd.GeoDataFrame,
    destinations: gpd.GeoDataFrame,
    *,
    cutoff: float = 60.0,
    weight: str = "time_wt",
    layer: str | None = "ped",
    node_id: str = "m_nodeID",
    walking_speed: float = 4800.0,
) -> pd.DataFrame:
    """Travel times, in minutes, from each origin to each destination within ``cutoff``.

    Origins and destinations (points, or polygons at their centroid, such as grid cells)
    are snapped to the nearest node of ``layer`` (the walking network of a multiplex; all
    nodes if ``None``), and the straight-line distance to it is walked at
    ``walking_speed`` (metres per hour) at both ends. On a multiplex the times include the
    expected waits (``weight="time_wt"``), and rides run in their own direction.

    Returns
    -------
    pandas.DataFrame
        ``origin`` and ``destination`` (the index labels of ``origins`` and
        ``destinations``) and ``time``, for the pairs within ``cutoff``.
    """
    candidates = nodes_gdf
    if layer is not None and "layer" in nodes_gdf.columns:
        candidates = nodes_gdf.loc[nodes_gdf["layer"].eq(layer)]
    if candidates.empty:
        raise ValueError(f"no nodes in layer {layer!r}")
    start = _snapped(origins, candidates, node_id).rename(
        columns={"label": "origin", "node": "source", "snap": "snap_origin"}
    )
    end = _snapped(destinations, candidates, node_id).rename(
        columns={"label": "destination", "node": "target", "snap": "snap_destination"}
    )
    reach = network_distances(
        nodes_gdf,
        edges_gdf,
        start["source"].unique(),
        cutoff=cutoff,
        targets=end["target"].unique(),
        node_id=node_id,
        weight=weight,
    )
    pairs = start.merge(reach, on="source").merge(end, on="target")
    walk = (pairs["snap_origin"] + pairs["snap_destination"]) * 60.0 / walking_speed
    pairs["time"] = pairs["distance"] + walk
    pairs = pairs.loc[pairs["time"].le(cutoff), ["origin", "destination", "time"]]
    return pairs.reset_index(drop=True)


def _weights(
    matrix: pd.DataFrame, destinations: gpd.GeoDataFrame | None, opportunities: str | None
) -> pd.Series:
    if opportunities is None:
        return pd.Series(1.0, index=matrix.index)
    if destinations is None or opportunities not in destinations:
        raise KeyError(f"{opportunities!r} not found in destinations")
    values = pd.to_numeric(destinations[opportunities], errors="coerce").fillna(0.0)
    return matrix["destination"].map(values).fillna(0.0)


def cumulative_opportunities(
    matrix: pd.DataFrame,
    destinations: gpd.GeoDataFrame | None = None,
    *,
    opportunities: str | None = None,
    thresholds: Sequence[float] = (15, 30, 45),
    origins: pd.Index | gpd.GeoDataFrame | None = None,
) -> pd.DataFrame:
    """Opportunities reachable within each time threshold, from each origin.

    Parameters
    ----------
    matrix
        Output of :func:`travel_time_matrix`.
    destinations, opportunities
        The column of ``destinations`` with the opportunities at each (jobs, pupils, beds);
        without it each destination counts as one.
    thresholds
        Minutes; one column ``within_<threshold>`` each.
    origins
        The origins (or their index), so that those reaching nothing get 0.

    Returns
    -------
    pandas.DataFrame
        Indexed by origin.
    """
    weights = _weights(matrix, destinations, opportunities)
    out = pd.DataFrame(
        {
            f"within_{threshold:g}": weights.where(matrix["time"].le(threshold), 0.0)
            .groupby(matrix["origin"])
            .sum()
            for threshold in thresholds
        }
    )
    return _reindexed(out, origins, fill=0.0)


def gravity_accessibility(
    matrix: pd.DataFrame,
    destinations: gpd.GeoDataFrame | None = None,
    *,
    opportunities: str | None = None,
    half_life: float = 15.0,
    origins: pd.Index | gpd.GeoDataFrame | None = None,
) -> pd.Series:
    """Opportunities weighted by a negative exponential of the travel time, from each origin.

    An opportunity ``t`` minutes away counts ``0.5 ** (t / half_life)``: one at
    ``half_life`` minutes counts half, one at twice that a quarter. The decay rate is
    ``ln(2) / half_life`` per minute (0.046 for 15 minutes). Destinations beyond the
    matrix's ``cutoff`` count nothing.
    """
    if not half_life > 0:
        raise ValueError("half_life must be positive")
    weights = _weights(matrix, destinations, opportunities)
    decayed = weights * np.power(0.5, matrix["time"] / half_life)
    out = decayed.groupby(matrix["origin"]).sum().rename("gravity")
    return _reindexed(out, origins, fill=0.0)


def nearest_opportunity(
    matrix: pd.DataFrame,
    *,
    origins: pd.Index | gpd.GeoDataFrame | None = None,
) -> pd.Series:
    """Minutes from each origin to its nearest destination (NaN beyond the cutoff)."""
    out = matrix.groupby("origin")["time"].min().rename("nearest")
    return _reindexed(out, origins, fill=np.nan)


def _reindexed(values, origins, *, fill: float):
    if origins is None:
        return values
    index = origins if isinstance(origins, pd.Index) else origins.index
    return values.reindex(index, fill_value=fill)


__all__ = [
    "cumulative_opportunities",
    "gravity_accessibility",
    "nearest_opportunity",
    "travel_time_matrix",
]
