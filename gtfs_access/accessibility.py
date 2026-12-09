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

from .network import _mainland, _point_keys, _snap, network_distances


def _street_ends(snapped: pd.DataFrame, minutes: np.ndarray, to_minutes: float) -> pd.DataFrame:
    """The two ends of each point's street, with the minutes to each: on foot to the street,
    then along it at the street's own cost."""
    share = (snapped["along"] / snapped["length"]).clip(0, 1).fillna(0.0).to_numpy()
    cost = minutes[snapped["edge"].to_numpy()]
    off = snapped["off"].to_numpy() * to_minutes
    return pd.concat(
        [
            pd.DataFrame(
                {"label": snapped["label"], "node": snapped["u"], "snap": off + share * cost}
            ),
            pd.DataFrame(
                {"label": snapped["label"], "node": snapped["v"], "snap": off + (1 - share) * cost}
            ),
        ],
        ignore_index=True,
    )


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
    are placed on their nearest street of ``layer`` (the walking network of a multiplex; all
    two-way edges if ``None``), as :func:`timetable_travel_time_matrix` does: the way to
    the street is walked in a straight line at ``walking_speed`` (metres per hour), and the
    way along it, to either end, costs its share of the street's ``weight``. Two places on
    the same street are joined along it, and places that coincide are 0 minutes apart.
    Streets on the network's islands (parts with less than 1% of its nodes, or 40) are left
    out, since nothing is reached from them. On a multiplex the times include the expected
    waits (``weight="time_wt"``), and rides run in their own direction.
    On a walking network without ``weight``, the edges are walked at ``walking_speed``.

    Returns
    -------
    pandas.DataFrame
        ``origin`` and ``destination`` (the index labels of ``origins`` and
        ``destinations``) and ``time``, for the pairs within ``cutoff``.
    """
    streets = np.ones(len(edges_gdf), dtype=bool)
    if layer is not None and "layer" in edges_gdf.columns:
        streets &= edges_gdf["layer"].eq(layer).to_numpy()
    if "oneway" in edges_gdf.columns:
        streets &= ~edges_gdf["oneway"].fillna(False).astype(bool).to_numpy()
    if not streets.any():
        raise ValueError(f"no two-way edges in layer {layer!r}")
    if edges_gdf.index.has_duplicates:
        edges_gdf = edges_gdf.reset_index(drop=True)
    to_minutes = 60.0 / walking_speed
    if weight not in edges_gdf.columns:  # a plain walking network: minutes from the length
        edges_gdf = edges_gdf.assign(**{weight: edges_gdf.geometry.length * to_minutes})
    mainland = edges_gdf.index.isin(_mainland(nodes_gdf, edges_gdf, node_id).index)
    streets = edges_gdf.loc[streets & mainland]
    minutes = streets[weight].astype(float).to_numpy()
    fallback = streets.geometry.length.to_numpy() * to_minutes
    minutes = np.where(np.isnan(minutes), fallback, minutes)

    start = _snap(origins, nodes_gdf, streets, node_id)
    end = _snap(destinations, nodes_gdf, streets, node_id)
    start = start.loc[start["off"].mul(to_minutes).le(cutoff)]
    end = end.loc[end["off"].mul(to_minutes).le(cutoff)]
    start_ends = _street_ends(start, minutes, to_minutes)
    end_ends = _street_ends(end, minutes, to_minutes)
    reach = network_distances(
        nodes_gdf,
        edges_gdf,
        start_ends["node"].unique(),
        cutoff=cutoff,
        targets=end_ends["node"].unique(),
        node_id=node_id,
        weight=weight,
    )
    # to each node reached, the best of the two ends of the origin's street
    first = start_ends.merge(reach, left_on="node", right_on="source")
    first["time"] = first["snap"] + first["distance"]
    first = first.groupby(["label", "target"], as_index=False)["time"].min()
    pairs = first.merge(end_ends, left_on="target", right_on="node", suffixes=("_a", "_b"))
    pairs["time"] = pairs["time"] + pairs["snap"]
    same = start.merge(end, on="edge", suffixes=("_a", "_b"))
    share = (same["along_a"] - same["along_b"]).abs() / same["length_a"]
    same["time"] = (same["off_a"] + same["off_b"]) * to_minutes + share.fillna(0.0) * minutes[
        same["edge"].to_numpy()
    ]
    here = pd.DataFrame(
        {"label_a": np.arange(len(origins)), "key": _point_keys(origins, nodes_gdf.crs)}
    ).merge(
        pd.DataFrame(
            {
                "label_b": np.arange(len(destinations)),
                "key": _point_keys(destinations, nodes_gdf.crs),
            }
        ),
        on="key",
    )
    pairs = pd.concat(
        [
            pairs[["label_a", "label_b", "time"]],
            same[["label_a", "label_b", "time"]],
            here[["label_a", "label_b"]].assign(time=0.0),
        ],
        ignore_index=True,
    )
    pairs = pairs.loc[pairs["time"].le(cutoff)]
    pairs = pairs.groupby(["label_a", "label_b"], as_index=False)["time"].min()
    return pd.DataFrame(
        {
            "origin": origins.index.to_numpy()[pairs["label_a"].to_numpy()],
            "destination": destinations.index.to_numpy()[pairs["label_b"].to_numpy()],
            "time": pairs["time"].to_numpy(),
        }
    )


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
