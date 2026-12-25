"""Accessibility to opportunities: travel time matrices and accessibility measures.

PTAL describes the service available near a place, but it does not consider the destinations
that people can reach. The functions in this module compute the number of opportunities (e.g.
jobs, schools, hospitals, shops) that can be reached from each place in a given time, on a
multiplex network (:func:`build_multiplex`) or on the walking network only:

- :func:`travel_time_matrix` computes the travel times from each origin to each destination;
- :func:`cumulative_opportunities` counts the opportunities within one or more time thresholds;
- :func:`gravity_accessibility` counts all the opportunities, weighted by travel time;
- :func:`nearest_opportunity` returns the travel time to the nearest opportunity (or the n-th);
- :func:`floating_catchment` computes the opportunities per person, considering all the people
  who can reach each of them.
"""

from __future__ import annotations

from collections.abc import Sequence

import geopandas as gpd
import numpy as np
import pandas as pd

from .network import _point_keys, _snap, _street_ends, _walkable, network_distances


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
    """Compute the travel times, in minutes, from each origin to each destination.

    Origins and destinations can be points or polygons (e.g. grid cells); in the latter case,
    their centroids are used. The function places them on their nearest street of ``layer``, that
    is, the walking network of a multiplex (when ``None``, all the two-way edges are considered).
    The same approach is used in :func:`timetable_travel_time_matrix`. The travel time includes:

    - the walk to the street, in a straight line, at ``walking_speed`` (metres per hour);
    - the walk along the street to one of its ends, as a share of the ``weight`` of the street;
    - the shortest path on the network.

    When two places are located on the same street, they are connected along it. The travel time
    between two places that coincide is 0. The streets that belong to small disconnected parts of
    the network (less than 1% of the nodes, or 40 nodes) are not considered, since no destination
    can be reached from them.

    On a multiplex network, the travel times include the expected waiting times
    (``weight="time_wt"``) and each ride is only possible in its own direction. On a walking
    network without ``weight``, the travel times are computed from the length and
    ``walking_speed``.

    Returns
    -------
    pandas.DataFrame
        The pairs within ``cutoff``, with the columns ``origin`` and ``destination`` (the index
        labels of ``origins`` and ``destinations``) and ``time``.
    """
    to_minutes = 60.0 / walking_speed
    edges_gdf, streets, minutes = _walkable(
        nodes_gdf, edges_gdf, layer=layer, node_id=node_id, weight=weight, to_minutes=to_minutes
    )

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


def _one_departure(matrix: pd.DataFrame) -> None:
    """Check that the matrix refers to one departure only.

    With several departures, each pair would be counted once per departure.
    """
    if "departure" in matrix and matrix["departure"].nunique() > 1:
        raise ValueError(
            "the matrix has several departures: measure each one apart, as in "
            "matrix.groupby('departure').apply(...) or for each group of "
            "matrix.groupby('departure')"
        )


def _weights(
    matrix: pd.DataFrame, destinations: gpd.GeoDataFrame | None, opportunities: str | None
) -> pd.Series:
    _one_departure(matrix)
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
    """Count the opportunities that can be reached from each origin within each time threshold.

    Parameters
    ----------
    matrix
        The output of :func:`travel_time_matrix`.
    destinations, opportunities
        The destinations, and the name of the column with the number of opportunities at each of
        them (e.g. jobs, pupils, beds). When it is not provided, each destination counts as one.
    thresholds
        The time thresholds, in minutes. A column ``within_<threshold>`` is returned for each.
    origins
        The origins (or their index). When they are provided, the origins that do not reach any
        destination are also included, with 0.

    Returns
    -------
    pandas.DataFrame
        The number of opportunities, indexed by origin.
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
    """Count the opportunities that can be reached from each origin, weighted by travel time.

    The weight is a negative exponential function of the travel time. An opportunity at ``t``
    minutes counts as ``0.5 ** (t / half_life)``. For example, an opportunity at ``half_life``
    minutes counts as a half, and one at twice that time as a quarter. The corresponding decay
    rate is ``ln(2) / half_life`` per minute (0.046 for 15 minutes). The destinations beyond the
    ``cutoff`` of the matrix are not counted.
    """
    if not half_life > 0:
        raise ValueError("half_life must be positive")
    weights = _weights(matrix, destinations, opportunities)
    decayed = weights * np.power(0.5, matrix["time"] / half_life)
    out = decayed.groupby(matrix["origin"]).sum().rename("gravity")
    return _reindexed(out, origins, fill=0.0)


def nearest_opportunity(
    matrix: pd.DataFrame,
    destinations: gpd.GeoDataFrame | None = None,
    *,
    opportunities: str | None = None,
    n: float = 1,
    origins: pd.Index | gpd.GeoDataFrame | None = None,
) -> pd.Series:
    """Return the travel time from each origin to its ``n``-th nearest destination.

    The value is NaN when the destination is beyond the cutoff of the matrix. When
    ``opportunities`` is provided (a column of ``destinations``), the function returns the time
    needed to reach ``n`` opportunities, for example the nearest 30 school places rather than the
    nearest 3 schools. This is useful when having a choice (e.g. of schools or doctors) matters
    as much as the distance to the nearest one.
    """
    if not n > 0:
        raise ValueError("n must be positive")
    weights = _weights(matrix, destinations, opportunities)
    ordered = pd.DataFrame(
        {"origin": matrix["origin"], "time": matrix["time"], "weight": weights}
    ).sort_values(["origin", "time"])
    ordered["reached"] = ordered.groupby("origin")["weight"].cumsum()
    enough = ordered.loc[ordered["reached"].ge(n - 1e-9)]
    name = "nearest" if n == 1 and opportunities is None else f"nearest_{n:g}"
    out = enough.groupby("origin")["time"].first().rename(name)
    return _reindexed(out, origins, fill=np.nan)


def floating_catchment(
    matrix: pd.DataFrame,
    destinations: gpd.GeoDataFrame | pd.DataFrame,
    origins: gpd.GeoDataFrame | pd.DataFrame,
    *,
    supply: str,
    demand: str,
    threshold: float | None = None,
    half_life: float | None = None,
    balanced: bool = True,
) -> pd.Series:
    """Compute the opportunities per person, considering all the people who can reach them.

    When many people share a few opportunities, the number of opportunities within reach
    overestimates accessibility. For example, a school in a dense neighbourhood can be reached by
    more pupils than its places. The function implements the two-step floating catchment area
    (2SFCA; Luo and Wang, 2003):

    1. The ``supply`` of each destination (e.g. places, beds, doctors) is divided by the
       ``demand`` (people) of the origins that can reach it.
    2. For each origin, these ratios are summed over the destinations that it can reach.

    A destination can be reached when it is within ``threshold`` minutes. Alternatively, it can
    be weighted by ``0.5 ** (minutes / half_life)`` (enhanced 2SFCA), as in
    :func:`gravity_accessibility`.

    When ``balanced=False``, the people who reach several destinations are counted entirely in
    each of them, i.e. more than once (demand inflation; Paez, Higgins and Vivona, 2019). When
    ``balanced=True``, the demand of each origin is instead divided among the destinations that
    it reaches, in proportion to their weights, and the origin is assigned the average of their
    ratios, with the same weights. In this case, the results weighted by ``demand`` sum to the
    supply that is reached.

    Parameters
    ----------
    matrix
        The output of :func:`travel_time_matrix` or :func:`timetable_travel_time_matrix`.
    destinations, supply
        The destinations, and the name of the column with their opportunities.
    origins, demand
        The origins (as in ``matrix``), and the name of the column with the number of people.

    Returns
    -------
    pandas.Series
        The opportunities per person (``fca``), with the index of ``origins``. The value is 0
        when no destination is reached.
    """
    if (threshold is None) == (half_life is None):
        raise ValueError("give threshold or half_life")
    if half_life is not None and not half_life > 0:
        raise ValueError("half_life must be positive")
    for frame, column in ((destinations, supply), (origins, demand)):
        if column not in frame:
            raise KeyError(f"{column!r} not found")
    _one_departure(matrix)
    time = matrix["time"]
    if threshold is not None:
        weight = time.le(threshold).astype(float)
    else:
        weight = np.power(0.5, time / half_life)
    weight = weight.where(time.notna(), 0.0)
    frame = pd.DataFrame(
        {"origin": matrix["origin"], "destination": matrix["destination"], "w": weight}
    ).loc[lambda f: f["w"].gt(0)]
    if balanced:
        for_demand = for_supply = frame["w"] / frame.groupby("origin")["w"].transform("sum")
    else:
        for_demand = for_supply = frame["w"]
    people = pd.to_numeric(origins[demand], errors="coerce").fillna(0.0)
    places = pd.to_numeric(destinations[supply], errors="coerce").fillna(0.0)
    competing = (
        (for_demand * frame["origin"].map(people).fillna(0.0)).groupby(frame["destination"]).sum()
    )
    ratio = (places.reindex(competing.index) / competing.where(competing > 0)).fillna(0.0)
    share = for_supply * frame["destination"].map(ratio).fillna(0.0)
    out = share.groupby(frame["origin"]).sum().rename("fca")
    return out.reindex(origins.index, fill_value=0.0)


def _reindexed(values, origins, *, fill: float):
    if origins is None:
        return values
    index = origins if isinstance(origins, pd.Index) else origins.index
    return values.reindex(index, fill_value=fill)


__all__ = [
    "cumulative_opportunities",
    "floating_catchment",
    "gravity_accessibility",
    "nearest_opportunity",
    "travel_time_matrix",
]
