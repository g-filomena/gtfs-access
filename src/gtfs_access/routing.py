"""Routing helpers and compatibility wrappers."""

from __future__ import annotations

from collections.abc import Sequence

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd

from .network import (
    from_nx_to_igraph,
    gdfs_to_multigraph,
    shortest_path_costs,
    walking_time_to_stops,
)


def paths_sources_target(
    graph: nx.Graph,
    crs=None,
    sources: Sequence | None = None,
    targets: Sequence | None = None,
    weight: str = "length",
    mode: str = "all",
) -> pd.DataFrame | gpd.GeoDataFrame:
    """Compute shortest-path costs from sources to targets.

    This replaces the previous igraph-only implementation with a NetworkX implementation.
    The ``mode`` argument is accepted for backward compatibility and is ignored for undirected
    graphs.
    """
    if sources is None or len(sources) == 0:
        sources = list(graph.nodes)
    if targets is None:
        targets = list(graph.nodes)
    paths = shortest_path_costs(graph, sources, targets, weight=weight)
    paths["cost"] = paths["cost"].replace(np.inf, np.nan)
    return paths.rename(columns={"cost": "time"})


__all__ = [
    "from_nx_to_igraph",
    "gdfs_to_multigraph",
    "paths_sources_target",
    "shortest_path_costs",
    "walking_time_to_stops",
]
