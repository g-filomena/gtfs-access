"""Multiplex network centrality and resilience metrics."""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd


def _safe_float(value, default: float = 1.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(value) or np.isinf(value):
        return default
    return value


def multiplex_to_graph(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    *,
    node_id: str = "m_nodeID",
    weight: str = "time_wt",
    directed: bool = False,
) -> nx.Graph:
    """Build a simple NetworkX graph from multiplex node/edge GeoDataFrames.

    Parallel edges are collapsed by retaining the edge with the lowest ``weight``. This keeps
    centrality and resilience metrics interpretable and compatible with NetworkX shortest-path
    algorithms while preserving the key layer/route attributes of the best edge.
    """
    if node_id not in nodes_gdf.columns:
        raise KeyError(f"{node_id!r} not found in nodes_gdf")
    if not {"u", "v"}.issubset(edges_gdf.columns):
        raise KeyError("edges_gdf must contain 'u' and 'v' endpoint columns")

    graph: nx.Graph = nx.DiGraph() if directed else nx.Graph()

    for _, row in nodes_gdf.iterrows():
        attrs = {
            col: row[col]
            for col in nodes_gdf.columns
            if col != node_id
            and col != "geometry"
            and not isinstance(row[col], list)
            and pd.notna(row[col])
        }
        if "geometry" in nodes_gdf.columns:
            geom = row.geometry
            attrs["x"] = getattr(geom, "x", np.nan)
            attrs["y"] = getattr(geom, "y", np.nan)
        graph.add_node(row[node_id], **attrs)

    for _, row in edges_gdf.iterrows():
        u = row["u"]
        v = row["v"]
        edge_weight = _safe_float(
            row.get(weight, row.geometry.length if "geometry" in edges_gdf.columns else 1.0)
        )
        attrs = {
            col: row[col]
            for col in edges_gdf.columns
            if col not in {"u", "v", "geometry"}
            and (isinstance(row[col], list) or pd.notna(row[col]))
        }
        attrs[weight] = edge_weight
        if graph.has_edge(u, v):
            existing_weight = _safe_float(graph[u][v].get(weight, np.inf), default=np.inf)
            if edge_weight < existing_weight:
                graph[u][v].update(attrs)
        else:
            graph.add_edge(u, v, **attrs)
    return graph


def _resolve_backend(backend: str) -> str:
    if backend not in {"auto", "igraph", "networkx"}:
        raise ValueError("backend must be 'auto', 'igraph' or 'networkx'")
    if backend == "networkx":
        return backend
    try:
        import igraph  # noqa: F401
    except ImportError as exc:
        if backend == "igraph":
            raise ImportError(
                "backend='igraph' needs igraph: pip install gtfs-access[igraph]"
            ) from exc
        return "networkx"
    return "igraph"


def _igraph_centrality(
    graph: nx.Graph,
    *,
    weight: str,
    betweenness: bool,
    closeness: bool,
    sampled: list | None,
) -> dict[str, dict]:
    """Betweenness and closeness with igraph, scaled as NetworkX scales them."""
    import igraph as ig

    nodes = list(graph.nodes)
    index = {node: i for i, node in enumerate(nodes)}
    edges = list(graph.edges(data=weight))
    ig_graph = ig.Graph(
        n=len(nodes), edges=[(index[u], index[v]) for u, v, _ in edges], directed=False
    )
    weights = np.array([float(w) for _, _, w in edges])
    # igraph's betweenness refuses zero weights, and counts paths with a tolerance of 1e-10 of
    # their length: a billionth of the longest edge stands for zero.
    floor = 1e-9 * (weights.max() if len(weights) and weights.max() > 0 else 1.0)
    weights = np.maximum(weights, floor).tolist()
    n = len(nodes)
    out: dict[str, dict] = {}

    if betweenness:
        sources = None if sampled is None else [index[node] for node in sampled]
        # Undirected igraph counts each pair once; NetworkX counts (s, t) and (t, s).
        counts = 2 * np.asarray(
            ig_graph.betweenness(directed=False, weights=weights, sources=sources), dtype=float
        )
        if n <= 2:
            values = np.zeros(n)
        elif sampled is None:
            values = counts / ((n - 1) * (n - 2))
        else:
            # A sampled source cannot lie on its own paths: NetworkX rescales it on k - 1 sources.
            k = len(sampled)
            scale = np.full(n, 1 / (k * (n - 2)))
            scale[sources] = 1 / ((k - 1) * (n - 2)) if k > 1 else np.nan
            values = counts * scale
        out["betweenness"] = dict(zip(nodes, values, strict=True))

    if closeness:
        values = np.nan_to_num(
            np.asarray(ig_graph.closeness(weights=weights, normalized=True), dtype=float)
        )
        # Wasserman and Faust's correction for disconnected graphs, as in NetworkX.
        membership = ig_graph.connected_components().membership
        reachable = np.bincount(membership)[membership]
        if n > 1:
            values = values * (reachable - 1) / (n - 1)
        out["closeness"] = dict(zip(nodes, values, strict=True))
    return out


def multiplex_centrality(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    *,
    node_id: str = "m_nodeID",
    weight: str = "time_wt",
    betweenness: bool = True,
    closeness: bool = True,
    approximate_k: int | None = None,
    random_state: int = 42,
    backend: str = "auto",
) -> gpd.GeoDataFrame:
    """Attach multiplex centrality metrics to nodes.

    The returned GeoDataFrame includes degree, degree centrality and, by default, weighted
    betweenness and closeness. For large networks, set ``approximate_k`` to approximate
    betweenness on a sample of nodes.

    ``backend`` computes betweenness and closeness with ``"igraph"`` (``pip install
    gtfs-access[igraph]``), much faster on large networks, or ``"networkx"``; ``"auto"`` uses
    igraph when it is installed. Both give the same values, the same sample included, as
    long as every edge costs more than zero: with zero-cost edges, neither counts the
    shortest paths exactly.
    """
    backend = _resolve_backend(backend)
    graph = multiplex_to_graph(nodes_gdf, edges_gdf, node_id=node_id, weight=weight)
    out = nodes_gdf.copy()

    out["degree"] = out[node_id].map(dict(graph.degree())).fillna(0).astype(float)
    out["degree_centrality"] = out[node_id].map(nx.degree_centrality(graph)).fillna(0.0)

    sampled = None
    if betweenness and approximate_k is not None and int(approximate_k) < graph.number_of_nodes():
        # The sample NetworkX draws for this seed, so the backends agree.
        sampled = random.Random(random_state).sample(list(graph.nodes), int(approximate_k))

    if backend == "igraph":
        values = _igraph_centrality(
            graph, weight=weight, betweenness=betweenness, closeness=closeness, sampled=sampled
        )
    else:
        values = {}
        if betweenness:
            kwargs = {"weight": weight, "normalized": True}
            if sampled is not None:
                kwargs["k"] = len(sampled)
                kwargs["seed"] = random_state
            values["betweenness"] = nx.betweenness_centrality(graph, **kwargs)
        if closeness:
            values["closeness"] = nx.closeness_centrality(graph, distance=weight)

    for metric, by_node in values.items():
        out[f"{metric}_{weight}"] = out[node_id].map(by_node).fillna(0.0)
    return out


def centrality_summary_by_layer(
    centrality_nodes_gdf: gpd.GeoDataFrame,
    *,
    layer_column: str = "layer",
    metric_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Summarise node centrality metrics by multiplex layer."""
    if layer_column not in centrality_nodes_gdf.columns:
        raise KeyError(f"{layer_column!r} not found in centrality_nodes_gdf")
    if metric_columns is None:
        metric_columns = [
            column
            for column in centrality_nodes_gdf.columns
            if column == "degree"
            or column.endswith("_centrality")
            or column.startswith(("betweenness_", "closeness_"))
        ]
    if not metric_columns:
        return pd.DataFrame(columns=[layer_column, "n_nodes"])

    summary = centrality_nodes_gdf.groupby(layer_column)[list(metric_columns)].agg(
        ["mean", "median", "max"]
    )
    summary.columns = ["_".join(col).strip("_") for col in summary.columns.to_flat_index()]
    summary.insert(0, "n_nodes", centrality_nodes_gdf.groupby(layer_column).size())
    return summary.reset_index()


def _sample_node_ids(nodes: Sequence, sample_size: int | None, random_state: int) -> list:
    nodes = list(nodes)
    if sample_size is None or sample_size >= len(nodes):
        return nodes
    rng = np.random.default_rng(random_state)
    positions = rng.choice(len(nodes), size=max(1, int(sample_size)), replace=False)
    return [nodes[int(pos)] for pos in positions]


def _sampled_path_costs(graph: nx.Graph, sampled: list, *, weight: str) -> np.ndarray:
    """Shortest-path costs between the sampled nodes (each ordered pair once), with SciPy."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    index = {node: i for i, node in enumerate(graph.nodes)}
    edges = list(graph.edges(data=weight, default=1.0))
    rows = np.array([index[u] for u, _, _ in edges], dtype=np.int64)
    cols = np.array([index[v] for _, v, _ in edges], dtype=np.int64)
    # Zero-cost edges would vanish from the sparse matrix.
    weights = np.clip(np.array([float(w) for _, _, w in edges]), 1e-9, None)
    n = len(index)
    matrix = coo_matrix((weights, (rows, cols)), shape=(n, n)).tocsr()

    positions = np.array([index[node] for node in sampled], dtype=np.int64)
    costs = dijkstra(matrix, directed=graph.is_directed(), indices=positions)[:, positions]
    return costs[~np.eye(len(positions), dtype=bool)]


def connectivity_summary(
    graph: nx.Graph,
    *,
    weight: str = "time_wt",
    sample_size: int | None = 200,
    random_state: int = 42,
) -> dict[str, float]:
    """Return compact connectivity and weighted reachability diagnostics."""
    n_nodes = graph.number_of_nodes()
    n_edges = graph.number_of_edges()
    if n_nodes == 0:
        return {
            "n_nodes": 0,
            "n_edges": 0,
            "n_components": 0,
            "largest_component_size": 0,
            "largest_component_ratio": np.nan,
            "reachable_pairs_fraction": np.nan,
            "mean_shortest_path_cost": np.nan,
        }

    undirected = graph.to_undirected()
    components = list(nx.connected_components(undirected))
    largest = max((len(component) for component in components), default=0)

    sampled = _sample_node_ids(list(graph.nodes), sample_size, random_state)
    costs = _sampled_path_costs(graph, sampled, weight=weight)
    total_pairs = costs.size
    costs = costs[np.isfinite(costs)]
    reachable_pairs = costs.size

    return {
        "n_nodes": int(n_nodes),
        "n_edges": int(n_edges),
        "n_components": int(len(components)),
        "largest_component_size": int(largest),
        "largest_component_ratio": float(largest / n_nodes),
        "reachable_pairs_fraction": float(reachable_pairs / total_pairs) if total_pairs else np.nan,
        "mean_shortest_path_cost": float(np.mean(costs)) if costs.size else np.nan,
    }


def resilience_by_edge_group(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    *,
    group_column: str = "layer",
    node_id: str = "m_nodeID",
    weight: str = "time_wt",
    sample_size: int | None = 200,
    random_state: int = 42,
    ignore_groups: Iterable | None = None,
) -> pd.DataFrame:
    """Measure network sensitivity to removing each edge group.

    Typical groupings are ``layer`` for mode/layer resilience or ``route_id`` for route-level
    vulnerability. The output compares each removal scenario with the full-network baseline.
    """
    if group_column not in edges_gdf.columns:
        raise KeyError(f"{group_column!r} not found in edges_gdf")

    ignore = set(ignore_groups or [])
    baseline_graph = multiplex_to_graph(nodes_gdf, edges_gdf, node_id=node_id, weight=weight)
    baseline = connectivity_summary(
        baseline_graph,
        weight=weight,
        sample_size=sample_size,
        random_state=random_state,
    )

    rows = []
    groups = [value for value in edges_gdf[group_column].dropna().unique() if value not in ignore]
    for value in sorted(groups, key=lambda item: str(item)):
        mask = edges_gdf[group_column].eq(value)
        reduced_edges = edges_gdf.loc[~mask].copy()
        graph = multiplex_to_graph(nodes_gdf, reduced_edges, node_id=node_id, weight=weight)
        summary = connectivity_summary(
            graph,
            weight=weight,
            sample_size=sample_size,
            random_state=random_state,
        )
        row = {
            "removed_group": value,
            "group_column": group_column,
            "n_edges_removed": int(mask.sum()),
            **{f"baseline_{key}": val for key, val in baseline.items()},
            **summary,
        }
        row["delta_largest_component_ratio"] = (
            summary["largest_component_ratio"] - baseline["largest_component_ratio"]
        )
        base_cost = baseline["mean_shortest_path_cost"]
        current_cost = summary["mean_shortest_path_cost"]
        row["delta_mean_shortest_path_cost"] = (
            current_cost - base_cost if pd.notna(base_cost) and pd.notna(current_cost) else np.nan
        )
        row["pct_change_mean_shortest_path_cost"] = (
            row["delta_mean_shortest_path_cost"] / base_cost
            if pd.notna(base_cost) and base_cost != 0
            else np.nan
        )
        row["delta_reachable_pairs_fraction"] = (
            summary["reachable_pairs_fraction"] - baseline["reachable_pairs_fraction"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def mode_resilience(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    *,
    layer_column: str = "layer",
    node_id: str = "m_nodeID",
    weight: str = "time_wt",
    sample_size: int | None = 200,
    random_state: int = 42,
    ignore_layers: Iterable | None = ("ped", "inter_layer"),
) -> pd.DataFrame:
    """Convenience wrapper for layer/mode removal resilience."""
    return resilience_by_edge_group(
        nodes_gdf,
        edges_gdf,
        group_column=layer_column,
        node_id=node_id,
        weight=weight,
        sample_size=sample_size,
        random_state=random_state,
        ignore_groups=ignore_layers,
    )


__all__ = [
    "multiplex_to_graph",
    "centrality_summary_by_layer",
    "connectivity_summary",
    "mode_resilience",
    "multiplex_centrality",
    "resilience_by_edge_group",
]
