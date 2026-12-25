"""Centrality and resilience measures for multiplex networks."""

from __future__ import annotations

import random
import re
from collections.abc import Iterable, Sequence

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd

from .network import _present

# the leading numbers of the version: pre-releases and builds such as "3.5rc0" too
_NETWORKX_VERSION = tuple(int(part) for part in re.findall(r"\d+", nx.__version__)[:2])


def multiplex_to_graph(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    *,
    node_id: str = "m_nodeID",
    weight: str = "time_wt",
    directed: bool | None = None,
    oneway: str = "oneway",
) -> nx.Graph:
    """Create a NetworkX graph from the node and edge GeoDataFrames of a multiplex network.

    When ``directed=None``, the graph is directed if some of the edges are one-way, that is, if
    their ``oneway`` value is true (e.g. the rides of :func:`build_multiplex`). In this case,
    these edges only run from ``u`` to ``v``, while the others run in both directions. Among
    parallel edges, only the one with the lowest ``weight`` is kept, with its attributes. The
    edges without a valid ``weight`` are left out.
    """
    if node_id not in nodes_gdf.columns:
        raise KeyError(f"{node_id!r} not found in nodes_gdf")
    if not {"u", "v"}.issubset(edges_gdf.columns):
        raise KeyError("edges_gdf must contain 'u' and 'v' endpoint columns")

    one_way = (
        edges_gdf[oneway].fillna(False).astype(bool)
        if oneway in edges_gdf.columns
        else pd.Series(False, index=edges_gdf.index)
    )
    if directed is None:
        directed = bool(one_way.any())
    graph: nx.Graph = nx.DiGraph() if directed else nx.Graph()

    node_columns = [c for c in nodes_gdf.columns if c not in {node_id, "geometry"}]
    records = pd.DataFrame(nodes_gdf[node_columns])
    if "geometry" in nodes_gdf.columns:
        records["x"] = [getattr(geom, "x", np.nan) for geom in nodes_gdf.geometry]
        records["y"] = [getattr(geom, "y", np.nan) for geom in nodes_gdf.geometry]
    graph.add_nodes_from(
        (
            node,
            {k: v for k, v in attrs.items() if not isinstance(v, list) and _present(v)},
        )
        for node, attrs in zip(nodes_gdf[node_id], records.to_dict("records"), strict=True)
    )

    edges = pd.DataFrame(edges_gdf.drop(columns="geometry", errors="ignore"))
    if weight in edges:
        edges[weight] = pd.to_numeric(edges[weight], errors="coerce")
    elif "geometry" in edges_gdf.columns:
        edges[weight] = edges_gdf.geometry.length.to_numpy()
    else:
        edges[weight] = 1.0
    keep = np.isfinite(edges[weight].to_numpy(dtype=float))
    edges, one_way = edges.loc[keep], one_way.loc[keep]
    if directed:
        back = edges.loc[~one_way.to_numpy()].rename(columns={"u": "v", "v": "u"})
        edges = pd.concat([edges, back], ignore_index=True)
        key = [edges["u"], edges["v"]]
    else:
        pair = np.sort(edges[["u", "v"]].to_numpy(), axis=1)
        key = [pair[:, 0], pair[:, 1]]
    edges = edges.assign(_a=key[0], _b=key[1]).sort_values(weight, kind="stable")
    edges = edges.drop_duplicates(["_a", "_b"]).drop(columns=["_a", "_b"])
    graph.add_edges_from(
        (
            record.pop("u"),
            record.pop("v"),
            {k: v for k, v in record.items() if isinstance(v, list) or _present(v)},
        )
        for record in edges.to_dict("records")
    )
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
    """Compute betweenness and closeness with igraph, rescaled as in NetworkX."""
    import igraph as ig

    nodes = list(graph.nodes)
    index = {node: i for i, node in enumerate(nodes)}
    edges = list(graph.edges(data=weight))
    directed = graph.is_directed()
    ig_graph = ig.Graph(
        n=len(nodes), edges=[(index[u], index[v]) for u, v, _ in edges], directed=directed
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
        counts = np.asarray(
            ig_graph.betweenness(directed=directed, weights=weights, sources=sources), dtype=float
        )
        if not directed:  # undirected igraph counts each pair once; NetworkX counts both ways
            counts = 2 * counts
        if n <= 2:
            values = np.zeros(n)
        elif sampled is None:
            values = counts / ((n - 1) * (n - 2))
        elif _NETWORKX_VERSION < (3, 5):
            # NetworkX before 3.5 scales every node by n / k (Python 3.10 has 3.4 at most)
            k = len(sampled)
            values = counts * n / (k * (n - 1) * (n - 2))
        else:
            # A sampled source cannot lie on its own paths: NetworkX rescales it on k - 1 sources.
            k = len(sampled)
            scale = np.full(n, 1 / (k * (n - 2)))
            scale[sources] = 1 / ((k - 1) * (n - 2)) if k > 1 else np.nan
            values = counts * scale
        out["betweenness"] = dict(zip(nodes, values, strict=True))

    if closeness:
        # NetworkX measures the closeness of a directed graph on the distances *to* a node.
        values = np.nan_to_num(
            np.asarray(ig_graph.closeness(weights=weights, normalized=True, mode="in"), dtype=float)
        )
        # Wasserman and Faust's correction for disconnected graphs, as in NetworkX: the share
        # of the nodes from which a node can be reached.
        if directed:
            reachable = _reaching_counts(graph, nodes)
        else:
            membership = ig_graph.connected_components().membership
            reachable = np.bincount(membership)[membership]
        if n > 1:
            values = values * (reachable - 1) / (n - 1)
        out["closeness"] = dict(zip(nodes, values, strict=True))
    return out


def _reaching_counts(graph: nx.DiGraph, nodes: list) -> np.ndarray:
    """Count, for each node, how many nodes can reach it (including itself)."""
    condensed = nx.condensation(graph)
    sizes = {c: len(members) for c, members in condensed.nodes(data="members")}
    counts = {c: sizes[c] + sum(sizes[a] for a in nx.ancestors(condensed, c)) for c in condensed}
    mapping = condensed.graph["mapping"]
    return np.array([counts[mapping[node]] for node in nodes], dtype=float)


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
    """Compute the centrality of the nodes of a multiplex network.

    The function returns a copy of the nodes with degree, degree centrality and, by default,
    weighted betweenness and closeness. For large networks, use ``approximate_k`` to estimate
    betweenness from a sample of nodes.

    ``backend`` indicates the library used for computing betweenness and closeness:

    - ``"igraph"`` (``pip install gtfs-access[igraph]``), much faster on large networks;
    - ``"networkx"``;
    - ``"auto"``, which uses igraph when it is installed.

    The two libraries return the same values, also when betweenness is estimated from a sample,
    as long as the cost of every edge is higher than zero. Otherwise, neither of them counts the
    shortest paths exactly.

    When the multiplex network includes one-way rides, the graph is directed (see
    :func:`multiplex_to_graph`). In this case, betweenness considers the direction of the paths
    and closeness is based on the travel times *to* each node, as in NetworkX.
    """
    backend = _resolve_backend(backend)
    graph = multiplex_to_graph(nodes_gdf, edges_gdf, node_id=node_id, weight=weight)
    out = nodes_gdf.copy()

    # degree counts neighbours, whichever way the edges run
    neighbours = graph.to_undirected(as_view=True) if graph.is_directed() else graph
    out["degree"] = out[node_id].map(dict(neighbours.degree())).fillna(0).astype(float)
    out["degree_centrality"] = out[node_id].map(nx.degree_centrality(neighbours)).fillna(0.0)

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
    """Summarise the centrality measures of the nodes for each layer of the multiplex network."""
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
    """Compute the shortest-path costs between the sampled nodes, with SciPy.

    Each ordered pair is considered once.
    """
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
    sample_from: Iterable | None = None,
) -> dict[str, float]:
    """Measure the connectivity of a network and the cost of its shortest paths.

    The costs are computed between ``sample_size`` nodes, extracted from ``sample_from`` (all the
    nodes if ``None``). Each ordered pair is considered once.
    """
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

    candidates = (
        list(graph.nodes)
        if sample_from is None
        else [node for node in sample_from if node in graph]
    )
    sampled = _sample_node_ids(candidates, sample_size, random_state)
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
    sample_layer: str | None = "ped",
) -> pd.DataFrame:
    """Measure how the network changes when each group of edges is removed.

    The edges can be grouped, for example, by ``layer``, to analyse the resilience to the removal
    of a mode, or by ``route_id``, to analyse the vulnerability to the removal of a route. Each
    scenario is compared with the full network. The path costs are computed between the nodes of
    ``sample_layer``. By default, this is the walking network, so that the nodes represent places
    rather than stops. When ``None``, all the nodes are considered.
    """
    if group_column not in edges_gdf.columns:
        raise KeyError(f"{group_column!r} not found in edges_gdf")
    sample_from = None
    if sample_layer is not None and "layer" in nodes_gdf.columns:
        sample_from = nodes_gdf.loc[nodes_gdf["layer"].eq(sample_layer), node_id].tolist()
        if not sample_from:
            layers = sorted(map(str, nodes_gdf["layer"].dropna().unique()))
            raise ValueError(
                f"no nodes in layer {sample_layer!r} to sample (layers: {layers}); "
                "give sample_layer, or None for every node"
            )

    ignore = set(ignore_groups or [])
    baseline_graph = multiplex_to_graph(nodes_gdf, edges_gdf, node_id=node_id, weight=weight)
    baseline = connectivity_summary(
        baseline_graph,
        weight=weight,
        sample_size=sample_size,
        random_state=random_state,
        sample_from=sample_from,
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
            sample_from=sample_from,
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
    sample_layer: str | None = "ped",
) -> pd.DataFrame:
    """Measure how the network changes when each mode is removed.

    See :func:`resilience_by_edge_group` for details.
    """
    return resilience_by_edge_group(
        nodes_gdf,
        edges_gdf,
        group_column=layer_column,
        node_id=node_id,
        weight=weight,
        sample_size=sample_size,
        random_state=random_state,
        ignore_groups=ignore_layers,
        sample_layer=sample_layer,
    )


__all__ = [
    "multiplex_to_graph",
    "centrality_summary_by_layer",
    "connectivity_summary",
    "mode_resilience",
    "multiplex_centrality",
    "resilience_by_edge_group",
]
