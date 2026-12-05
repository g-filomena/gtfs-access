"""Network and nearest-neighbour utilities used across the package."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import Point


def reset_index_graph_gdfs(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    *,
    node_id: str = "nodeID",
    edge_id: str = "edgeID",
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Return graph GeoDataFrames with explicit integer node and edge ID columns."""
    nodes = nodes_gdf.copy().reset_index(drop=True)
    edges = edges_gdf.copy().reset_index(drop=True)
    if node_id not in nodes.columns:
        nodes[node_id] = np.arange(len(nodes), dtype=int)
    if edge_id not in edges.columns:
        edges[edge_id] = np.arange(len(edges), dtype=int)
    nodes = nodes.set_index(node_id, drop=False)
    nodes.index.name = None
    edges = edges.set_index(edge_id, drop=False)
    edges.index.name = None
    return nodes, edges


def nearest_index(geometry, candidates: gpd.GeoDataFrame) -> int:
    """Return the index label of the nearest geometry in ``candidates``."""
    if candidates.empty:
        raise ValueError("candidates is empty")
    try:
        query_result = candidates.sindex.nearest(geometry, return_all=False)
        # GeoPandas/Shapely can return ndarray shaped (2, n) or tuple depending on versions.
        if isinstance(query_result, tuple):
            idx_pos = int(query_result[1][0])
        else:
            idx_pos = int(query_result[1][0])
        return candidates.index[idx_pos]
    except Exception:
        distances = candidates.geometry.distance(geometry)
        return distances.idxmin()


def nearest_distance_and_index(geometry, candidates: gpd.GeoDataFrame) -> tuple[float, int]:
    """Return nearest distance and index label."""
    idx = nearest_index(geometry, candidates)
    return float(candidates.loc[[idx]].distance(geometry).iloc[0]), idx


def min_distance_geometry_gdf(geometry, candidates: gpd.GeoDataFrame) -> tuple[float, int]:
    """Backward-compatible alias for nearest distance/index."""
    return nearest_distance_and_index(geometry, candidates)


def assign_nearest_node(
    points_gdf: gpd.GeoDataFrame,
    nodes_gdf: gpd.GeoDataFrame,
    *,
    node_id: str = "nodeID",
    output_column: str = "node",
) -> gpd.GeoDataFrame:
    """Assign each point geometry to the nearest node ID."""
    if node_id not in nodes_gdf.columns:
        raise KeyError(f"{node_id!r} not found in nodes_gdf")
    points = points_gdf.copy()
    if points.crs != nodes_gdf.crs:
        nodes_gdf = nodes_gdf.to_crs(points.crs)
    nearest_labels = [nearest_index(geom, nodes_gdf) for geom in points.geometry]
    points[output_column] = [nodes_gdf.loc[label, node_id] for label in nearest_labels]
    return points


def nodes_from_edges(edges_gdf: gpd.GeoDataFrame, *, precision: int = 6) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Derive endpoint nodes and ``u``/``v`` columns from LineString edges."""
    edges = edges_gdf.copy().reset_index(drop=True)
    records: dict[tuple[float, float], int] = {}
    geometries: list[Point] = []
    us: list[int] = []
    vs: list[int] = []

    def get_node_id(coord) -> int:
        key = (round(float(coord[0]), precision), round(float(coord[1]), precision))
        if key not in records:
            records[key] = len(records)
            geometries.append(Point(float(coord[0]), float(coord[1])))
        return records[key]

    for geom in edges.geometry:
        if geom is None or geom.is_empty or geom.geom_type != "LineString":
            raise ValueError("edges_gdf must contain non-empty LineString geometries")
        coords = list(geom.coords)
        us.append(get_node_id(coords[0]))
        vs.append(get_node_id(coords[-1]))

    edges["u"] = us
    edges["v"] = vs
    nodes = gpd.GeoDataFrame({"nodeID": list(range(len(geometries))), "geometry": geometries}, geometry="geometry", crs=edges.crs)
    nodes["x"] = nodes.geometry.x
    nodes["y"] = nodes.geometry.y
    return nodes, edges


def ensure_edge_endpoints(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    *,
    node_id: str = "nodeID",
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Ensure an edge GeoDataFrame has ``u`` and ``v`` endpoint columns."""
    nodes = nodes_gdf.copy()
    edges = edges_gdf.copy()
    if {"u", "v"}.issubset(edges.columns):
        return nodes, edges
    if node_id not in nodes.columns:
        nodes[node_id] = np.arange(len(nodes), dtype=int)
    start_nodes = []
    end_nodes = []
    for geom in edges.geometry:
        coords = list(geom.coords)
        start_nodes.append(nodes.loc[nearest_index(Point(coords[0]), nodes), node_id])
        end_nodes.append(nodes.loc[nearest_index(Point(coords[-1]), nodes), node_id])
    edges["u"] = start_nodes
    edges["v"] = end_nodes
    return nodes, edges


def gdfs_to_multigraph(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    *,
    node_id: str = "nodeID",
) -> nx.MultiGraph:
    """Build a NetworkX MultiGraph from node and edge GeoDataFrames."""
    nodes, edges = reset_index_graph_gdfs(nodes_gdf, edges_gdf, node_id=node_id)
    nodes, edges = ensure_edge_endpoints(nodes, edges, node_id=node_id)
    graph = nx.MultiGraph()

    for _, row in nodes.iterrows():
        attrs = {col: row[col] for col in nodes.columns if col != node_id and not isinstance(row[col], list) and pd.notna(row[col])}
        graph.add_node(row[node_id], **attrs)

    for _, row in edges.iterrows():
        attrs = {
            col: row[col]
            for col in edges.columns
            if col not in {"u", "v"} and (isinstance(row[col], list) or pd.notna(row[col]))
        }
        graph.add_edge(row["u"], row["v"], **attrs)
    return graph


def shortest_path_costs(
    graph: nx.Graph,
    sources: Sequence,
    targets: Sequence | None = None,
    *,
    weight: str = "length",
) -> pd.DataFrame:
    """Compute shortest-path costs from sources to targets."""
    if targets is None:
        targets = list(graph.nodes)
    rows = []
    for source in sources:
        costs = nx.single_source_dijkstra_path_length(graph, source, weight=weight)
        for target in targets:
            rows.append({"source": source, "target": target, "cost": costs.get(target, np.inf)})
    return pd.DataFrame(rows)


def walking_time_to_stops(
    graph: nx.Graph,
    source,
    stop_nodes: Iterable,
    *,
    walking_speed: float = 4000,
    weight: str = "length",
) -> dict:
    """Return walking time in minutes from a source node to multiple stop nodes."""
    if walking_speed <= 0:
        raise ValueError("walking_speed must be positive")
    stop_nodes = list(stop_nodes)
    lengths = nx.single_source_dijkstra_path_length(graph, source, weight=weight)
    return {
        node: (lengths.get(node, np.inf) * 60.0 / walking_speed)
        for node in stop_nodes
    }


def from_nx_to_igraph(graph: nx.Graph, weight: str = "length"):
    """Convert NetworkX graph to igraph when python-igraph is installed.

    This is provided for legacy compatibility. The package itself uses NetworkX and does not
    require ``python-igraph``.
    """
    try:
        import igraph as ig  # type: ignore
    except ImportError as exc:
        raise ImportError("Install gtfs-access[igraph] to use from_nx_to_igraph") from exc

    mapping = {node: idx for idx, node in enumerate(graph.nodes())}
    ig_graph = ig.Graph()
    ig_graph.add_vertices(len(mapping))
    edge_tuples = []
    weights = []
    for u, v, data in graph.edges(data=True):
        edge_tuples.append((mapping[u], mapping[v]))
        weights.append(float(data.get(weight, 1.0)))
    ig_graph.add_edges(edge_tuples)
    ig_graph.es["weight"] = weights
    ig_graph.vs["name"] = list(mapping.keys())
    return ig_graph
