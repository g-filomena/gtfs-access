"""Street networks as GeoDataFrames: graphs, nearest nodes and walking distances."""

from __future__ import annotations

from collections.abc import Sequence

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
    """Copies of the network GeoDataFrames indexed by explicit node and edge ID columns."""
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


def nearest_distance_and_index(geometry, candidates: gpd.GeoDataFrame) -> tuple[float, object]:
    """Distance to, and index label of, the geometry of ``candidates`` nearest to ``geometry``."""
    if candidates.empty:
        raise ValueError("candidates is empty")
    distances = candidates.geometry.distance(geometry)
    label = distances.idxmin()
    return float(distances.loc[label]), label


def assign_nearest_node(
    points_gdf: gpd.GeoDataFrame,
    nodes_gdf: gpd.GeoDataFrame,
    *,
    node_id: str = "nodeID",
    output_column: str = "node",
    distance_column: str | None = None,
) -> gpd.GeoDataFrame:
    """Copy of ``points_gdf`` with the ID of the nearest node (and, optionally, its distance)."""
    if node_id not in nodes_gdf.columns:
        raise KeyError(f"{node_id!r} not found in nodes_gdf")
    if nodes_gdf.crs != points_gdf.crs:
        nodes_gdf = nodes_gdf.to_crs(points_gdf.crs)
    points = points_gdf.copy()
    probes = gpd.GeoDataFrame(geometry=points.geometry.values, crs=points.crs)
    nearest = gpd.sjoin_nearest(
        probes,
        gpd.GeoDataFrame(
            {"_node": nodes_gdf[node_id].to_numpy()},
            geometry=nodes_gdf.geometry.values,
            crs=nodes_gdf.crs,
        ),
        how="left",
        distance_col="_distance",
    )
    nearest = nearest[~nearest.index.duplicated(keep="first")]  # equidistant nodes
    points[output_column] = nearest["_node"].to_numpy()
    if distance_column:
        points[distance_column] = nearest["_distance"].to_numpy()
    return points


def nodes_from_edges(
    edges_gdf: gpd.GeoDataFrame, *, precision: int = 6
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """End-point nodes of LineString edges, and the edges with ``u``/``v`` columns."""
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
    nodes = gpd.GeoDataFrame(
        {"nodeID": list(range(len(geometries))), "geometry": geometries},
        geometry="geometry",
        crs=edges.crs,
    )
    nodes["x"] = nodes.geometry.x
    nodes["y"] = nodes.geometry.y
    return nodes, edges


def _with_endpoints(
    nodes_gdf: gpd.GeoDataFrame, edges_gdf: gpd.GeoDataFrame, *, node_id: str
) -> gpd.GeoDataFrame:
    """Edges with ``u``/``v``: as given, or the nodes nearest to their end points."""
    if {"u", "v"}.issubset(edges_gdf.columns):
        return edges_gdf
    edges = edges_gdf.copy()
    for column, position in (("u", 0), ("v", -1)):
        ends = gpd.GeoDataFrame(
            geometry=[Point(line.coords[position]) for line in edges.geometry], crs=edges.crs
        )
        edges[column] = assign_nearest_node(ends, nodes_gdf, node_id=node_id)["node"].to_numpy()
    return edges


def gdfs_to_multigraph(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    *,
    node_id: str = "nodeID",
) -> nx.MultiGraph:
    """NetworkX MultiGraph of a network, with the GeoDataFrames' columns as attributes."""
    nodes, edges = reset_index_graph_gdfs(nodes_gdf, edges_gdf, node_id=node_id)
    edges = _with_endpoints(nodes, edges, node_id=node_id)
    graph = nx.MultiGraph()

    for _, row in nodes.iterrows():
        attrs = {
            col: row[col]
            for col in nodes.columns
            if col != node_id and not isinstance(row[col], list) and pd.notna(row[col])
        }
        graph.add_node(row[node_id], **attrs)

    for _, row in edges.iterrows():
        attrs = {
            col: row[col]
            for col in edges.columns
            if col not in {"u", "v"} and (isinstance(row[col], list) or pd.notna(row[col]))
        }
        graph.add_edge(row["u"], row["v"], **attrs)
    return graph


def network_distances(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    sources: Sequence,
    *,
    cutoff: float,
    targets: Sequence | None = None,
    node_id: str = "nodeID",
    weight: str | None = None,
    batch_size: int = 64,
) -> pd.DataFrame:
    """Shortest network distances from each source node to the nodes within ``cutoff``.

    The network is undirected; ``weight`` is an edge column (the geometry length if ``None``).
    Computed with SciPy's Dijkstra, ``batch_size`` sources at a time.

    Returns
    -------
    pandas.DataFrame
        ``source``, ``target`` (node IDs) and ``distance``, for every target reached within
        ``cutoff`` (only those in ``targets``, if given).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    ids = pd.Index(nodes_gdf[node_id].to_numpy())
    if not ids.is_unique:
        raise ValueError(f"{node_id!r} must be unique")
    edges = _with_endpoints(nodes_gdf, edges_gdf, node_id=node_id)
    lengths = edges.geometry.length if weight is None else edges[weight].astype(float)
    u = ids.get_indexer(edges["u"])
    v = ids.get_indexer(edges["v"])
    valid = (u >= 0) & (v >= 0)
    n = len(ids)
    # Parallel edges: the sparse matrix would sum their lengths, so keep the shortest per pair.
    pairs = pd.DataFrame(
        {"a": np.minimum(u, v)[valid], "b": np.maximum(u, v)[valid], "w": lengths.to_numpy()[valid]}
    )
    pairs = pairs.groupby(["a", "b"], as_index=False)["w"].min()
    pairs["w"] = pairs["w"].clip(lower=1e-9)  # zero-length edges would vanish from the matrix
    matrix = coo_matrix((pairs["w"], (pairs["a"], pairs["b"])), shape=(n, n)).tocsr()

    source_positions = ids.get_indexer(pd.Index(pd.unique(np.asarray(sources))))
    if (source_positions < 0).any():
        raise KeyError("some sources are not nodes of the network")
    target_positions = (
        None if targets is None else ids.get_indexer(pd.Index(pd.unique(np.asarray(targets))))
    )
    if target_positions is not None:
        target_positions = target_positions[target_positions >= 0]

    frames = []
    for start in range(0, len(source_positions), batch_size):
        batch = source_positions[start : start + batch_size]
        distances = dijkstra(matrix, directed=False, indices=batch, limit=cutoff)
        if target_positions is not None:
            distances = distances[:, target_positions]
        rows, cols = np.nonzero(np.isfinite(distances))
        target_index = cols if target_positions is None else target_positions[cols]
        frames.append(
            pd.DataFrame(
                {
                    "source": ids[batch[rows]],
                    "target": ids[target_index],
                    "distance": distances[rows, cols],
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=["source", "target", "distance"])
    return pd.concat(frames, ignore_index=True)
