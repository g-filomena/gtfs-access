"""Street networks as GeoDataFrames: graphs, nearest nodes and walking distances."""

from __future__ import annotations

from collections.abc import Sequence

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point


def reset_index_graph_gdfs(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    *,
    node_id: str = "nodeID",
    edge_id: str = "edgeID",
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Return copies of the network GeoDataFrames, indexed by the columns of the node and edge IDs."""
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
    """Return the distance to the geometry of ``candidates`` nearest to ``geometry``, and its index."""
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
    """Return a copy of ``points_gdf`` with the ID of the nearest node.

    Optionally, the distance to the node is also included.
    """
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
    """Create the nodes from the end points of the edges, and add ``u``/``v`` to the edges."""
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
    """Return the edges with ``u``/``v``, matched to the nearest nodes when missing."""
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
    """Create a NetworkX MultiGraph from the node and edge GeoDataFrames of a network.

    The columns of the GeoDataFrames are included as attributes.
    """
    nodes, edges = reset_index_graph_gdfs(nodes_gdf, edges_gdf, node_id=node_id)
    edges = _with_endpoints(nodes, edges, node_id=node_id)
    graph = nx.MultiGraph()
    graph.add_nodes_from(
        (
            record[node_id],
            {
                key: value
                for key, value in record.items()
                if key != node_id and not isinstance(value, list) and _present(value)
            },
        )
        for record in nodes.to_dict("records")
    )
    graph.add_edges_from(
        (
            record["u"],
            record["v"],
            {
                key: value
                for key, value in record.items()
                if key not in {"u", "v"} and _present(value)
            },
        )
        for record in edges.to_dict("records")
    )
    return graph


def _present(value) -> bool:
    """Check that a value is not missing. Lists and geometries are never considered as missing."""
    if isinstance(value, (list, tuple, dict)) or hasattr(value, "geom_type"):
        return True
    return not pd.isna(value)


def _distance_matrix(u, v, weights, one_way, n: int, *, reverse: bool = False):
    """Create the sparse matrix of the edge weights, and check whether it is directed.

    In a sparse matrix, the weights of parallel edges would be summed. For this reason, only the
    shortest edge is kept for each pair of nodes. Zero weights would disappear from the matrix;
    therefore, they are set to 1e-9.
    """
    from scipy.sparse import coo_matrix

    u, v, weights, one_way = (np.asarray(a) for a in (u, v, weights, one_way))
    valid = (u >= 0) & (v >= 0) & ~np.isnan(weights)
    u, v, weights, one_way = u[valid], v[valid], weights[valid], one_way[valid]
    directed = bool(one_way.any())
    if directed:
        if reverse:
            u, v = v, u
        two_way = ~one_way
        a = np.concatenate([u, v[two_way]])
        b = np.concatenate([v, u[two_way]])
        w = np.concatenate([weights, weights[two_way]])
    else:
        a, b, w = np.minimum(u, v), np.maximum(u, v), weights
    pairs = pd.DataFrame({"a": a, "b": b, "w": w}).groupby(["a", "b"], as_index=False)["w"].min()
    pairs["w"] = pairs["w"].clip(lower=1e-9)
    if not directed:  # both ways in the matrix: SciPy would add the transpose at every call
        pairs = pd.concat(
            [pairs, pairs.loc[pairs["a"] != pairs["b"]].rename(columns={"a": "b", "b": "a"})]
        )
    matrix = coo_matrix((pairs["w"], (pairs["a"], pairs["b"])), shape=(n, n)).tocsr()
    return matrix, directed


def step_free(edges_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Return the edges that can be used by wheelchair, according to the tags in OpenStreetMap.

    The function leaves out the edges whose ``highway`` is ``steps`` and the ones tagged as
    ``wheelchair=no``, including the edges that result from merging such a way with others
    (``"footway;steps"``). All the other edges are kept. In fact, kerbs, slopes and surfaces are
    seldom tagged in OpenStreetMap, and a path without tags is assumed to be accessible.

    The networks returned by :func:`walk_network` include both columns (``wheelchair`` since
    version 0.7; the networks saved before only include ``highway``). When neither of them is
    available, the edges are returned unchanged.
    """
    keep = pd.Series(True, index=edges_gdf.index)
    for column, value in (("highway", "steps"), ("wheelchair", "no")):
        if column in edges_gdf.columns:
            values = edges_gdf[column].astype("string").fillna("")
            keep &= ~values.str.contains(rf"(?:^|;)\s*{value}\s*(?:;|$)", regex=True)
    return edges_gdf.loc[keep.to_numpy()]


_LOCAL_FROM = 20_000  # nodes: below this, every source searches the whole graph


def _batches(nodes_gdf, weight, cutoff: float, sources: np.ndarray, batch_size: int):
    """Divide the sources into batches, each with the nodes that it can reach (``None``: all).

    For each source, SciPy's Dijkstra processes every node of the graph. When the weight of the
    edges is their length, a node that is within ``cutoff`` along the network is also within
    ``cutoff`` in a straight line. Therefore, the sources are grouped on a grid whose cells have
    side ``cutoff``, and each group only considers the nodes of its cell and of the eight cells
    around it.
    """
    n = len(nodes_gdf)
    whole = n < _LOCAL_FROM or weight is not None or not np.isfinite(cutoff) or cutoff <= 0
    if not whole:
        geometry = nodes_gdf.geometry
        whole = not (geometry.geom_type == "Point").all()
    if whole:
        for start in range(0, len(sources), batch_size):
            yield None, sources[start : start + batch_size]
        return
    xy = np.column_stack([geometry.x, geometry.y])
    if not np.isfinite(xy).all():  # empty points: no place on the grid
        for start in range(0, len(sources), batch_size):
            yield None, sources[start : start + batch_size]
        return
    size = float(cutoff) * 1.001 + 1.0  # a margin for edges a little shorter than their chord
    cells = np.floor(xy / size).astype(np.int64)
    span = cells.max(axis=0) - cells.min(axis=0) + 3
    if span[0] * span[1] <= 9:  # the whole network is within reach anyway
        for start in range(0, len(sources), batch_size):
            yield None, sources[start : start + batch_size]
        return
    lowest = cells.min(axis=0) - 1
    key = (cells[:, 0] - lowest[0]) * span[1] + (cells[:, 1] - lowest[1])
    order = np.argsort(key, kind="stable")
    keys_sorted = key[order]
    source_keys = key[sources]
    for cell in np.unique(source_keys):
        around = np.array([cell + dx * span[1] + dy for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
        first = np.searchsorted(keys_sorted, around, side="left")
        last = np.searchsorted(keys_sorted, around, side="right")
        nodes_here = np.sort(np.concatenate([order[a:b] for a, b in zip(first, last, strict=True)]))
        here = sources[source_keys == cell]
        for start in range(0, len(here), max(batch_size, 256)):
            yield nodes_here, here[start : start + max(batch_size, 256)]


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
    oneway: str | None = "oneway",
    reverse: bool = False,
) -> pd.DataFrame:
    """Compute the shortest network distances from each source node to the nodes within ``cutoff``.

    The edges can be used in both directions, except for the ones with a true value in the column
    ``oneway`` (e.g. the rides of :func:`build_multiplex`), which only run from ``u`` to ``v``.
    When ``reverse`` is true, the distances *to* the sources are computed. ``weight`` is a column
    of the edges; when ``None``, the length of the geometry is used. The distances are computed
    with SciPy's Dijkstra, for ``batch_size`` sources at a time.

    Returns
    -------
    pandas.DataFrame
        The columns ``source``, ``target`` (node IDs) and ``distance``, for every target within
        ``cutoff`` (only the ones in ``targets``, when provided).
    """
    from scipy.sparse.csgraph import dijkstra

    ids = pd.Index(nodes_gdf[node_id].to_numpy())
    if not ids.is_unique:
        raise ValueError(f"{node_id!r} must be unique")
    edges = _with_endpoints(nodes_gdf, edges_gdf, node_id=node_id)
    lengths = edges.geometry.length if weight is None else edges[weight].astype(float)
    one_way = (
        edges[oneway].fillna(False).astype(bool).to_numpy()
        if oneway is not None and oneway in edges
        else np.zeros(len(edges), dtype=bool)
    )
    matrix, directed = _distance_matrix(
        ids.get_indexer(edges["u"]),
        ids.get_indexer(edges["v"]),
        lengths.to_numpy(dtype=float),
        one_way,
        len(ids),
        reverse=reverse,
    )

    source_positions = ids.get_indexer(pd.Index(pd.unique(np.asarray(sources))))
    if (source_positions < 0).any():
        raise KeyError("some sources are not nodes of the network")
    target_positions = (
        None if targets is None else ids.get_indexer(pd.Index(pd.unique(np.asarray(targets))))
    )
    if target_positions is not None:
        target_positions = target_positions[target_positions >= 0]

    wanted = None
    if target_positions is not None:
        wanted = np.zeros(len(ids), dtype=bool)
        wanted[target_positions] = True
    frames = []
    for nodes_here, batch in _batches(nodes_gdf, weight, cutoff, source_positions, batch_size):
        graph = matrix if nodes_here is None else matrix[nodes_here][:, nodes_here]
        indices = batch if nodes_here is None else np.searchsorted(nodes_here, batch)
        distances = dijkstra(graph, directed=True, indices=indices, limit=cutoff)
        reached = np.isfinite(distances)
        if wanted is not None:
            reached &= wanted if nodes_here is None else wanted[nodes_here]
        rows, cols = np.nonzero(reached)
        target_index = cols if nodes_here is None else nodes_here[cols]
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


def _mainland(nodes, edges, node_id: str, share: float = 0.01) -> gpd.GeoDataFrame:
    """Return the edges of the main parts of the walking network.

    These are the parts with at least ``share`` of the nodes and at least 40 nodes. The networks
    that are downloaded with all their parts (``retain_all``) can include small disconnected
    ones, such as a footpath that is cut at the edge of the area, or a walled garden. A point
    placed on one of them could not reach anything. For this reason, as in R5, the points are
    only placed on the other parts.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ids = pd.Index(nodes[node_id].to_numpy())
    u, v = ids.get_indexer(edges["u"]), ids.get_indexer(edges["v"])
    valid = (u >= 0) & (v >= 0)
    graph = coo_matrix((np.ones(valid.sum()), (u[valid], v[valid])), shape=(len(ids), len(ids)))
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    large = sizes >= min(max(share * len(ids), 40), sizes.max())
    keep = valid.copy()
    keep[valid] = large[labels[u[valid]]]
    return edges.loc[keep]


def _snap(points: gpd.GeoDataFrame, nodes, edges, node_id: str) -> pd.DataFrame:
    """Place each point on its nearest street.

    The function returns ``label`` (the position of the point), ``edge``, ``along`` (metres from
    the ``u`` end of the street), ``off`` (metres from the point to the street), ``u``, ``v`` and
    ``length``. The points without a street (i.e. when the network is empty) are left out.
    """
    located = gpd.GeoDataFrame(
        {"label": np.arange(len(points))},
        geometry=points.to_crs(nodes.crs).geometry.centroid.to_numpy(),
        crs=nodes.crs,
    )
    streets = gpd.GeoDataFrame(
        {"edge": np.arange(len(edges)), "u": edges["u"].to_numpy(), "v": edges["v"].to_numpy()},
        geometry=edges.geometry.to_numpy(),
        crs=edges.crs,
    ).to_crs(nodes.crs)
    near = gpd.sjoin_nearest(located, streets, how="inner", distance_col="off")
    near = near.loc[~near["label"].duplicated()].sort_values("label")
    lines = streets.geometry.to_numpy()[near["edge"].to_numpy()]
    along = shapely.line_locate_point(lines, near.geometry.to_numpy())
    length = shapely.length(lines)
    # the line may run from v to u: measure from the end nearer to u
    u_points = nodes.set_index(node_id).geometry.reindex(near["u"]).to_numpy()
    starts = shapely.get_point(lines, 0)
    ends = shapely.get_point(lines, -1)
    reversed_ = shapely.distance(starts, u_points) > shapely.distance(ends, u_points)
    along = np.where(reversed_, length - along, along)
    return pd.DataFrame(
        {
            "label": near["label"].to_numpy(),
            "edge": near["edge"].to_numpy(),
            "along": along,
            "off": near["off"].to_numpy(),
            "u": near["u"].to_numpy(),
            "v": near["v"].to_numpy(),
            "length": length,
        }
    )


def _street_ends(
    snapped: pd.DataFrame, minutes: np.ndarray | None = None, to_minutes: float = 1.0
) -> pd.DataFrame:
    """Return the two ends of the street of each point, with the cost of reaching them.

    The cost includes the walk to the street and the way along it. The latter is computed from
    the cost of the street (``minutes``, by street) or, when this is not provided, in metres.
    """
    share = (snapped["along"] / snapped["length"]).clip(0, 1).fillna(0.0).to_numpy()
    if minutes is None:
        cost = snapped["length"].to_numpy(dtype=float)
    else:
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


def _two_way_on_foot(edges: gpd.GeoDataFrame, layer: str | None) -> gpd.GeoDataFrame:
    """Return the edges, with the walking ones made two-way.

    The walking edges are the ones of ``layer`` or, without layers, all of them. When OSMnx
    downloads the network of a city, the one-way streets for cars are kept as such. However, they
    can be walked in both directions. Only the rides of a multiplex network keep their direction.
    """
    if "oneway" not in edges.columns:
        return edges
    if "layer" not in edges.columns:
        on_foot = np.ones(len(edges), dtype=bool)
    elif layer is not None:
        on_foot = edges["layer"].eq(layer).to_numpy()
    else:
        return edges
    if not on_foot.any():
        return edges
    return edges.assign(oneway=edges["oneway"].where(~on_foot, False))


def _walkable(nodes, edges, *, layer, node_id: str, weight: str, to_minutes: float):
    """Return the streets on which the places are located, and their cost in ``weight``.

    These are the two-way edges of ``layer`` (all the two-way edges if ``None``), without the
    small disconnected parts of the network. When there is no ``weight`` column (i.e. on a
    walking network), the weight is the length multiplied by ``to_minutes`` (minutes per metre).
    The function returns the edges (with ``weight``), the streets and the cost of each street.
    """
    edges = _two_way_on_foot(edges, layer)
    streets = np.ones(len(edges), dtype=bool)
    if layer is not None and "layer" in edges.columns:
        streets &= edges["layer"].eq(layer).to_numpy()
    if "oneway" in edges.columns:
        streets &= ~edges["oneway"].fillna(False).astype(bool).to_numpy()
    if not streets.any():
        raise ValueError(f"no two-way edges in layer {layer!r}")
    if edges.index.has_duplicates:
        edges = edges.reset_index(drop=True)
    edges = _with_endpoints(nodes, edges, node_id=node_id)
    if weight not in edges.columns:
        edges = edges.assign(**{weight: edges.geometry.length * to_minutes})
    mainland = edges.index.isin(_mainland(nodes, edges, node_id).index)
    streets = edges.loc[streets & mainland]
    cost = streets[weight].astype(float).to_numpy()
    cost = np.where(np.isnan(cost), streets.geometry.length.to_numpy() * to_minutes, cost)
    return edges, streets, cost


def _walks(nodes, edges, start: pd.DataFrame, end: pd.DataFrame, metres: float, node_id: str):
    """Compute the walking distances, within ``metres``, between two sets of placed points.

    The paths go through the ends of the streets or, when both points are on the same street,
    along it. The same pair may be returned more than once; in this case, the shortest distance
    should be used. The points that are farther than ``metres`` from any street (e.g. the stops
    outside the network) cannot be reached.
    """
    start = start.loc[start["off"].le(metres)]
    end = end.loc[end["off"].le(metres)]
    start_ends, end_ends = _street_ends(start), _street_ends(end)  # in metres
    start_nodes, end_nodes = start_ends["node"].unique(), end_ends["node"].unique()
    # the walks run both ways: from the side with fewer street ends, Dijkstra's cost
    backwards = len(end_nodes) < len(start_nodes)
    reach = network_distances(
        nodes,
        edges,
        end_nodes if backwards else start_nodes,
        cutoff=metres,
        targets=start_nodes if backwards else end_nodes,
        node_id=node_id,
        oneway=None,
    )
    if backwards:
        reach = reach.rename(columns={"source": "target", "target": "source"})
    pairs = start_ends.merge(reach, left_on="node", right_on="source").merge(
        end_ends, left_on="target", right_on="node", suffixes=("_a", "_b")
    )
    pairs["metres"] = pairs["snap_a"] + pairs["distance"] + pairs["snap_b"]
    same = start.merge(end, on="edge", suffixes=("_a", "_b"))
    same["metres"] = same["off_a"] + (same["along_a"] - same["along_b"]).abs() + same["off_b"]
    pairs = pd.concat(
        [pairs[["label_a", "label_b", "metres"]], same[["label_a", "label_b", "metres"]]],
        ignore_index=True,
    )
    pairs = pairs.loc[pairs["metres"].le(metres)]
    pairs = pairs.groupby(["label_a", "label_b"], as_index=False)["metres"].min()
    return pairs.rename(columns={"label_a": "a", "label_b": "b"})


def _point_keys(points: gpd.GeoDataFrame, crs) -> pd.Series:
    """Round the points (or the centroids) to the centimetre, to identify the ones that coincide."""
    located = points.to_crs(crs).geometry.centroid
    return pd.Series(
        [f"{x:.2f} {y:.2f}" for x, y in zip(located.x, located.y, strict=True)],
        index=range(len(points)),
    )
