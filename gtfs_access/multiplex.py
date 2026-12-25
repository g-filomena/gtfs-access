"""Construction of multiplex networks, which combine public transport and the walking network."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point

from .gtfs import split_routes_at_stops
from .modes import route_type_to_mode
from .network import reset_index_graph_gdfs


def _route_layer_label(route_type) -> str:
    return route_type_to_mode(route_type)


def _clip_nodes_and_edges(
    nodes_gdf: gpd.GeoDataFrame, edges_gdf: gpd.GeoDataFrame, study_area
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    if study_area is None:
        return nodes_gdf, edges_gdf
    nodes = nodes_gdf.loc[nodes_gdf.geometry.within(study_area)].copy()
    valid = set(nodes["nodeID"])
    edges = edges_gdf.loc[edges_gdf["u"].isin(valid) & edges_gdf["v"].isin(valid)].copy()
    return nodes, edges


def _add_3d_geometry(
    nodes_gdf: gpd.GeoDataFrame, edges_gdf: gpd.GeoDataFrame, z: float
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    nodes = nodes_gdf.copy()
    edges = edges_gdf.copy()
    nodes["z"] = z
    nodes["geometry"] = nodes.geometry.map(lambda point: Point(point.x, point.y, z))
    edges["geometry"] = edges.geometry.map(
        lambda line: LineString([(x, y, z) for x, y, *_ in line.coords])
    )
    return nodes, edges


def _route_layer(segments: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Create the nodes and the edges of a layer. The stops of each route are separate nodes."""
    ends = pd.concat(
        [
            pd.DataFrame(
                {
                    "route_index": segments["route_index"].to_numpy(),
                    "seq": segments["seq"].to_numpy() + offset,
                    "stop_id": segments[stop].to_numpy(),
                    "geometry": [Point(line.coords[position]) for line in segments.geometry],
                }
            )
            for offset, stop, position in ((0, "from_stop", 0), (1, "to_stop", -1))
        ],
        ignore_index=True,
    ).drop_duplicates(["route_index", "seq"])
    route_columns = [
        c for c in ("route_id", "direction_id", "route_type", "freq", "feed") if c in segments
    ]
    per_route = segments.drop_duplicates("route_index").set_index("route_index")[route_columns]
    ends = ends.join(per_route, on="route_index").reset_index(drop=True)
    ends["nodeID"] = np.arange(len(ends))
    nodes = gpd.GeoDataFrame(ends, geometry="geometry", crs=segments.crs)

    node_of = nodes.set_index(["route_index", "seq"])["nodeID"]
    edges = segments.copy()
    edges["u"] = node_of.reindex(
        pd.MultiIndex.from_arrays([edges["route_index"], edges["seq"]])
    ).to_numpy()
    edges["v"] = node_of.reindex(
        pd.MultiIndex.from_arrays([edges["route_index"], edges["seq"] + 1])
    ).to_numpy()
    edges["oneway"] = True  # a ride goes from a stop to the next one
    return nodes, edges


def _prepare_route_layers(
    routes_gdf: gpd.GeoDataFrame, crs, study_area=None, stops_gdf=None
) -> list[tuple[str, gpd.GeoDataFrame, gpd.GeoDataFrame]]:
    routes = routes_gdf.set_crs(crs) if routes_gdf.crs is None else routes_gdf.to_crs(crs)
    route_segments = split_routes_at_stops(routes, stops_gdf)
    if route_segments.empty:
        return []

    layers: list[tuple[str, gpd.GeoDataFrame, gpd.GeoDataFrame]] = []
    for route_type, group in route_segments.groupby("route_type", dropna=False):
        label = _route_layer_label(route_type)
        nodes, edges = _route_layer(group.reset_index(drop=True))
        nodes, edges = _clip_nodes_and_edges(nodes, edges, study_area)
        if not edges.empty:
            layers.append((label, nodes, edges))
    return layers


def _normalise_layer_inputs(
    route_layer_labels: Sequence[str],
    z_values: Sequence[float] | None,
    layer_labels: Sequence[str] | None,
    transfer_distances: Mapping[str, float] | Sequence[float] | None,
) -> tuple[list[float], list[str], dict[str, float]]:
    labels = ["ped", *route_layer_labels] if layer_labels is None else list(layer_labels)
    if len(labels) != len(route_layer_labels) + 1:
        raise ValueError(
            "layer_labels must include one pedestrian label plus one label per route layer"
        )

    z_values = list(range(len(labels))) if z_values is None else list(z_values)
    if len(z_values) != len(labels):
        raise ValueError("z_values must have the same length as layer_labels")

    if transfer_distances is None:
        transfer = {label: 0.0 for label in labels}
    elif isinstance(transfer_distances, Mapping):
        transfer = {label: float(transfer_distances.get(label, 0.0)) for label in labels}
    else:
        values = list(transfer_distances)
        if len(values) != len(labels):
            raise ValueError("transfer_distances must have the same length as layer_labels")
        transfer = {label: float(value) for label, value in zip(labels, values, strict=True)}
    return z_values, labels, transfer


def _assign_multiplex_node_ids(node_layers: list[gpd.GeoDataFrame]) -> list[gpd.GeoDataFrame]:
    offset = 0
    out: list[gpd.GeoDataFrame] = []
    for nodes in node_layers:
        nodes = nodes.copy().reset_index(drop=True)
        nodes["m_nodeID"] = np.arange(offset, offset + len(nodes), dtype=int)
        offset += len(nodes)
        out.append(nodes)
    return out


def _remap_edges_to_multiplex(edges: gpd.GeoDataFrame, nodes: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    mapping = nodes.set_index("nodeID")["m_nodeID"].to_dict()
    out = edges.copy()
    out["u"] = out["u"].map(mapping)
    out["v"] = out["v"].map(mapping)
    return out.dropna(subset=["u", "v"]).astype({"u": int, "v": int})


def _inter_layer_links(
    ped_nodes: gpd.GeoDataFrame,
    layer_nodes: gpd.GeoDataFrame,
    *,
    layer_label: str,
    transfer_distance: float,
    walking_speed: float,
    max_link_distance: float | None,
) -> gpd.GeoDataFrame:
    """Link each node of a transport layer to the nearest walking node within ``max_link_distance``.

    The distances are planar, i.e. the elevation of the layers is not considered. The nodes that
    have no walking node within this distance are not linked. Since they cannot be reached on
    foot, a warning is raised.
    """
    columns = ["u", "v", "geometry", "length", "time", "layer", "target_layer", "freq", "oneway"]
    if layer_nodes.empty or ped_nodes.empty:
        return gpd.GeoDataFrame(columns=columns, geometry="geometry", crs=ped_nodes.crs)

    def flat(nodes: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        points = gpd.points_from_xy(nodes.geometry.x, nodes.geometry.y, crs=nodes.crs)
        return gpd.GeoDataFrame(
            {"m_nodeID": nodes["m_nodeID"].to_numpy()}, geometry=points, crs=nodes.crs
        )

    nearest = gpd.sjoin_nearest(
        flat(layer_nodes),
        flat(ped_nodes).rename(columns={"m_nodeID": "ped_id"}),
        how="inner",
        max_distance=max_link_distance,
        distance_col="distance",
    )
    nearest = nearest[~nearest.index.duplicated(keep="first")]  # equidistant pedestrian nodes
    unlinked = len(layer_nodes) - len(nearest)
    if unlinked:
        warnings.warn(
            f"{unlinked} of {len(layer_nodes)} '{layer_label}' nodes have no pedestrian node within "
            f"{max_link_distance} m and are not linked to the pedestrian layer",
            stacklevel=3,
        )

    ped_geometry = ped_nodes.set_index("m_nodeID").geometry
    layer_geometry = layer_nodes.set_index("m_nodeID").geometry
    u = nearest["ped_id"].astype(int).to_numpy()
    v = nearest["m_nodeID"].astype(int).to_numpy()
    length = nearest["distance"].to_numpy() + transfer_distance
    return gpd.GeoDataFrame(
        {
            "u": u,
            "v": v,
            "geometry": [
                LineString([a, b])
                for a, b in zip(ped_geometry.loc[u], layer_geometry.loc[v], strict=True)
            ],
            "length": length,
            "time": length * 60.0 / walking_speed,
            "layer": "inter_layer",
            "target_layer": layer_label,
            "freq": np.nan,
            "oneway": False,
        },
        geometry="geometry",
        crs=ped_nodes.crs,
    )


def add_waiting_times(multiplex_nodes, multiplex_edges):
    """Add the expected waiting time (``waitTime``) and the total time (``time_wt``) to the edges.

    The expected waiting time at a stop is half the headway of its route: ``0.5 * 60 / freq``
    minutes, where ``freq`` is the number of services per hour, as in :func:`load_feeds`. The
    links between a stop and the walking network can be used in both directions; therefore, half
    of the waiting time is assigned to each of them. In this way, each ride, from boarding to
    alighting, includes one waiting time, and so does each change of route.

    The ride segments without a ``time`` (i.e. the routes without duration) are assigned the
    median speed of their layer. When no segment in the layer has a time, they are left out of
    the shortest paths (NaN).
    """
    edges = multiplex_edges.copy()
    length = edges["length"] if "length" in edges else edges.geometry.length
    time = (
        pd.to_numeric(edges["time"], errors="coerce")
        if "time" in edges
        else pd.Series(np.nan, index=edges.index)
    )
    missing = time.isna()
    if missing.any():
        layer = edges["layer"] if "layer" in edges else pd.Series("", index=edges.index)
        speed = (length / time).where(time.gt(0)).groupby(layer).median()
        time = time.fillna(length / layer.map(speed))
        if time.isna().any():
            warnings.warn(
                f"{int(time.isna().sum())} edges have no time and no speed to estimate it from; "
                "shortest paths leave them out",
                stacklevel=2,
            )
    edges["time"] = time
    edges["waitTime"] = 0.0
    if "freq" in multiplex_nodes.columns:
        freq = pd.to_numeric(
            edges["v"].map(multiplex_nodes.set_index("m_nodeID")["freq"]), errors="coerce"
        )
        links = edges["layer"].eq("inter_layer") & freq.gt(0)
        edges.loc[links, "waitTime"] = 0.5 * (0.5 * 60.0 / freq[links])
    edges["time_wt"] = edges["time"] + edges["waitTime"]
    return edges


def build_multiplex(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    routes_gdf: gpd.GeoDataFrame,
    *,
    z_values: Sequence[float] | None = None,
    layer_labels: Sequence[str] | None = None,
    transfer_distances: Mapping[str, float] | Sequence[float] | None = None,
    study_area=None,
    walking_speed: float = 4800,
    max_link_distance: float | None = 50.0,
    stops_gdf: gpd.GeoDataFrame | None = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Build a multiplex network: the walking network (layer 0) and one layer for each GTFS mode.

    The function performs the following steps:

    1. The routes are split at their stops (see :func:`split_routes_at_stops`). When
       ``stops_gdf`` is not provided, they are split at the vertices of their lines. These only
       correspond to the stops when the routes are drawn from stop to stop
       (``use_shapes=False``).
    2. Each route is assigned its own stop nodes. As a consequence, changing route requires
       walking to the stop and waiting again.
    3. Each stop is linked to the nearest walking node.

    The rides are one-way, from one stop to the next (``oneway`` is true), so that a route can
    only be taken in its own direction. The walking edges and the links between stops and streets
    can be used in both directions.

    Parameters
    ----------
    nodes_gdf, edges_gdf:
        The walking network, in a projected CRS, in metres.
    routes_gdf, stops_gdf:
        The routes and the stops returned by :func:`load_feeds`.
    walking_speed:
        The walking speed, in metres per hour (4.8 km/h by default, as in PTAL).
    z_values, layer_labels:
        The elevation of each layer (``0, 1, 2, ...`` by default) and its name (by default,
        ``"ped"`` for the walking layer, and the mode for the others).
    max_link_distance:
        The maximum distance, in metres, between a stop and the nearest walking node. The stops
        that are farther away are not linked, and a warning is raised. When ``None``, every stop
        is linked, regardless of the distance. The length of the link is this distance plus the
        transfer distance of the layer.

    Returns
    -------
    nodes, edges:
        The nodes of the multiplex network, with ``m_nodeID`` and ``layer``, and its edges, with
        ``u``, ``v``, ``layer``, ``length``, ``time`` (walking or riding time, in minutes),
        ``waitTime`` and ``time_wt`` (``time`` plus the expected waiting time; see
        :func:`add_waiting_times`).
    """
    if walking_speed <= 0:
        raise ValueError("walking_speed must be positive")
    if max_link_distance is not None and not max_link_distance > 0:
        raise ValueError("max_link_distance must be positive or None")

    ped_nodes, ped_edges = reset_index_graph_gdfs(
        nodes_gdf, edges_gdf, node_id="nodeID", edge_id="edgeID"
    )
    if "length" not in ped_edges.columns:
        ped_edges["length"] = ped_edges.geometry.length
    if "time" not in ped_edges.columns:
        ped_edges["time"] = ped_edges["length"] * 60.0 / walking_speed
    ped_nodes = ped_nodes.copy()
    ped_edges = ped_edges.copy()
    ped_edges["oneway"] = False  # one-way streets do not bind pedestrians

    route_layers = _prepare_route_layers(
        routes_gdf, ped_nodes.crs, study_area=study_area, stops_gdf=stops_gdf
    )
    route_layer_labels = [label for label, _, _ in route_layers]
    z_values, labels, transfer = _normalise_layer_inputs(
        route_layer_labels, z_values, layer_labels, transfer_distances
    )

    ped_nodes["layer"] = labels[0]
    ped_edges["layer"] = labels[0]
    ped_nodes, ped_edges = _add_3d_geometry(ped_nodes, ped_edges, z_values[0])

    node_layers = [ped_nodes]
    edge_layers = [ped_edges]
    for i, (_, nodes, edges) in enumerate(route_layers, start=1):
        label = labels[i]
        nodes["layer"] = label
        edges["layer"] = label
        nodes, edges = _add_3d_geometry(nodes, edges, z_values[i])
        node_layers.append(nodes)
        edge_layers.append(edges)

    node_layers = _assign_multiplex_node_ids(node_layers)
    remapped_edges = [
        _remap_edges_to_multiplex(edges, nodes)
        for nodes, edges in zip(node_layers, edge_layers, strict=True)
    ]

    inter_edges = []
    for label, nodes in zip(labels[1:], node_layers[1:], strict=True):
        inter_edges.append(
            _inter_layer_links(
                node_layers[0],
                nodes,
                layer_label=label,
                transfer_distance=transfer[label],
                walking_speed=walking_speed,
                max_link_distance=max_link_distance,
            )
        )

    multiplex_nodes = gpd.GeoDataFrame(
        pd.concat(node_layers, ignore_index=True), geometry="geometry", crs=ped_nodes.crs
    )
    all_edges = remapped_edges + [edges for edges in inter_edges if not edges.empty]
    multiplex_edges = gpd.GeoDataFrame(
        pd.concat(all_edges, ignore_index=True), geometry="geometry", crs=ped_nodes.crs
    )
    multiplex_edges["edgeID"] = np.arange(len(multiplex_edges), dtype=int)
    multiplex_edges = add_waiting_times(multiplex_nodes, multiplex_edges)
    return multiplex_nodes.reset_index(drop=True), multiplex_edges.reset_index(drop=True)


__all__ = [
    "add_waiting_times",
    "build_multiplex",
]
