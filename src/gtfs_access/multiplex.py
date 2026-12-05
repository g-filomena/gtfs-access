"""Multiplex public-transport + pedestrian network construction."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point

from .gtfs import split_routes_at_stops
from .network import nodes_from_edges, reset_index_graph_gdfs

GTFS_ROUTE_TYPE_LABELS: dict[int, str] = {
    0: "tram",
    1: "metro",
    2: "rail",
    3: "bus",
    4: "ferry",
    5: "cable_tram",
    6: "aerial_lift",
    7: "funicular",
    11: "trolleybus",
    12: "monorail",
}


def _route_layer_label(route_type) -> str:
    try:
        return GTFS_ROUTE_TYPE_LABELS.get(int(route_type), f"route_{route_type}")
    except Exception:
        return f"route_{route_type}"


def multiGraph_fromGDF(nodes_gdf, edges_gdf, nodeIDcolumn="nodeID"):
    """Backward-compatible NetworkX MultiGraph builder."""
    from .network import gdfs_to_multigraph

    return gdfs_to_multigraph(nodes_gdf, edges_gdf, node_id=nodeIDcolumn)


def _clip_nodes_and_edges(nodes_gdf: gpd.GeoDataFrame, edges_gdf: gpd.GeoDataFrame, study_area) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    if study_area is None:
        return nodes_gdf, edges_gdf
    nodes = nodes_gdf.loc[nodes_gdf.geometry.within(study_area)].copy()
    valid = set(nodes["nodeID"])
    edges = edges_gdf.loc[edges_gdf["u"].isin(valid) & edges_gdf["v"].isin(valid)].copy()
    return nodes, edges


def _add_3d_geometry(nodes_gdf: gpd.GeoDataFrame, edges_gdf: gpd.GeoDataFrame, z: float) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    nodes = nodes_gdf.copy()
    edges = edges_gdf.copy()
    nodes["z"] = z
    nodes["geometry"] = nodes.geometry.map(lambda point: Point(point.x, point.y, z))
    edges["geometry"] = edges.geometry.map(lambda line: LineString([(x, y, z) for x, y, *_ in line.coords]))
    return nodes, edges


def _prepare_route_layers(routes_gdf: gpd.GeoDataFrame, crs, study_area=None) -> list[tuple[str, gpd.GeoDataFrame, gpd.GeoDataFrame]]:
    route_segments = split_routes_at_stops(routes_gdf)
    if route_segments.empty:
        return []

    layers: list[tuple[str, gpd.GeoDataFrame, gpd.GeoDataFrame]] = []
    for route_type, group in route_segments.groupby("route_type", dropna=False):
        label = _route_layer_label(route_type)
        edges = group.copy().reset_index(drop=True)
        nodes, edges = nodes_from_edges(edges)
        nodes = nodes.set_crs(crs, allow_override=True)
        edges = edges.set_crs(crs, allow_override=True)
        nodes, edges = _clip_nodes_and_edges(nodes, edges, study_area)
        if not edges.empty:
            layers.append((label, nodes, edges))
    return layers


def _normalise_layer_inputs(
    route_layer_labels: Sequence[str],
    Zs: Sequence[float] | None,
    layer_labels: Sequence[str] | None,
    transfer_distances: Mapping[str, float] | Sequence[float] | None,
) -> tuple[list[float], list[str], dict[str, float]]:
    labels = ["ped", *route_layer_labels] if layer_labels is None else list(layer_labels)
    if len(labels) != len(route_layer_labels) + 1:
        raise ValueError("layer_labels must include one pedestrian label plus one label per route layer")

    z_values = list(range(len(labels))) if Zs is None else list(Zs)
    if len(z_values) != len(labels):
        raise ValueError("Zs must have the same length as layer_labels")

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
    """Link each node of a transport layer to the nearest pedestrian node within ``max_link_distance``.

    Distances are planar (the layers' z is ignored). Nodes with no pedestrian node within the
    threshold stay unlinked: they cannot be reached on foot, and are reported with a warning.
    """
    columns = ["u", "v", "geometry", "length", "time", "layer", "target_layer", "freq"]
    if layer_nodes.empty or ped_nodes.empty:
        return gpd.GeoDataFrame(columns=columns, geometry="geometry", crs=ped_nodes.crs)

    def flat(nodes: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        points = gpd.points_from_xy(nodes.geometry.x, nodes.geometry.y, crs=nodes.crs)
        return gpd.GeoDataFrame({"m_nodeID": nodes["m_nodeID"].to_numpy()}, geometry=points, crs=nodes.crs)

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
            "geometry": [LineString([a, b]) for a, b in zip(ped_geometry.loc[u], layer_geometry.loc[v], strict=True)],
            "length": length,
            "time": length * 60.0 / walking_speed,
            "layer": "inter_layer",
            "target_layer": layer_label,
            "freq": np.nan,
        },
        geometry="geometry",
        crs=ped_nodes.crs,
    )


def waiting_time(multiplex_nodes, multiplex_edges, one_direction=True):
    """Add expected waiting time and total time to multiplex transport edges.

    Frequency is interpreted as trips per analysed time window/hour, consistent with the GTFS
    pre-processing output. Expected wait is ``0.5 * 60 / frequency``. If ``one_direction`` is
    true, node-level incident frequency is halved before calculating edge waits.
    """
    edges = multiplex_edges.copy()
    transport = ~edges["layer"].isin(["ped", "inter_layer"])
    edges["freq"] = pd.to_numeric(edges.get("freq", np.nan), errors="coerce")

    if one_direction:
        edges.loc[transport, "freq"] = edges.loc[transport, "freq"] / 2.0

    edges["waitTime"] = 0.0
    valid = transport & edges["freq"].gt(0)
    edges.loc[valid, "waitTime"] = 0.5 * 60.0 / edges.loc[valid, "freq"]
    edges["time"] = pd.to_numeric(edges.get("time", edges.geometry.length), errors="coerce").fillna(edges.geometry.length)
    edges["time_wt"] = edges["time"] + edges["waitTime"]
    return edges


def create_multiplex_gdfs(
    nodes_gdf_ped: gpd.GeoDataFrame,
    edges_gdf_ped: gpd.GeoDataFrame,
    routes_gdf: gpd.GeoDataFrame,
    Zs: Sequence[float] | None = None,
    layer_labels: Sequence[str] | None = None,
    transfer_distances: Mapping[str, float] | Sequence[float] | None = None,
    study_area=None,
    *,
    walking_speed: float = 4000,
    max_link_distance: float | None = 50.0,
    index_ped_network: int = 0,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Build a lightweight multiplex network from a pedestrian graph and GTFS routes.

    Returns multiplex nodes and edges with ``m_nodeID``, ``layer``, ``length``, ``time`` and
    ``time_wt`` columns. The function expects projected CRS units for meaningful distances.

    Each stop is linked to the nearest pedestrian node within ``max_link_distance`` (metres,
    planar); stops farther than that stay unlinked, with a warning. ``None`` links every stop,
    however far. The link length is that distance plus the layer's transfer distance.
    """
    if index_ped_network != 0:
        raise NotImplementedError("The refactored implementation expects the pedestrian network as layer 0")
    if walking_speed <= 0:
        raise ValueError("walking_speed must be positive")
    if max_link_distance is not None and not max_link_distance > 0:
        raise ValueError("max_link_distance must be positive or None")

    ped_nodes, ped_edges = reset_index_graph_gdfs(nodes_gdf_ped, edges_gdf_ped, node_id="nodeID", edge_id="edgeID")
    if "length" not in ped_edges.columns:
        ped_edges["length"] = ped_edges.geometry.length
    if "time" not in ped_edges.columns:
        ped_edges["time"] = ped_edges["length"] * 60.0 / walking_speed
    ped_nodes = ped_nodes.copy()
    ped_edges = ped_edges.copy()

    route_layers = _prepare_route_layers(routes_gdf, ped_nodes.crs, study_area=study_area)
    route_layer_labels = [label for label, _, _ in route_layers]
    z_values, labels, transfer = _normalise_layer_inputs(route_layer_labels, Zs, layer_labels, transfer_distances)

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
    remapped_edges = [_remap_edges_to_multiplex(edges, nodes) for nodes, edges in zip(node_layers, edge_layers, strict=True)]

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

    multiplex_nodes = gpd.GeoDataFrame(pd.concat(node_layers, ignore_index=True), geometry="geometry", crs=ped_nodes.crs)
    all_edges = remapped_edges + [edges for edges in inter_edges if not edges.empty]
    multiplex_edges = gpd.GeoDataFrame(pd.concat(all_edges, ignore_index=True), geometry="geometry", crs=ped_nodes.crs)
    multiplex_edges["edgeID"] = np.arange(len(multiplex_edges), dtype=int)
    multiplex_edges = waiting_time(multiplex_nodes, multiplex_edges, one_direction=True)
    return multiplex_nodes.reset_index(drop=True), multiplex_edges.reset_index(drop=True)


__all__ = [
    "GTFS_ROUTE_TYPE_LABELS",
    "create_multiplex_gdfs",
    "multiGraph_fromGDF",
    "waiting_time",
]
