"""PTAL-style public transport accessibility scoring."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .network import (
    assign_nearest_node,
    gdfs_to_multigraph,
    reset_index_graph_gdfs,
    walking_time_to_stops,
)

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

DEFAULT_MODE_TYPES: tuple[int, ...] = (0, 1, 2, 3)


@dataclass(frozen=True)
class PTALParams:
    """Parameters for PTAL-style scoring.

    Distances are metres when the input CRS is projected in metres. ``walking_speed`` is metres
    per hour. ``missing_value`` controls what is written where no eligible service is reachable.
    """

    max_dist_bus: float = 500
    max_dist_tram: float = 600
    max_dist_metro: float = 1000
    max_dist_rail: float = 1500
    walking_speed: float = 4000
    reliability_penalty_bus: float = 2.0
    reliability_penalty_other: float = 0.75
    missing_value: float = np.nan

    @classmethod
    def from_mapping(cls, values: Mapping | None) -> PTALParams:
        if values is None:
            return cls()
        valid = {field for field in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in values.items() if key in valid})

    @property
    def thresholds_minutes(self) -> dict[int, float]:
        return {
            0: self.max_dist_tram * 60 / self.walking_speed,
            1: self.max_dist_metro * 60 / self.walking_speed,
            2: self.max_dist_rail * 60 / self.walking_speed,
            3: self.max_dist_bus * 60 / self.walking_speed,
        }

    @property
    def spatial_cutoff(self) -> float:
        return max(self.max_dist_bus, self.max_dist_tram, self.max_dist_metro, self.max_dist_rail) * 2


# Extended (Hierarchical Vehicle Type) route types, as half-open ranges of codes.
EXTENDED_ROUTE_TYPE_RANGES: tuple[tuple[int, int, int], ...] = (
    (100, 200, 2),  # railway services
    (200, 300, 3),  # coach services
    (400, 500, 1),  # urban railway (metro, underground)
    (700, 800, 3),  # bus services
    (800, 900, 11),  # trolleybus
    (900, 1000, 0),  # tram services
    (1000, 1100, 4),  # water transport
    (1300, 1400, 6),  # aerial lift
    (1400, 1500, 7),  # funicular
)


def basic_route_type(route_type) -> int | None:
    """Map a GTFS ``route_type``, basic or extended (e.g. 700, 900), to its basic code (0-12).

    Returns ``None`` for codes that are neither basic nor in a known extended range.
    """
    try:
        code = int(route_type)
    except (TypeError, ValueError):
        return None
    if code in GTFS_ROUTE_TYPE_LABELS:
        return code
    for low, high, basic in EXTENDED_ROUTE_TYPE_RANGES:
        if low <= code < high:
            return basic
    return None


def route_type_to_mode(route_type) -> str:
    """Return a readable mode label for a GTFS ``route_type`` code, basic or extended."""
    basic = basic_route_type(route_type)
    if basic is None:
        return f"route_{route_type}"
    return GTFS_ROUTE_TYPE_LABELS[basic]


def prepare_network_for_ptal(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    stops_gdf: gpd.GeoDataFrame,
    grid_gdf: gpd.GeoDataFrame,
) -> tuple[nx.MultiGraph, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Build a walking graph and assign stops/grid centroids to nearest network nodes."""
    nodes, edges = reset_index_graph_gdfs(nodes_gdf, edges_gdf, node_id="nodeID", edge_id="edgeID")
    edges = edges.copy()
    if "length" not in edges.columns:
        edges["length"] = edges.geometry.length
    graph = gdfs_to_multigraph(nodes, edges, node_id="nodeID")

    stops = stops_gdf.copy()
    if stops.crs != nodes.crs:
        stops = stops.to_crs(nodes.crs)
    stops = assign_nearest_node(stops, nodes, node_id="nodeID", output_column="node")

    grid = grid_gdf.copy()
    if grid.crs != nodes.crs:
        grid = grid.to_crs(nodes.crs)
    centroids = gpd.GeoDataFrame(grid.drop(columns="geometry"), geometry=grid.geometry.centroid, crs=grid.crs)
    centroids = assign_nearest_node(centroids, nodes, node_id="nodeID", output_column="node")
    grid["centroid"] = centroids.geometry
    grid["node"] = centroids["node"].values
    return graph, stops, grid


def _prepare_stops_for_ptal(stops_gdf: gpd.GeoDataFrame, params: PTALParams) -> gpd.GeoDataFrame:
    required = {"freq", "route_id", "route_type", "stop_id", "geometry", "node"}
    missing = required - set(stops_gdf.columns)
    if missing:
        raise KeyError(f"stops_gdf missing required columns: {sorted(missing)}")

    stops = stops_gdf.copy()
    stops["freq"] = pd.to_numeric(stops["freq"], errors="coerce")
    stops["route_type"] = pd.to_numeric(stops["route_type"], errors="coerce").astype("Int64")
    stops = stops.loc[stops["freq"].gt(0) & stops["route_type"].notna()].copy()
    stops["route_type_int"] = stops["route_type"].astype(int)
    stops["mode"] = stops["route_type_int"].map(route_type_to_mode)
    stops["k"] = np.where(stops["route_type_int"].eq(3), params.reliability_penalty_bus, params.reliability_penalty_other)
    stops["swt"] = 0.5 * (60.0 / stops["freq"])
    stops["awt"] = stops["swt"] + stops["k"]
    return stops


def _filter_stops(
    stops: gpd.GeoDataFrame,
    *,
    route_types_to_disregard: Iterable[int] | None = None,
    routeIDs_to_disregard: Iterable[str] | None = None,
) -> gpd.GeoDataFrame:
    out = stops.copy()
    if route_types_to_disregard:
        out = out.loc[~out["route_type_int"].isin({int(item) for item in route_types_to_disregard})].copy()
    if routeIDs_to_disregard:
        out = out.loc[~out["route_id"].astype(str).isin({str(item) for item in routeIDs_to_disregard})].copy()
    return out


def _eligible_stops_for_cell(
    row: pd.Series,
    *,
    graph: nx.Graph,
    stops: gpd.GeoDataFrame,
    spatial_index,
    params: PTALParams,
) -> pd.DataFrame:
    centroid = row["centroid"]
    candidate_positions = list(spatial_index.intersection(centroid.buffer(params.spatial_cutoff).bounds))
    if not candidate_positions:
        return stops.iloc[0:0].copy()

    matches = stops.iloc[candidate_positions].copy()
    matches = matches.loc[matches.geometry.distance(centroid).le(params.spatial_cutoff)].copy()
    if matches.empty:
        return matches

    walking_times = walking_time_to_stops(
        graph,
        row["node"],
        matches["node"].unique(),
        walking_speed=params.walking_speed,
        weight="length",
    )
    matches["wTime"] = matches["node"].map(walking_times)
    matches = matches.replace([np.inf, -np.inf], np.nan).dropna(subset=["wTime"])
    if matches.empty:
        return matches

    thresholds = params.thresholds_minutes
    fallback_threshold = params.max_dist_bus * 60 / params.walking_speed
    matches = matches.loc[
        matches.apply(
            lambda item: item["wTime"] <= thresholds.get(int(item["route_type_int"]), fallback_threshold),
            axis=1,
        )
    ].copy()
    if matches.empty:
        return matches

    matches = matches.drop_duplicates(subset=["route_id", "stop_id"], keep="first")
    matches["tat"] = matches["awt"] + matches["wTime"]
    matches = matches.loc[matches["tat"].gt(0)].copy()
    matches["edf"] = 30.0 / matches["tat"]
    return matches


def _score_by_route_type(matches: pd.DataFrame) -> dict[int, float]:
    """Calculate PTAL contribution per GTFS route type for already eligible services."""
    scores: dict[int, float] = {}
    if matches.empty:
        return scores
    for route_type, group in matches.groupby("route_type_int"):
        group = group.sort_values("edf", ascending=False)
        if group.empty:
            continue
        score = float(group.iloc[0]["edf"])
        if len(group) > 1:
            score += float(0.5 * group.iloc[1:]["edf"].sum())
        scores[int(route_type)] = score
    return scores


def _diagnostics_by_mode(matches: pd.DataFrame, mode_types: Iterable[int]) -> dict[str, float]:
    diagnostics: dict[str, float] = {}
    for route_type in mode_types:
        mode = route_type_to_mode(route_type)
        group = matches.loc[matches["route_type_int"].eq(int(route_type))]
        diagnostics[f"n_stops_{mode}"] = int(group["stop_id"].nunique()) if not group.empty else 0
        diagnostics[f"n_routes_{mode}"] = int(group["route_id"].nunique()) if not group.empty else 0
        diagnostics[f"min_walk_time_{mode}"] = float(group["wTime"].min()) if not group.empty else np.nan
        diagnostics[f"mean_awt_{mode}"] = float(group["awt"].mean()) if not group.empty else np.nan
    return diagnostics


def _prepare_ptal_inputs(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    grid_gdf: gpd.GeoDataFrame,
    stops_gdf: gpd.GeoDataFrame,
    ptal_params: PTALParams | Mapping | None,
    route_types_to_disregard: Iterable[int] | None,
    routeIDs_to_disregard: Iterable[str] | None,
) -> tuple[PTALParams, nx.MultiGraph, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    params = ptal_params if isinstance(ptal_params, PTALParams) else PTALParams.from_mapping(ptal_params)
    graph, stops, grid = prepare_network_for_ptal(nodes_gdf, edges_gdf, stops_gdf, grid_gdf)
    stops = _prepare_stops_for_ptal(stops, params)
    stops = _filter_stops(
        stops,
        route_types_to_disregard=route_types_to_disregard,
        routeIDs_to_disregard=routeIDs_to_disregard,
    )
    return params, graph, stops, grid


def compute_ptal(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    grid_gdf: gpd.GeoDataFrame,
    stops_gdf: gpd.GeoDataFrame,
    ptal_params: PTALParams | Mapping | None = None,
    route_types_to_disregard: list[int] | None = None,
    routeIDs_to_disregard: list[str] | None = None,
    *,
    index_column: str = "ix",
    show_progress: bool = False,
) -> gpd.GeoDataFrame:
    """Compute a PTAL-style accessibility index for each grid cell.

    Expected input:
    - ``nodes_gdf`` and ``edges_gdf`` describe the walk network.
    - ``grid_gdf`` contains polygon cells.
    - ``stops_gdf`` contains GTFS-derived stop frequencies from ``load_feeds`` or equivalent.
    """
    params, graph, stops, grid = _prepare_ptal_inputs(
        nodes_gdf,
        edges_gdf,
        grid_gdf,
        stops_gdf,
        ptal_params,
        route_types_to_disregard,
        routeIDs_to_disregard,
    )

    if stops.empty:
        out = grid.copy()
        out[index_column] = params.missing_value
        return out

    sindex = stops.sindex
    iterator = grid.iterrows()
    if show_progress:
        iterator = tqdm(iterator, total=len(grid), desc="PTAL")

    scores = []
    for _, row in iterator:
        matches = _eligible_stops_for_cell(row, graph=graph, stops=stops, spatial_index=sindex, params=params)
        by_type = _score_by_route_type(matches)
        scores.append(sum(by_type.values()) if by_type else params.missing_value)

    out = grid.copy()
    out[index_column] = scores
    return out


def compute_ptal_by_mode(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    grid_gdf: gpd.GeoDataFrame,
    stops_gdf: gpd.GeoDataFrame,
    ptal_params: PTALParams | Mapping | None = None,
    route_types_to_disregard: list[int] | None = None,
    routeIDs_to_disregard: list[str] | None = None,
    *,
    index_column: str = "ix",
    mode_prefix: str = "ix_",
    include_diagnostics: bool = True,
    mode_types: Iterable[int] | None = None,
    show_progress: bool = False,
) -> gpd.GeoDataFrame:
    """Compute total and mode-specific PTAL-style accessibility scores.

    The total score is decomposed by GTFS route type/mode. For each mode, the best eligible
    service contributes its full Equivalent Doorstep Frequency and additional eligible services
    contribute half, matching the PTAL-style aggregation used by :func:`compute_ptal`.

    Parameters
    ----------
    mode_types:
        Optional list of GTFS route type codes for which output columns should always be created.
        If omitted, the function uses standard tram/metro/rail/bus plus any route types observed
        in ``stops_gdf``.
    include_diagnostics:
        Add per-mode stop count, route count, minimum walking time and average waiting-time columns.
    """
    params, graph, stops, grid = _prepare_ptal_inputs(
        nodes_gdf,
        edges_gdf,
        grid_gdf,
        stops_gdf,
        ptal_params,
        route_types_to_disregard,
        routeIDs_to_disregard,
    )

    observed_types = set()
    if not stops.empty and "route_type_int" in stops:
        observed_types = {int(value) for value in stops["route_type_int"].dropna().unique()}
    ordered_mode_types = tuple(dict.fromkeys([*(mode_types or DEFAULT_MODE_TYPES), *sorted(observed_types)]))

    out = grid.copy()
    mode_columns = {route_type: f"{mode_prefix}{route_type_to_mode(route_type)}" for route_type in ordered_mode_types}
    for column in mode_columns.values():
        out[column] = 0.0

    if include_diagnostics:
        for key, value in _diagnostics_by_mode(pd.DataFrame(columns=["route_type_int", "stop_id", "route_id", "wTime", "awt"]), ordered_mode_types).items():
            out[key] = value

    if stops.empty:
        out[index_column] = params.missing_value
        return out

    sindex = stops.sindex
    iterator = out.iterrows()
    if show_progress:
        iterator = tqdm(iterator, total=len(out), desc="PTAL by mode")

    totals = []
    diagnostics_rows = []
    for idx, row in iterator:
        matches = _eligible_stops_for_cell(row, graph=graph, stops=stops, spatial_index=sindex, params=params)
        by_type = _score_by_route_type(matches)
        for route_type, score in by_type.items():
            column = mode_columns.get(route_type, f"{mode_prefix}{route_type_to_mode(route_type)}")
            if column not in out.columns:
                out[column] = 0.0
            out.at[idx, column] = score
        total = sum(by_type.values())
        totals.append(total if by_type else params.missing_value)
        if include_diagnostics:
            diagnostics_rows.append(_diagnostics_by_mode(matches, ordered_mode_types))

    out[index_column] = totals
    if include_diagnostics and diagnostics_rows:
        diagnostics_df = pd.DataFrame(diagnostics_rows, index=out.index)
        for column in diagnostics_df.columns:
            out[column] = diagnostics_df[column]

    mode_score_columns = [column for column in mode_columns.values() if column in out.columns]
    total_for_share = out[mode_score_columns].sum(axis=1).replace(0, np.nan)
    for column in mode_score_columns:
        share_column = column.replace(f"{mode_prefix}", "share_", 1)
        out[share_column] = out[column] / total_for_share
    out["dominant_mode"] = out[mode_score_columns].idxmax(axis=1).str.replace(f"^{mode_prefix}", "", regex=True)
    out.loc[total_for_share.isna(), "dominant_mode"] = pd.NA
    return out


# More explicit research-facing alias.
compute_ptal_decomposition = compute_ptal_by_mode


# Legacy internal name retained for old imports.
def _prepare_network_for_PTAL(nodes_gdf, edges_gdf, stops_gdf, grid_gdf):
    return prepare_network_for_ptal(nodes_gdf, edges_gdf, stops_gdf, grid_gdf)
