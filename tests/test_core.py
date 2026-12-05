from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import geopandas as gpd
from shapely.geometry import LineString, Point, box

from gtfs_access import (
    compute_ptal,
    compute_ptal_decomposition,
    create_square_grid,
    load_feeds,
    read_feed,
)


def _write_gtfs_zip(path: Path) -> None:
    tables = {
        "routes.txt": "route_id,route_short_name,route_long_name,route_type\nR1,10,Test Bus,3\n",
        "trips.txt": "route_id,service_id,trip_id,shape_id\nR1,S1,T1,SH1\nR1,S1,T2,SH1\n",
        "stops.txt": "stop_id,stop_name,stop_lat,stop_lon\nA,A Stop,53.4000,-2.9800\nB,B Stop,53.4010,-2.9810\n",
        "stop_times.txt": "trip_id,arrival_time,departure_time,stop_id,stop_sequence\nT1,08:00:00,08:00:00,A,1\nT1,08:10:00,08:10:00,B,2\nT2,08:30:00,08:30:00,A,1\nT2,08:40:00,08:40:00,B,2\n",
        "calendar.txt": "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nS1,1,1,1,1,1,0,0,20250101,20251231\n",
        "shapes.txt": "shape_id,shape_pt_lat,shape_pt_lon,shape_pt_sequence\nSH1,53.4000,-2.9800,1\nSH1,53.4010,-2.9810,2\n",
    }
    with ZipFile(path, "w") as zf:
        for name, text in tables.items():
            zf.writestr(name, text)


def test_read_feed_and_load_feeds(tmp_path):
    gtfs_zip = tmp_path / "sample.zip"
    _write_gtfs_zip(gtfs_zip)

    feed = read_feed(gtfs_zip)
    assert set(["routes", "trips", "stops", "stop_times"]).issubset(feed)

    routes, stops = load_feeds([gtfs_zip], target_crs="EPSG:27700", time_window=("08:00:00", "09:00:00"), weekday="wednesday")
    assert len(routes) == 1
    assert stops["freq"].sum() == 4
    assert routes.crs.to_string() == "EPSG:27700"


def test_grid_and_ptal(tmp_path):
    gtfs_zip = tmp_path / "sample.zip"
    _write_gtfs_zip(gtfs_zip)
    _, stops = load_feeds([gtfs_zip], target_crs="EPSG:27700", time_window=("08:00:00", "09:00:00"), weekday="wednesday")

    nodes = gpd.GeoDataFrame(
        {"nodeID": [0, 1], "geometry": [Point(stops.geometry.iloc[0].x, stops.geometry.iloc[0].y), Point(stops.geometry.iloc[1].x, stops.geometry.iloc[1].y)]},
        geometry="geometry",
        crs=stops.crs,
    )
    edges = gpd.GeoDataFrame(
        {"u": [0], "v": [1], "geometry": [LineString(nodes.geometry.tolist())]},
        geometry="geometry",
        crs=stops.crs,
    )
    study_area = box(*nodes.total_bounds).buffer(500)
    grid = create_square_grid(nodes, side_length=500, study_area=study_area)
    scored = compute_ptal(nodes, edges, grid, stops)
    assert "ix" in scored.columns
    assert scored["ix"].notna().any()


def test_ptal_mode_decomposition(tmp_path):
    gtfs_zip = tmp_path / "sample.zip"
    _write_gtfs_zip(gtfs_zip)
    _, stops = load_feeds([gtfs_zip], target_crs="EPSG:27700", time_window=("08:00:00", "09:00:00"), weekday="wednesday")

    nodes = gpd.GeoDataFrame(
        {"nodeID": [0, 1], "geometry": [Point(stops.geometry.iloc[0].x, stops.geometry.iloc[0].y), Point(stops.geometry.iloc[1].x, stops.geometry.iloc[1].y)]},
        geometry="geometry",
        crs=stops.crs,
    )
    edges = gpd.GeoDataFrame(
        {"u": [0], "v": [1], "geometry": [LineString(nodes.geometry.tolist())]},
        geometry="geometry",
        crs=stops.crs,
    )
    grid = create_square_grid(nodes, side_length=500, study_area=box(*nodes.total_bounds).buffer(500))
    scored = compute_ptal_decomposition(nodes, edges, grid, stops, include_diagnostics=True)
    assert {"ix", "ix_bus", "share_bus", "dominant_mode"}.issubset(scored.columns)
    assert scored["ix_bus"].sum() > 0


def test_multiplex_metrics():
    from gtfs_access import (
        centrality_summary_by_layer,
        mode_resilience,
        multiplex_centrality,
        resilience_by_edge_group,
    )

    nodes = gpd.GeoDataFrame(
        {
            "m_nodeID": [0, 1, 2, 3],
            "layer": ["ped", "ped", "bus", "bus"],
            "geometry": [Point(0, 0), Point(1, 0), Point(0, 1), Point(1, 1)],
        },
        geometry="geometry",
        crs="EPSG:27700",
    )
    edges = gpd.GeoDataFrame(
        {
            "u": [0, 1, 0, 1, 2],
            "v": [1, 3, 2, 3, 3],
            "layer": ["ped", "inter_layer", "inter_layer", "inter_layer", "bus"],
            "time_wt": [1.0, 0.5, 0.5, 0.5, 1.0],
            "geometry": [
                LineString([(0, 0), (1, 0)]),
                LineString([(1, 0), (1, 1)]),
                LineString([(0, 0), (0, 1)]),
                LineString([(1, 0), (1, 1)]),
                LineString([(0, 1), (1, 1)]),
            ],
        },
        geometry="geometry",
        crs="EPSG:27700",
    )
    centrality = multiplex_centrality(nodes, edges, approximate_k=2)
    assert "betweenness_time_wt" in centrality.columns
    summary = centrality_summary_by_layer(centrality)
    assert set(summary["layer"]) == {"ped", "bus"}
    resilience = resilience_by_edge_group(nodes, edges, group_column="layer", sample_size=None)
    assert "delta_largest_component_ratio" in resilience.columns
    mode = mode_resilience(nodes, edges, sample_size=None)
    assert list(mode["removed_group"]) == ["bus"]
