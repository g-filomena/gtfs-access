from __future__ import annotations

import datetime as dt
from pathlib import Path
from zipfile import ZipFile

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, box

from gtfs_access import (
    PTALParams,
    compute_ptal,
    create_square_grid,
    fill_grid_from_nearest,
    gtfs_time_to_minutes,
    load_feeds,
    network_distances,
    ptal_band,
    read_feed,
    stop_frequencies,
    window_hours,
)

CRS = "EPSG:27700"


def _write_gtfs_zip(path: Path, shapes: str | None = None) -> None:
    tables = {
        "routes.txt": "route_id,route_short_name,route_long_name,route_type\nR1,10,Test Bus,3\n",
        "trips.txt": (
            "route_id,service_id,trip_id,shape_id\n"
            "R1,S1,T1,SH1\nR1,S1,T2,SH1\nR1,S1,T3,SH1\nR1,S1,T4,SH1\nR1,S2,T5,SH1\n"
        ),
        "stops.txt": "stop_id,stop_name,stop_lat,stop_lon\nA,A Stop,53.4000,-2.9800\nB,B Stop,53.4010,-2.9810\n",
        "stop_times.txt": (
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "T1,08:00:00,08:00:00,A,1\nT1,08:10:00,08:10:00,B,2\n"
            "T2,08:30:00,08:30:00,A,1\nT2,08:40:00,08:40:00,B,2\n"
            "T3,09:00:00,09:00:00,A,1\nT3,,09:10:00,B,2\n"  # blank arrival: departure counts
            "T4,11:00:00,11:00:00,A,1\nT4,11:10:00,11:10:00,B,2\n"
            "T5,08:00:00,08:00:00,A,1\nT5,08:10:00,08:10:00,B,2\n"
        ),
        "calendar.txt": (
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "S1,1,1,1,1,1,0,0,20250101,20251231\nS2,0,0,0,0,0,1,0,20250101,20251231\n"
        ),
        "shapes.txt": shapes
        or (
            "shape_id,shape_pt_lat,shape_pt_lon,shape_pt_sequence\n"
            "SH1,53.4000,-2.9800,1\nSH1,53.4010,-2.9810,2\n"
        ),
    }
    with ZipFile(path, "w") as zf:
        for name, text in tables.items():
            zf.writestr(name, text)


def test_gtfs_times_and_windows():
    assert gtfs_time_to_minutes("25:30:00") == pytest.approx(25 * 60 + 30)
    assert gtfs_time_to_minutes(pd.Series(["08:15:30", "bad"])).iloc[0] == pytest.approx(495.5)
    assert window_hours(("08:15:00", "09:15:00")) == pytest.approx(1)
    assert window_hours(("23:00:00", "01:00:00")) == pytest.approx(2)
    assert window_hours(None) == 24
    with pytest.raises(ValueError):
        window_hours(("8 am", "9 am"))


def test_read_feed_filters_stop_times_while_reading(tmp_path):
    gtfs_zip = tmp_path / "sample.zip"
    _write_gtfs_zip(gtfs_zip)
    assert len(read_feed(gtfs_zip)["stop_times"]) == 10
    window = read_feed(gtfs_zip, time_window=("08:00:00", "10:00:00"))
    assert set(window["stop_times"]["trip_id"]) == {"T1", "T2", "T3", "T5"}
    assert len(window["stop_times"]) == 8  # T3's blank arrival at B falls back to its departure


def test_load_feeds_frequencies_are_per_hour(tmp_path):
    gtfs_zip = tmp_path / "sample.zip"
    _write_gtfs_zip(gtfs_zip)
    routes, stops = load_feeds(
        [gtfs_zip], crs=CRS, time_window=("08:00:00", "10:00:00"), weekday="wednesday"
    )
    assert routes.crs.to_string() == CRS
    assert len(routes) == 1 and routes["trips"].iloc[0] == 3  # T1-T3; T4 is late, T5 Saturdays
    assert routes["freq"].iloc[0] == pytest.approx(1.5)
    stop_a = stops.set_index("stop_id").loc["A"]
    assert stop_a["trips"] == 3 and stop_a["freq"] == pytest.approx(1.5)
    assert set(stops["feed"]) == {"sample"}


def test_broken_shapes_fall_back_to_the_stops(tmp_path):
    gtfs_zip = tmp_path / "broken.zip"
    # a shape near (0, -4), far from the stops in Liverpool
    _write_gtfs_zip(
        gtfs_zip,
        shapes=(
            "shape_id,shape_pt_lat,shape_pt_lon,shape_pt_sequence\n"
            "SH1,0.0004,-4.356,1\nSH1,0.0005,-4.357,2\n"
        ),
    )
    with pytest.warns(UserWarning, match="1 shapes lie away"):
        routes, _ = load_feeds(
            [gtfs_zip], crs=CRS, time_window=("08:00:00", "10:00:00"), weekday="wednesday"
        )
    assert routes["trips"].iloc[0] == 3
    assert routes["length"].iloc[0] == pytest.approx(130, abs=10)  # A to B, about 130 m


def test_shapes_converted_as_metres_are_repaired(tmp_path):
    from pyproj import Transformer

    # degrees taken for UTM 30N metres and "converted" to degrees
    to_metres = Transformer.from_crs("EPSG:4326", "EPSG:32630", always_xy=True)
    rows = []
    for sequence, (lon, lat) in enumerate([(-2.9800, 53.4000), (-2.9810, 53.4010)], start=1):
        x, y = to_metres.transform(lon, lat, direction="INVERSE")
        rows.append(f"SH1,{y:.12f},{x:.12f},{sequence}")
    gtfs_zip = tmp_path / "converted.zip"
    _write_gtfs_zip(
        gtfs_zip, shapes="shape_id,shape_pt_lat,shape_pt_lon,shape_pt_sequence\n" + "\n".join(rows)
    )
    with pytest.warns(UserWarning, match="as if they were EPSG:25830 metres"):
        routes, _ = load_feeds(
            [gtfs_zip], crs=CRS, time_window=("08:00:00", "10:00:00"), weekday="wednesday"
        )
    assert routes["length"].iloc[0] == pytest.approx(130, abs=10)


def test_sources_with_an_api_key(monkeypatch, tmp_path):
    from gtfs_access import SOURCES, fetch

    monkeypatch.delenv("TRANSITLAND_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TRANSITLAND_API_KEY"):
        fetch("uk_rail", tmp_path)
    assert "key_param" not in SOURCES["uk_rail"].record()


def test_stop_frequencies_by_direction():
    stop_times = pd.DataFrame(
        {
            "stop_id": ["A", "A", "A"],
            "route_id": ["R", "R", "R"],
            "route_type": [3, 3, 3],
            "direction_id": ["0", "0", "1"],
            "trip_id": ["t1", "t2", "t3"],
        }
    )
    freq = stop_frequencies(stop_times, hours=0.5).set_index("direction_id")
    assert freq.loc["0", "freq"] == pytest.approx(4) and freq.loc["1", "trips"] == 1


def test_network_distances_cutoff_and_parallel_edges():
    nodes = gpd.GeoDataFrame(
        {"nodeID": [10, 11, 12]}, geometry=[Point(0, 0), Point(100, 0), Point(200, 0)], crs=CRS
    )
    edges = gpd.GeoDataFrame(
        {"u": [10, 10, 11], "v": [11, 11, 12]},
        geometry=[
            LineString([(0, 0), (0, 50), (100, 0)]),  # longer parallel edge
            LineString([(0, 0), (100, 0)]),
            LineString([(100, 0), (200, 0)]),
        ],
        crs=CRS,
    )
    reach = network_distances(nodes, edges, [10], cutoff=150).set_index("target")["distance"]
    assert reach.to_dict() == {10: 0.0, 11: pytest.approx(100)}
    reach = network_distances(nodes, edges, [10, 12], cutoff=1000, targets=[11])
    assert sorted(reach["distance"]) == [pytest.approx(100), pytest.approx(100)]


# PTAL: a straight street with the point at x = 0; 240 m are 3 minutes at 4.8 km/h.
def _street(*xs):
    xs = sorted({0, *xs})
    nodes = gpd.GeoDataFrame(
        {"nodeID": range(len(xs))}, geometry=[Point(x, 0) for x in xs], crs=CRS
    )
    edges = gpd.GeoDataFrame(
        {"u": range(len(xs) - 1), "v": range(1, len(xs))},
        geometry=[LineString([(a, 0), (b, 0)]) for a, b in zip(xs[:-1], xs[1:], strict=True)],
        crs=CRS,
    )
    return nodes, edges


def _stops(rows):
    """rows: (stop_id, x, route_id, route_type, freq[, direction_id])"""
    records = [
        {
            "stop_id": r[0],
            "route_id": r[2],
            "route_type": r[3],
            "freq": r[4],
            "direction_id": r[5] if len(r) > 5 else "0",
            "geometry": Point(r[1], 0),
        }
        for r in rows
    ]
    return gpd.GeoDataFrame(records, geometry="geometry", crs=CRS)


POINT = gpd.GeoDataFrame({"name": ["here"]}, geometry=[Point(0, 0)], crs=CRS)


def test_ptal_single_bus_route_follows_tfl_arithmetic():
    nodes, edges = _street(240)
    out = compute_ptal(nodes, edges, POINT, _stops([("A", 240, "R1", 3, 6)]), diagnostics=True)
    # walk 3, SWT 5, AWT 5 + 2 = 7, TAT 10, EDF 30 / 10 = 3
    assert out["ai"].iloc[0] == pytest.approx(3)
    assert out["ai_bus"].iloc[0] == pytest.approx(3)
    assert out["ptal"].iloc[0] == "1b"
    assert out["walk_bus"].iloc[0] == pytest.approx(3) and out["n_routes_bus"].iloc[0] == 1
    assert out["dominant_mode"].iloc[0] == "bus" and out["share_bus"].iloc[0] == pytest.approx(1)
    assert out["name"].iloc[0] == "here"


def test_ptal_counts_each_route_once_at_its_nearest_stop_and_busiest_direction():
    nodes, edges = _street(240, 480)
    stops = _stops(
        [
            ("A", 240, "R1", 3, 6, "0"),
            ("A2", 240, "R1", 3, 12, "1"),  # the other direction, more frequent
            ("B", 480, "R1", 3, 30, "0"),  # farther stop of the same route and direction
        ]
    )
    # direction 1 is the busiest (12/h): its nearest stop is 3 minutes away; B, a farther stop
    # of direction 0, does not count however frequent
    out = compute_ptal(nodes, edges, POINT, stops)
    assert out["ai"].iloc[0] == pytest.approx(30 / (3 + 0.5 * 60 / 12 + 2))  # EDF 4


def test_ptal_walks_from_the_nearest_street_not_the_nearest_node():
    nodes, edges = _street(1000)  # one street, with nodes only at its ends
    point = gpd.GeoDataFrame(geometry=[Point(480, 30)], crs=CRS)
    stops = _stops([("A", 720, "R1", 3, 6)])
    out = compute_ptal(nodes, edges, point, stops, diagnostics=True)
    # 30 m to the street, 240 m along it: 270 m, 3.375 minutes; SWT 5, AWT 7
    assert out["walk_bus"].iloc[0] == pytest.approx(270 / 80)
    assert out["ai"].iloc[0] == pytest.approx(30 / (270 / 80 + 7))
    # by the nearest nodes, the walk is 481 + 1000 + 280 m, beyond the 640 m of a bus
    assert compute_ptal(nodes, edges, point, stops, snap="node")["ai"].iloc[0] == 0


def test_ptal_sums_modes_and_halves_secondary_routes():
    nodes, edges = _street(240, 480)
    stops = _stops(
        [
            ("A", 240, "R1", 3, 6),
            ("A", 240, "R2", 3, 6),
            ("M", 480, "U1", 1, 12),
        ]
    )
    out = compute_ptal(nodes, edges, POINT, stops)
    metro = 30 / (6 + 2.5 + 0.75)
    assert out["ai_bus"].iloc[0] == pytest.approx(3 + 0.5 * 3)
    assert out["ai_metro"].iloc[0] == pytest.approx(metro)
    assert out["ai"].iloc[0] == pytest.approx(4.5 + metro)
    assert out["dominant_mode"].iloc[0] == "bus"
    # streets one way for cars are walked both ways, by streets or by nodes
    for snap in ("street", "node"):
        one_way = compute_ptal(nodes, edges.assign(oneway=True), POINT, stops, snap=snap)
        both = compute_ptal(nodes, edges, POINT, stops, snap=snap)
        assert both["ai"].iloc[0] > 0
        assert one_way["ai"].iloc[0] == pytest.approx(both["ai"].iloc[0])


def test_ptal_walk_limits_by_mode():
    nodes, edges = _street(700, 900)
    stops = _stops([("A", 700, "R1", 3, 60), ("M", 900, "U1", 1, 12)])
    out = compute_ptal(nodes, edges, POINT, stops)
    assert out["ai_bus"].iloc[0] == 0  # 700 m > 640 m
    assert out["ai_metro"].iloc[0] > 0  # 900 m < 960 m
    # other parameters: longer bus walks
    params = PTALParams(max_walk={"bus": 800, "tram": 640, "metro": 960, "rail": 960})
    assert compute_ptal(nodes, edges, POINT, stops, params)["ai_bus"].iloc[0] > 0


def test_ptal_without_service_is_zero_and_grid_cells_use_centroids():
    nodes, edges = _street(240)
    grid = create_square_grid(nodes, side_length=100, study_area=box(-50, -50, 2000, 50))
    stops = _stops([("A", 240, "R1", 3, 6)])
    out = compute_ptal(nodes, edges, grid, stops)
    assert len(out) == len(grid)
    assert (out["ai"] >= 0).all() and out["ai"].eq(0).any()
    assert set(out.loc[out["ai"].eq(0), "ptal"]) == {"0"}
    assert out["dominant_mode"].isna().any()


def test_ptal_ignores_modes_tfl_leaves_out_and_excluded_routes():
    nodes, edges = _street(240)
    stops = _stops([("F", 240, "B1", 4, 6), ("A", 240, "R1", 3, 6)])
    assert compute_ptal(nodes, edges, POINT, stops)["ai"].iloc[0] == pytest.approx(3)
    assert compute_ptal(nodes, edges, POINT, stops, exclude_routes=["R1"])["ai"].iloc[0] == 0


def test_ptal_bands():
    assert ptal_band(0) == "0"
    assert ptal_band(2.5) == "1a" and ptal_band(2.51) == "1b"
    assert ptal_band(25) == "5" and ptal_band(40.01) == "6b"
    assert ptal_band(pd.Series([0.0, 12.0])).tolist() == ["0", "3"]


def test_fill_grid_from_nearest():
    grid = create_square_grid(
        gpd.GeoDataFrame(geometry=[Point(0, 0)], crs=CRS),
        side_length=10,
        study_area=box(0, 0, 30, 10),
    )
    grid["value"] = [1.0, None, 3.0]
    assert fill_grid_from_nearest(grid, "value")["value"].notna().all()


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
        crs=CRS,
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
        crs=CRS,
    )
    centrality = multiplex_centrality(nodes, edges, approximate_k=2)
    assert "betweenness_time_wt" in centrality.columns
    summary = centrality_summary_by_layer(centrality)
    assert set(summary["layer"]) == {"ped", "bus"}
    resilience = resilience_by_edge_group(nodes, edges, group_column="layer", sample_size=None)
    assert "delta_largest_component_ratio" in resilience.columns
    mode = mode_resilience(nodes, edges, sample_size=None)
    assert list(mode["removed_group"]) == ["bus"]


@pytest.mark.parametrize("approximate_k", [None, 1, 12])
def test_igraph_centrality_matches_networkx(approximate_k):
    pytest.importorskip("igraph")
    from gtfs_access import multiplex_centrality

    graph = nx.connected_watts_strogatz_graph(40, 4, 0.3, seed=1)
    graph.add_edges_from([(100, 101), (101, 102)])  # a second component
    nodes = gpd.GeoDataFrame(
        {"m_nodeID": list(graph.nodes)},
        geometry=[Point(i, 0) for i in range(graph.number_of_nodes())],
        crs=CRS,
    )
    rng = np.random.default_rng(0)
    edges = pd.DataFrame(
        [(u, v, float(rng.integers(1, 5))) for u, v in graph.edges], columns=["u", "v", "time_wt"]
    )
    edges = pd.concat([edges, edges.head(5).assign(time_wt=0.5)])  # parallel edges
    kwargs = {"approximate_k": approximate_k, "random_state": 3}
    expected = multiplex_centrality(nodes, edges, backend="networkx", **kwargs)
    result = multiplex_centrality(nodes, edges, backend="igraph", **kwargs)
    for column in ["betweenness_time_wt", "closeness_time_wt"]:
        np.testing.assert_allclose(result[column], expected[column], atol=1e-12)


@pytest.mark.parametrize("directed", [False, True])
def test_connectivity_summary_path_costs(directed):
    from gtfs_access import connectivity_summary

    graph = nx.gnp_random_graph(30, 0.1, seed=2, directed=directed)
    rng = np.random.default_rng(1)
    for u, v in graph.edges:
        graph[u][v]["time_wt"] = float(rng.integers(1, 9))
    summary = connectivity_summary(graph, sample_size=None)

    costs = [
        lengths[t]
        for s, lengths in nx.all_pairs_dijkstra_path_length(graph, weight="time_wt")
        for t in lengths
        if t != s
    ]
    n = graph.number_of_nodes()
    assert summary["reachable_pairs_fraction"] == pytest.approx(len(costs) / (n * (n - 1)))
    assert summary["mean_shortest_path_cost"] == pytest.approx(np.mean(costs))


def test_igraph_centrality_accepts_zero_costs():
    pytest.importorskip("igraph")
    from gtfs_access import multiplex_centrality

    nodes = gpd.GeoDataFrame({"m_nodeID": [0, 1, 2]}, geometry=[Point(0, 0)] * 3, crs=CRS)
    edges = pd.DataFrame({"u": [0, 1], "v": [1, 2], "time_wt": [0.0, 1.0]})
    result = multiplex_centrality(nodes, edges, backend="igraph")
    assert result["betweenness_time_wt"].tolist() == pytest.approx([0, 1, 0])


def test_centrality_backend_is_checked():
    from gtfs_access import multiplex_centrality

    with pytest.raises(ValueError):
        multiplex_centrality(gpd.GeoDataFrame(), gpd.GeoDataFrame(), backend="graph-tool")


def _multiplex_line():
    """Walk 0-1-2 (10 min each) and a bus 3-4 next to nodes 0 and 2 (5 min ride + 2 wait)."""
    xy = {0: (0, 0), 1: (100, 100), 2: (200, 0), 3: (0, 0), 4: (200, 0)}
    nodes = gpd.GeoDataFrame(
        {
            "m_nodeID": list(xy),
            "layer": ["ped", "ped", "ped", "bus", "bus"],
        },
        geometry=[Point(*xy[i]) for i in xy],
        crs=CRS,
    )
    rows = [
        (0, 1, "ped", 10),
        (1, 2, "ped", 10),
        (0, 3, "inter_layer", 0.5),
        (2, 4, "inter_layer", 0.5),
        (3, 4, "bus", 7),
    ]
    edges = gpd.GeoDataFrame(
        {
            "u": [r[0] for r in rows],
            "v": [r[1] for r in rows],
            "layer": [r[2] for r in rows],
            "time_wt": [r[3] for r in rows],
        },
        geometry=[LineString([xy[r[0]], xy[r[1]]]) for r in rows],
        crs=CRS,
    )
    return nodes, edges


def test_travel_times_take_the_fastest_mode_and_snap_points():
    from gtfs_access import travel_times

    nodes, edges = _multiplex_line()
    times = travel_times(nodes, edges, [0]).set_index("m_nodeID")["time"]
    assert times[2] == pytest.approx(8)  # 0.5 + 7 + 0.5 by bus, not 20 on foot
    assert times[1] == pytest.approx(10)
    # a point goes to its nearest street (never to a stop), then along it: 5 / sqrt(2) m off
    # the street from 1 to 2 (141 m, 10 minutes), 15 / sqrt(2) m from node 2
    from_point = travel_times(nodes, edges, Point(190, 5)).set_index("m_nodeID")["time"]
    to_street = 5 / np.sqrt(2) * 60 / 4800 + 10 * (15 / np.sqrt(2)) / (100 * np.sqrt(2))
    assert from_point[2] == pytest.approx(to_street)
    assert from_point[0] == pytest.approx(8 + to_street)
    assert travel_times(nodes, edges, [0], cutoff=9).set_index("m_nodeID")[
        "time"
    ].isna().tolist() == [False, True, False, False, False]


def test_isochrone_grid_covers_the_walking_nodes():
    from gtfs_access import isochrone_grid

    nodes, edges = _multiplex_line()
    grid = isochrone_grid(nodes, edges, [0], side_length=50, shape="square")
    assert grid["time"].notna().all()
    assert grid["time"].min() == 0 and grid["time"].max() == pytest.approx(10)
    with pytest.raises(ValueError):
        isochrone_grid(nodes, edges, [0], shape="circle")


@pytest.mark.parametrize("use_shapes", [False, True])
def test_trips_cut_by_the_window_join_their_whole_pattern(tmp_path, use_shapes):
    gtfs_zip = tmp_path / "cut.zip"
    tables = {
        "routes.txt": "route_id,route_short_name,route_long_name,route_type\nR1,10,Test Bus,3\n",
        "trips.txt": (
            "route_id,service_id,trip_id,direction_id,shape_id\nR1,S1,T1,0,SH1\nR1,S1,T2,0,SH1\n"
        ),
        "shapes.txt": (
            "shape_id,shape_pt_lat,shape_pt_lon,shape_pt_sequence\n"
            "SH1,53.4000,-2.9800,1\nSH1,53.4010,-2.9810,2\nSH1,53.4020,-2.9820,3\n"
        ),
        "stops.txt": (
            "stop_id,stop_name,stop_lat,stop_lon\n"
            "A,A,53.4000,-2.9800\nB,B,53.4010,-2.9810\nC,C,53.4020,-2.9820\n"
        ),
        "stop_times.txt": (
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "T1,08:00:00,08:00:00,A,1\nT1,08:10:00,08:10:00,B,2\nT1,08:20:00,08:20:00,C,3\n"
            # starts before the window: only B and C are in it
            "T2,07:50:00,07:50:00,A,1\nT2,08:05:00,08:05:00,B,2\nT2,08:15:00,08:15:00,C,3\n"
        ),
        "calendar.txt": (
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "S1,1,1,1,1,1,0,0,20250101,20251231\n"
        ),
    }
    with ZipFile(gtfs_zip, "w") as zf:
        for name, text in tables.items():
            zf.writestr(name, text)
    routes, _ = load_feeds(
        [gtfs_zip],
        crs=CRS,
        time_window=("08:00:00", "10:00:00"),
        weekday="wednesday",
        use_shapes=use_shapes,
    )
    assert len(routes) == 1  # one variant, A-B-C, not a second one B-C
    assert routes["trips"].iloc[0] == 2
    assert routes["duration"].iloc[0] == pytest.approx(20)  # T1's, the whole pattern


def test_overlays_replace_permanent_rail_schedules():
    from gtfs_access.gtfs import _drop_superseded_schedules

    trips = pd.DataFrame(
        {
            "trip_id": [
                "NG30347260518261212P",  # permanent, replaced this week by the overlay below
                "NG30347261207261211O",
                "NG30348260518261212P",  # permanent, no overlay
            ]
        }
    )
    with pytest.warns(UserWarning, match="1 permanent rail schedules"):
        kept = _drop_superseded_schedules(trips)
    assert kept["trip_id"].tolist() == ["NG30347261207261211O", "NG30348260518261212P"]
    other = pd.DataFrame({"trip_id": ["T1", "NG30347261207261211O"]})
    assert len(_drop_superseded_schedules(other)) == 2  # not a CIF feed: unchanged


def test_common_service_date_skips_holidays_and_gaps(tmp_path):
    from gtfs_access import common_service_date

    def feed(name, start, end, removed=()):
        path = tmp_path / name
        path.mkdir()
        (path / "calendar.txt").write_text(
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            f"S1,1,1,1,1,1,0,0,{start},{end}\nS2,1,1,1,1,1,0,0,{start},{end}\n"
        )
        rows = "".join(f"S1,{date},2\n" for date in removed)
        (path / "calendar_dates.txt").write_text("service_id,date,exception_type\n" + rows)
        return path

    # buses from 1 to 31 December, without one service on the 9th (a holiday timetable);
    # trains from 5 to 20 December
    buses = feed("buses", "20261201", "20261231", removed=["20261209"])
    trains = feed("trains", "20261205", "20261220")
    date = common_service_date([buses, trains], "wednesday", start=dt.date(2026, 12, 1))
    assert date == dt.date(2026, 12, 16)  # the 2nd is before the trains, the 9th a holiday
    with pytest.raises(ValueError, match="No wednesday"):
        common_service_date([buses, trains], "wednesday", start=dt.date(2026, 12, 21))


def test_route_frequency_counts_trips_past_its_stops(tmp_path):
    # a trip every 30 minutes, 45 minutes from A to C: three trips touch the 08:00-09:00
    # window, but only two pass each stop within it
    feed = tmp_path / "long"
    feed.mkdir()
    (feed / "routes.txt").write_text("route_id,route_type\nR1,3\n")
    (feed / "trips.txt").write_text("route_id,service_id,trip_id\nR1,S1,T1\nR1,S1,T2\nR1,S1,T3\n")
    (feed / "stops.txt").write_text(
        "stop_id,stop_name,stop_lat,stop_lon\nA,A,53.40,-2.98\nB,B,53.41,-2.98\nC,C,53.42,-2.98\n"
    )
    rows = []
    for trip, start in [("T1", 7 * 60 + 40), ("T2", 8 * 60 + 10), ("T3", 8 * 60 + 40)]:
        for sequence, (stop, offset) in enumerate([("A", 0), ("B", 25), ("C", 45)], 1):
            minutes = start + offset
            time = f"{minutes // 60:02d}:{minutes % 60:02d}:00"
            rows.append(f"{trip},{time},{time},{stop},{sequence}\n")
    (feed / "stop_times.txt").write_text(
        "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n" + "".join(rows)
    )
    (feed / "calendar.txt").write_text(
        "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
        "S1,1,1,1,1,1,1,1,20250101,20251231\n"
    )
    routes, _ = load_feeds([feed], crs=CRS, time_window=("08:00:00", "09:00:00"))
    assert len(routes) == 1 and routes["trips"].iloc[0] == 3
    assert routes["freq"].iloc[0] == pytest.approx(2)


def test_network_distances_on_local_subgraphs_match_the_whole_graph(monkeypatch):
    import gtfs_access.network as network

    rng = np.random.default_rng(0)
    side = 30  # a 30 x 30 grid of streets 50 m apart, with some diagonals and gaps
    xy = [(i * 50.0, j * 50.0) for i in range(side) for j in range(side)]
    nodes = gpd.GeoDataFrame(
        {"nodeID": range(len(xy))}, geometry=[Point(x, y) for x, y in xy], crs=CRS
    )
    links = []
    for i in range(side):
        for j in range(side):
            here = i * side + j
            if i + 1 < side and rng.random() > 0.1:
                links.append((here, here + side))
            if j + 1 < side and rng.random() > 0.1:
                links.append((here, here + 1))
            if i + 1 < side and j + 1 < side and rng.random() > 0.8:
                links.append((here, here + side + 1))
    edges = gpd.GeoDataFrame(
        {"u": [a for a, _ in links], "v": [b for _, b in links]},
        geometry=[LineString([xy[a], xy[b]]) for a, b in links],
        crs=CRS,
    )
    sources = rng.choice(len(xy), 60, replace=False)
    targets = rng.choice(len(xy), 300, replace=False)
    whole = network_distances(nodes, edges, sources, cutoff=180, targets=targets)
    monkeypatch.setattr(network, "_LOCAL_FROM", 0)
    local = network_distances(nodes, edges, sources, cutoff=180, targets=targets)
    key = ["source", "target"]
    pd.testing.assert_frame_equal(
        whole.sort_values(key).reset_index(drop=True), local.sort_values(key).reset_index(drop=True)
    )
    assert len(whole) > 100
    # and without targets, every node within reach
    everything = network_distances(nodes, edges, sources, cutoff=180)
    monkeypatch.setattr(network, "_LOCAL_FROM", 10**9)
    pd.testing.assert_frame_equal(
        everything.sort_values(key).reset_index(drop=True),
        network_distances(nodes, edges, sources, cutoff=180)
        .sort_values(key)
        .reset_index(drop=True),
    )
