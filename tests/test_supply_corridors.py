from __future__ import annotations

import datetime as dt
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import LineString, Point

from gtfs_access import (
    basic_route_type,
    build_route_stop_graph,
    busiest_service_date,
    desire_lines,
    read_feed,
    route_frequency_on,
    route_type_to_mode,
    segment_transects,
    services_on_date,
)


def _write_feed(folder: Path) -> Path:
    tables = {
        "routes.txt": "route_id,route_type\nT,900\nB,3\n",
        "trips.txt": (
            "route_id,service_id,trip_id,direction_id\n"
            "T,WK,t1,0\nT,WK,t2,0\nT,WK,t3,1\nB,WK,b1,0\nB,SAT,b2,0\n"
        ),
        "stops.txt": (
            "stop_id,stop_name,stop_lat,stop_lon\n"
            "A,Alpha,45.000,7.000\nB,Beta,45.000,7.010\nC,Gamma,45.000,7.020\n"
        ),
        "stop_times.txt": (
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "t1,08:00:00,08:00:00,A,1\nt1,08:05:00,08:05:00,B,2\nt1,08:10:00,08:10:00,C,3\n"
            "t2,08:30:00,08:30:00,A,1\nt2,08:35:00,08:35:00,B,2\nt2,08:40:00,08:40:00,C,3\n"
            "t3,08:15:00,08:15:00,C,1\nt3,08:20:00,08:20:00,B,2\n"
            "b1,08:00:00,08:00:00,B,1\nb1,08:04:00,08:04:00,C,2\n"
            "b2,08:00:00,08:00:00,B,1\nb2,08:04:00,08:04:00,C,2\n"
        ),
        "calendar.txt": (
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "WK,1,1,1,1,1,0,0,20250101,20251231\nSAT,0,0,0,0,0,1,0,20250101,20251231\n"
        ),
        "calendar_dates.txt": "service_id,date,exception_type\nWK,20250108,2\nSAT,20250108,1\n",
    }
    for name, text in tables.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def test_extended_route_types():
    assert basic_route_type(900) == 0
    assert basic_route_type(700) == 3
    assert basic_route_type(3) == 3
    assert basic_route_type(5000) is None
    assert route_type_to_mode(401) == "metro"
    assert route_type_to_mode(5000) == "route_5000"


def test_services_on_date_applies_exceptions(tmp_path):
    feed = read_feed(_write_feed(tmp_path))
    assert services_on_date(feed, dt.date(2025, 1, 15)) == {"WK"}
    # 8 January: weekday service removed, Saturday service added
    assert services_on_date(feed, dt.date(2025, 1, 8)) == {"SAT"}
    assert services_on_date(feed, dt.date(2025, 1, 11)) == {"SAT"}
    # the Wednesday of the exception has fewer services than the others, but ties go to the first
    assert busiest_service_date(feed, "wednesday").weekday() == 2


def test_route_stop_graph(tmp_path):
    feed = read_feed(_write_feed(tmp_path))
    supply = build_route_stop_graph(
        feed, "EPSG:3003", date=dt.date(2025, 1, 15), window=("08:00:00", "09:00:00")
    )
    rs = supply.route_stops.set_index(["route_id", "direction_id", "stop_id"])
    assert rs.loc[("T", "0", "A"), "departures"] == 2
    assert rs.loc[("T", "0", "A"), "headway"] == pytest.approx(30)
    assert rs.loc[("T", "0", "A"), "mode"] == "tram"
    assert ("T", "0", "C") in rs.index  # terminus node, target of the last ride
    assert len(supply.rides) == 4  # T0: A-B, B-C; T1: C-B; B0: B-C
    ab = supply.rides.merge(supply.route_stops, left_on="from_rs", right_on="rs")
    assert ab.loc[ab["stop_id"].eq("A"), "time"].iloc[0] == pytest.approx(5)
    stops = supply.stops.set_index("stop_id")
    assert stops.loc["B", "mode"] == "tram"  # tram ranks above bus
    # T0 x2 and B x1; T1 ends at B, where nobody boards it
    assert stops.loc["B", "dep_per_hour"] == pytest.approx(3)
    assert rs.loc[("T", "1", "B"), "departures"] == 0
    assert str(supply.stops.crs) == "EPSG:3003"
    assert supply.route_stops.crs == supply.rides.crs == supply.stops.crs
    assert supply.rides.geometry.length.gt(0).all()  # straight lines between the two stops


def test_route_frequency_on_segments():
    crs = "EPSG:3003"
    edges = gpd.GeoDataFrame(
        {"edgeID": [1, 2]},
        geometry=[LineString([(0, 0), (100, 0)]), LineString([(100, 0), (100, 100)])],
        crs=crs,
    )
    routes = gpd.GeoDataFrame(
        {
            "route_id": ["L1", "L1", "L2"],
            "direction_id": ["0", "1", "0"],
            "freq": [6, 4, 2],
            "route_type": [3, 3, 0],
        },
        geometry=[
            LineString([(0, 5), (100, 5)]),
            LineString([(100, -5), (0, -5)]),
            LineString([(100, 0), (100, 100)]),  # touches edge 1 only at its end node
        ],
        crs=crs,
    )
    whole = route_frequency_on(edges, routes)
    # on the whole segment, L1 (drawn 5 m off the centreline) is missed and L2 is counted
    # through the shared end node: the transect fixes both
    assert whole.loc[0, "freq"] == 2
    out = route_frequency_on(
        edges, routes, direction_column="direction_id", group_column="route_type", transect=10
    )
    assert out.loc[0, "freq"] == pytest.approx(5)  # (6 + 4) / 2 directions
    assert out.loc[1, "freq"] == pytest.approx(2)
    assert out.loc[0, "freq_0"] == 0 and out.loc[0, "freq_3"] == pytest.approx(5)
    assert segment_transects(edges, 10).iloc[0].length == pytest.approx(20)


def test_desire_lines():
    stops = gpd.GeoDataFrame(
        {"stop_id": ["A", "B"]}, geometry=[Point(0, 0), Point(10, 0)], crs="EPSG:3003"
    )
    od = pd.DataFrame(
        {
            "origin": ["A", "A", "B", "A", "X"],
            "destination": ["B", "B", "A", "A", "A"],
            "trips": [3, 5, 2, 9, 1],
        }
    )
    directed = desire_lines(od, stops)
    assert sorted(directed["trips"]) == [2, 8]
    undirected = desire_lines(od, stops, directed=False)
    assert undirected["trips"].tolist() == [10]
    assert undirected.geometry.iloc[0].length == pytest.approx(10)


def test_multiplex_links_stops_only_within_max_distance():
    from gtfs_access import build_multiplex

    crs = "EPSG:3003"
    ped_nodes = gpd.GeoDataFrame(
        {"nodeID": [0, 1, 2]}, geometry=[Point(0, 0), Point(100, 0), Point(200, 0)], crs=crs
    )
    ped_edges = gpd.GeoDataFrame(
        {"edgeID": [0, 1], "u": [0, 1], "v": [1, 2]},
        geometry=[LineString([(0, 0), (100, 0)]), LineString([(100, 0), (200, 0)])],
        crs=crs,
    )
    # a bus line with stops 10 m, 30 m and 300 m from the nearest pedestrian node
    routes = gpd.GeoDataFrame(
        {"route_id": ["L1"], "route_type": [3], "freq": [6.0]},
        geometry=[LineString([(0, 10), (100, 30), (200, 300)])],
        crs=crs,
    )
    with pytest.warns(UserWarning, match="1 of 3 'bus' nodes"):
        nodes, edges = build_multiplex(ped_nodes, ped_edges, routes)
    links = edges[edges["layer"] == "inter_layer"].sort_values("length")
    assert links["length"].tolist() == pytest.approx([10, 30])
    ped_ids = nodes.loc[nodes["layer"] == "ped"].set_index("nodeID")["m_nodeID"]
    assert links["u"].tolist() == [ped_ids[0], ped_ids[1]]
    assert links["time"].iloc[0] == pytest.approx(10 * 60 / 4800)

    _, edges_all = build_multiplex(ped_nodes, ped_edges, routes, max_link_distance=None)
    assert (edges_all["layer"] == "inter_layer").sum() == 3
    with pytest.raises(ValueError):
        build_multiplex(ped_nodes, ped_edges, routes, max_link_distance=0)


def _bus_line_and_street():
    """A street 0-1-2-3 along y = 0 (100 m edges) and bus L1 above it, with stops at x 0 and 300."""
    crs = "EPSG:3003"
    ped_nodes = gpd.GeoDataFrame(
        {"nodeID": [0, 1, 2, 3]}, geometry=[Point(x, 0) for x in (0, 100, 200, 300)], crs=crs
    )
    ped_edges = gpd.GeoDataFrame(
        {"u": [0, 1, 2], "v": [1, 2, 3]},
        geometry=[LineString([(x, 0), (x + 100, 0)]) for x in (0, 100, 200)],
        crs=crs,
    )
    # the shape has vertices every 50 m; the bus stops only at its two ends
    routes = gpd.GeoDataFrame(
        {
            "route_id": ["L1", "L1"],
            "direction_id": ["0", "1"],
            "route_type": [3, 3],
            "freq": [6.0, 3.0],
            "duration": [3.0, 3.0],
        },
        geometry=[
            LineString([(x, 10) for x in range(0, 301, 50)]),
            LineString([(x, 10) for x in range(300, -1, -50)]),
        ],
        crs=crs,
    )
    stops = gpd.GeoDataFrame(
        {
            "stop_id": ["A", "B", "A", "B", "C"],
            "route_id": ["L1", "L1", "L1", "L1", "L1"],
            "direction_id": [0, 0, 1, 1, 0],
            "freq": [6.0, 6.0, 3.0, 3.0, 6.0],
        },
        geometry=[Point(0, 15), Point(300, 15), Point(0, 15), Point(300, 15), Point(150, 200)],
        crs=crs,
    )
    return ped_nodes, ped_edges, routes, stops


def test_split_routes_at_stops():
    from gtfs_access import split_routes_at_stops

    _, _, routes, stops = _bus_line_and_street()
    segments = split_routes_at_stops(routes, stops)
    # one segment per direction, A-B and B-A; C is 190 m from the line
    assert segments[["from_stop", "to_stop"]].values.tolist() == [["A", "B"], ["B", "A"]]
    assert segments["length"].tolist() == pytest.approx([300, 300])
    assert segments["time"].tolist() == pytest.approx([3, 3])
    # without stops, one segment per pair of vertices
    assert len(split_routes_at_stops(routes)) == 12
    # GTFS times are in minutes: a trip of 0 minutes takes half of one
    instant = split_routes_at_stops(routes.assign(duration=0.0), stops)
    assert instant["time"].tolist() == pytest.approx([0.5, 0.5])


def test_multiplex_waits_once_per_ride():
    from gtfs_access import build_multiplex, travel_times

    ped_nodes, ped_edges, routes, stops = _bus_line_and_street()
    nodes, edges = build_multiplex(
        ped_nodes, ped_edges, routes.iloc[:1], stops_gdf=stops, walking_speed=600
    )
    # the bus layer has the two stops only, boarding and alighting there
    assert (nodes["layer"] == "bus").sum() == 2
    links = edges.loc[edges["layer"] == "inter_layer"]
    assert links["waitTime"].tolist() == pytest.approx([2.5, 2.5])  # half of 0.5 * 60 / 6 each
    assert edges.loc[edges["layer"] == "bus", "waitTime"].tolist() == [0]

    ped = nodes.loc[nodes["layer"] == "ped"].set_index("nodeID")["m_nodeID"]
    times = travel_times(nodes, edges, [ped[0]]).set_index("m_nodeID")["time"]
    # walk 10 m to the stop (1 min), wait 5 (half on each link), ride 3, walk 10 m: 10 min,
    # against 30 min on foot
    assert times[ped[3]] == pytest.approx(1 + 2.5 + 3 + 2.5 + 1)


def test_multiplex_route_change_waits_again():
    from gtfs_access import build_multiplex

    ped_nodes, ped_edges, routes, stops = _bus_line_and_street()
    nodes, edges = build_multiplex(ped_nodes, ped_edges, routes, stops_gdf=stops)
    # each direction has its own stop nodes, linked to the street, so changing waits again
    bus = nodes.loc[nodes["layer"] == "bus"]
    assert len(bus) == 4
    assert sorted(bus["stop_id"]) == ["A", "A", "B", "B"]
    links = edges.loc[edges["layer"] == "inter_layer"]
    assert sorted(links["waitTime"]) == pytest.approx([2.5, 2.5, 5, 5])


def test_split_routes_matches_stops_without_direction():
    from gtfs_access import split_routes_at_stops

    _, _, routes, stops = _bus_line_and_street()
    # feeds without direction_id, combined with feeds that have it, leave it missing
    routes = routes.iloc[:1].assign(direction_id=[None])
    stops = stops.assign(direction_id=pd.array([pd.NA] * len(stops), dtype="Int64"))
    segments = split_routes_at_stops(routes, stops.iloc[:2])
    assert segments[["from_stop", "to_stop"]].values.tolist() == [["A", "B"]]
