"""Tests for accessibility to opportunities, equity measures, service profiles, checks and CLI."""

from __future__ import annotations

import datetime as dt

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, box

import gtfs_access as ga

CRS = "EPSG:32632"


def _street():
    """A street of five nodes, 0 to 400 m, walked at 4.8 km/h: 1.25 minutes per 100 m."""
    nodes = gpd.GeoDataFrame(
        {"m_nodeID": range(5), "layer": "ped"},
        geometry=[Point(x, 0) for x in range(0, 500, 100)],
        crs=CRS,
    )
    edges = gpd.GeoDataFrame(
        {"u": range(4), "v": range(1, 5), "time_wt": 1.25},
        geometry=[LineString([(x, 0), (x + 100, 0)]) for x in range(0, 400, 100)],
        crs=CRS,
    )
    return nodes, edges


def test_travel_time_matrix_and_measures():
    nodes, edges = _street()
    origins = gpd.GeoDataFrame({"name": ["o"]}, geometry=[Point(0, 0)], crs=CRS, index=["home"])
    destinations = gpd.GeoDataFrame(
        {"jobs": [10, 20, 40]},
        geometry=[Point(100, 0), Point(300, 0), Point(400, 40)],  # the last 40 m off the street
        crs=CRS,
        index=["a", "b", "c"],
    )
    matrix = ga.travel_time_matrix(nodes, edges, origins, destinations, cutoff=10)
    times = matrix.set_index("destination")["time"]
    assert times["a"] == pytest.approx(1.25)
    assert times["c"] == pytest.approx(5 + 40 * 60 / 4800)

    within = ga.cumulative_opportunities(
        matrix, destinations, opportunities="jobs", thresholds=(2, 4, 10)
    )
    assert within.loc["home"].tolist() == [10, 30, 70]
    counted = ga.cumulative_opportunities(matrix, thresholds=(4,))
    assert counted.loc["home", "within_4"] == 2

    gravity = ga.gravity_accessibility(matrix, destinations, opportunities="jobs", half_life=1.25)
    expected = 10 * 0.5 + 20 * 0.5**3 + 40 * 0.5 ** (times["c"] / 1.25)
    assert gravity["home"] == pytest.approx(expected)

    others = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(5000, 5000)], crs=CRS)
    assert ga.nearest_opportunity(matrix, origins=others.index.append(pd.Index(["home"]))).loc[
        "home"
    ] == pytest.approx(1.25)
    far = ga.cumulative_opportunities(matrix, origins=pd.Index(["home", "elsewhere"]))
    assert far.loc["elsewhere"].eq(0).all()


def test_matrix_on_a_multiplex_follows_the_rides():
    line = LineString([(0, 0), (2000, 0)])
    routes = gpd.GeoDataFrame(
        {"route_id": ["R"], "direction_id": ["0"], "route_type": [3], "freq": [12.0]},
        geometry=[line],
        crs=CRS,
    )
    routes["duration"] = 4.0
    stops = gpd.GeoDataFrame(
        {"stop_id": ["a", "b"], "route_id": "R", "direction_id": "0"},
        geometry=[Point(0, 0), Point(2000, 0)],
        crs=CRS,
    )
    ped_nodes = gpd.GeoDataFrame(
        {"nodeID": [0, 1]}, geometry=[Point(0, 5), Point(2000, 5)], crs=CRS
    )
    ped_edges = gpd.GeoDataFrame(
        {"u": [0], "v": [1]}, geometry=[LineString([(0, 5), (2000, 5)])], crs=CRS
    )
    nodes, edges = ga.build_multiplex(ped_nodes, ped_edges, routes, stops_gdf=stops)
    places = gpd.GeoDataFrame(
        geometry=[Point(0, 5), Point(2000, 5)], crs=CRS, index=["west", "east"]
    )
    matrix = ga.travel_time_matrix(nodes, edges, places, places, cutoff=60)
    times = matrix.set_index(["origin", "destination"])["time"]
    assert times["west", "east"] < 10  # by bus, with the wait
    assert times["east", "west"] == pytest.approx(25)  # on foot


def test_lorenz_gini_palma():
    assert ga.gini([1, 1, 1, 1]) == pytest.approx(0)
    assert ga.gini([0, 0, 0, 1]) == pytest.approx(0.75)
    assert ga.gini([1, 3], weights=[3, 1]) == pytest.approx(ga.gini([1, 1, 1, 3]))
    curve = ga.lorenz_curve([1, 3])
    assert curve["value"].tolist() == pytest.approx([0, 0.25, 1])
    values = np.arange(1, 11)  # top 10%: 10; bottom 40%: 1-4, mean 2.5
    assert ga.palma_ratio(values) == pytest.approx(4)
    assert ga.palma_ratio(values, rank_by=-values) == pytest.approx(1 / 8.5)
    with pytest.raises(ValueError):
        ga.gini([-1, 2])


def test_zonal_summary():
    grid = gpd.GeoDataFrame(
        {"ai": [10.0, 20.0, 30.0], "people": [100, 0, 300]},
        geometry=[box(0, 0, 100, 100), box(100, 0, 200, 100), box(200, 0, 300, 100)],
        crs=CRS,
    )
    zones = gpd.GeoDataFrame(
        {"ward": ["W", "E"]}, geometry=[box(0, 0, 150, 100), box(150, 0, 300, 100)], crs=CRS
    )
    by_area = ga.zonal_summary(grid, zones, "ai", zone_id="ward")
    assert by_area.loc["W", "ai"] == pytest.approx((10 * 1 + 20 * 0.5) / 1.5)
    by_people = ga.zonal_summary(grid, zones, ["ai"], weights="people", zone_id="ward")
    assert by_people.loc["W", "ai"] == pytest.approx(10)
    assert by_people.loc["E", "weight"] == pytest.approx(300)


def _feed(folder):
    tables = {
        "routes.txt": "route_id,route_short_name,route_type\nM1,M1,1\nB9,9,3\nX,X,77\n",
        "trips.txt": "route_id,service_id,trip_id\nM1,S,m1\nM1,S,m2\nB9,S,b1\nX,GHOST,x1\n",
        "stops.txt": "stop_id,stop_name,stop_lat,stop_lon\nA,A,45.46,9.18\nB,B,45.47,9.18\nZ,Z,,\n",
        "stop_times.txt": "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
        "m1,06:50:00,06:50:00,A,1\nm1,07:10:00,07:10:00,B,2\n"
        "m2,08:00:00,08:00:00,A,1\nm2,08:10:00,08:10:00,B,2\n"
        "b1,23:50:00,23:50:00,A,1\nb1,24:20:00,24:20:00,B,2\n"
        "x1,09:00:00,09:00:00,A,1\nx1,08:59:00,08:59:00,B,2\n",
        "calendar.txt": "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,"
        "start_date,end_date\nS,1,1,1,1,1,1,1,20260101,20261231\n",
    }
    folder.mkdir(exist_ok=True)
    for name, text in tables.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def test_service_profile_and_span(tmp_path):
    path = _feed(tmp_path / "feed")
    date = dt.date(2026, 12, 9)
    profile = ga.service_profile(path, date)
    assert profile.loc["06:00", "metro"] == 1 and profile.loc["08:00", "metro"] == 1
    assert profile.loc["23:00", "bus"] == 1 and profile.loc["07:00"].sum() == 0
    running = ga.service_profile(path, date, in_service=True)
    assert running.loc["07:00", "metro"] == 1  # m1 still running at 07:10
    assert running.loc["24:00", "bus"] == 1
    span = ga.service_span(path, date).set_index("route_id")
    assert span.loc["M1", "first"] == "06:50:00" and span.loc["M1", "last"] == "08:10:00"
    assert span.loc["B9", "span"] == pytest.approx(0.5)
    # a day without service: empty profiles, not an error
    for in_service in (False, True):
        assert ga.service_profile(path, dt.date(2030, 1, 2), in_service=in_service).empty


def test_validate_feed(tmp_path):
    path = _feed(tmp_path / "feed")
    issues = ga.validate_feed(path, today=dt.date(2026, 12, 9))
    found = set(issues["issue"])
    assert "stops without coordinates (left out)" in found
    assert "route types of no known mode" in found
    assert "times going back within a trip" in found
    assert "trips of services in no calendar (never run)" in found
    assert issues["severity"].iloc[0] == "error"
    late = ga.validate_feed(path, today=dt.date(2027, 6, 1))
    assert "the feed ended on 2026-12-31" in set(late["issue"])
    # a required column missing is reported, not a KeyError
    feed = ga.read_feed(path)
    for table, column in (("trips", "route_id"), ("stop_times", "stop_sequence")):
        broken = {**feed, table: feed[table].drop(columns=column)}
        assert f"no {column} column" in set(ga.validate_feed(broken)["issue"])


def test_cli_validate_and_profile(tmp_path, capsys):
    from gtfs_access.cli import main

    path = _feed(tmp_path / "feed")
    main(["validate", str(path)])
    assert "times going back" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["validate", str(path), "--strict"])
    main(["profile", str(path), "--date", "2026-12-09", "--span"])
    assert "M1" in capsys.readouterr().out


def test_matrix_places_points_on_their_street():
    nodes, edges = _street()
    # an island: a footpath of two nodes, cut off from the street
    nodes = pd.concat(
        [
            nodes,
            gpd.GeoDataFrame(
                {"m_nodeID": [5, 6], "layer": "ped"},
                geometry=[Point(150, 45), Point(250, 45)],
                crs=CRS,
            ),
        ],
        ignore_index=True,
    )
    edges = pd.concat(
        [
            edges,
            gpd.GeoDataFrame(
                {"u": [5], "v": [6], "time_wt": 1.25},
                geometry=[LineString([(150, 45), (250, 45)])],
                crs=CRS,
            ),
        ],
        ignore_index=True,
    )
    places = gpd.GeoDataFrame(
        geometry=[Point(120, 10), Point(180, -10), Point(300, 0), Point(200, 40)],
        crs=CRS,
        index=["p", "q", "r", "s"],
    )
    times = ga.travel_time_matrix(nodes, edges, places, places, cutoff=10).set_index(
        ["origin", "destination"]
    )["time"]
    minute = 60 / 4800  # per metre
    assert times["p", "q"] == pytest.approx(80 * minute)  # along their street
    assert times["p", "r"] == pytest.approx((10 + 180) * minute)  # not to node 1 and back
    assert times["q", "q"] == 0
    # s is nearer the island, but is placed on the street, 40 m away
    assert times["s", "r"] == pytest.approx((40 + 100) * minute)


def test_matrix_on_a_plain_walking_network():
    nodes, edges = _street()
    nodes = nodes.drop(columns="layer").rename(columns={"m_nodeID": "nodeID"})
    edges = edges.drop(columns="time_wt")  # no minutes: walked at walking_speed
    places = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(300, 20)], crs=CRS, index=["a", "b"])
    matrix = ga.travel_time_matrix(nodes, edges, places, places, node_id="nodeID", layer=None)
    times = matrix.set_index(["origin", "destination"])["time"]
    assert times["a", "b"] == pytest.approx(320 * 60 / 4800)
    # edges without u and v (a shapefile of streets): their ends are the nearest nodes
    bare = ga.travel_time_matrix(
        nodes, edges.drop(columns=["u", "v"]), places, places, node_id="nodeID", layer=None
    )
    assert bare.equals(matrix)
    origin = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs=CRS)
    # one-way streets (for cars, as OSMnx keeps them) are walked both ways
    one_way = edges.assign(oneway=True)
    back = ga.travel_time_matrix(nodes, one_way, places, places, node_id="nodeID", layer=None)
    assert back.equals(matrix)
    from_node = ga.travel_times(nodes, one_way.assign(time_wt=1.25), [4], node_id="nodeID")
    assert from_node.set_index("nodeID")["time"].tolist() == pytest.approx([5, 3.75, 2.5, 1.25, 0])
    walk = ga.travel_times(
        nodes, edges.drop(columns=["u", "v"]), origin, node_id="nodeID", layer=None
    )
    assert len(walk)


def _toy_matrix():
    """Two neighbourhoods and two schools: the busy one reaches only the small school."""
    matrix = pd.DataFrame(
        {
            "origin": ["busy", "quiet", "quiet"],
            "destination": ["small", "small", "large"],
            "time": [10.0, 20.0, 10.0],
        }
    )
    origins = pd.DataFrame({"people": [300, 100]}, index=["busy", "quiet"])
    schools = pd.DataFrame({"places": [100, 100]}, index=["small", "large"])
    return matrix, origins, schools


def test_floating_catchment():
    matrix, origins, schools = _toy_matrix()
    plain = ga.floating_catchment(
        matrix, schools, origins, supply="places", demand="people", threshold=30, balanced=False
    )
    # the small school is shared by 400 people, the large one by 100
    assert plain["busy"] == pytest.approx(100 / 400)
    assert plain["quiet"] == pytest.approx(100 / 400 + 100 / 100)
    balanced = ga.floating_catchment(
        matrix, schools, origins, supply="places", demand="people", threshold=30
    )
    # balanced, the places per person add up to the places
    assert (balanced * origins["people"]).sum() == pytest.approx(200)
    decayed = ga.floating_catchment(
        matrix, schools, origins, supply="places", demand="people", half_life=10
    )
    assert decayed["busy"] < balanced["busy"] or decayed["quiet"] != balanced["quiet"]
    with pytest.raises(ValueError):
        ga.floating_catchment(matrix, schools, origins, supply="places", demand="people")


def test_nth_nearest_opportunity():
    matrix, _, schools = _toy_matrix()
    assert ga.nearest_opportunity(matrix).to_dict() == {"busy": 10.0, "quiet": 10.0}
    second = ga.nearest_opportunity(matrix, n=2)
    assert "busy" not in second and second["quiet"] == 20  # it reaches one school only
    places = ga.nearest_opportunity(matrix, schools, opportunities="places", n=150)
    assert places.name == "nearest_150" and places["quiet"] == 20
