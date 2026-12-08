"""Tests for frequencies.txt, blank times, circular and one-way routes, hexagon maps and more."""

from __future__ import annotations

import datetime as dt
import io
import urllib.error

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point

import gtfs_access as ga
from gtfs_access.plot import _raster

CRS = "EPSG:32632"
CALENDAR = (
    "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
    "S,1,1,1,1,1,1,1,20260101,20261231\n"
)


def _feed(folder, stop_times: str, extra: dict[str, str] | None = None, stops: str | None = None):
    tables = {
        "routes.txt": "route_id,route_type\nM,1\n",
        "trips.txt": "route_id,service_id,trip_id,direction_id\nM,S,T,0\n",
        "stops.txt": stops
        or "stop_id,stop_name,stop_lat,stop_lon\nA,A,45.46,9.18\nB,B,45.47,9.18\nC,C,45.48,9.18\n",
        "stop_times.txt": "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
        + stop_times,
        "calendar.txt": CALENDAR,
        **(extra or {}),
    }
    folder.mkdir(exist_ok=True)
    for name, text in tables.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def test_frequencies_are_expanded_into_trips(tmp_path):
    # a template trip at 05:00, run every 5 minutes from 07:00 to 10:00
    path = _feed(
        tmp_path / "freq",
        "T,05:00:00,05:00:00,A,1\nT,05:04:00,05:04:00,B,2\nT,05:10:00,05:10:00,C,3\n",
        {"frequencies.txt": "trip_id,start_time,end_time,headway_secs\nT,07:00:00,10:00:00,300\n"},
    )
    feed = ga.read_feed(path)
    assert len(feed["trips"]) == 36 and feed["frequencies"].empty
    first = feed["stop_times"].loc[feed["stop_times"]["trip_id"].eq("T#07:00:00")]
    assert first["arrival_time"].tolist() == ["07:00:00", "07:04:00", "07:10:00"]
    # the template is outside the window, its copies inside
    _, stops = ga.load_feeds([path], crs=CRS, time_window=("08:00:00", "09:00:00"))
    assert stops.set_index("stop_id").loc["A", "freq"] == pytest.approx(12)


def test_blank_times_are_interpolated(tmp_path):
    path = _feed(
        tmp_path / "blank",
        "T,08:00:00,08:00:00,A,1\nT,,,B,2\nT,08:10:00,08:10:00,C,3\n",
    )
    feed = ga.read_feed(path, time_window=("08:00:00", "09:00:00"))
    times = feed["stop_times"].set_index("stop_id")["arrival_time"]
    assert times["B"] == "08:05:00"
    stop_times = pd.DataFrame(
        {
            "trip_id": ["T"] * 4,
            "stop_sequence": [1, 2, 3, 4],
            "stop_id": list("ABCD"),
            "arrival_time": ["08:00:00", "", "", "08:09:00"],
            "departure_time": ["08:00:00", None, None, "08:09:00"],
            "shape_dist_traveled": [0, 100, 700, 900],
        }
    )
    filled = ga.interpolate_stop_times(stop_times)
    assert filled["arrival_time"].tolist() == ["08:00:00", "08:01:00", "08:07:00", "08:09:00"]


def test_minutes_to_gtfs_time():
    assert ga.minutes_to_gtfs_time(25 * 60 + 10.5) == "25:10:30"
    assert ga.minutes_to_gtfs_time(pd.Series([0.0, np.nan])).tolist()[0] == "00:00:00"


def test_common_service_date_for_past_and_disjoint_feeds():
    def calendar(start, end):
        return {
            "calendar": pd.DataFrame(
                {
                    "service_id": ["S"],
                    **{day: [1] for day in ga.gtfs.WEEKDAYS},
                    "start_date": [start],
                    "end_date": [end],
                }
            ),
            "calendar_dates": pd.DataFrame(),
        }

    old = calendar("20150105", "20150301")
    assert ga.common_service_date([old]) == dt.date(2015, 1, 7)
    with pytest.raises(ValueError, match="do not overlap"):
        ga.common_service_date([old, calendar("20160101", "20160301")])


def test_stops_without_names(tmp_path):
    path = _feed(
        tmp_path / "noname",
        "T,08:00:00,08:00:00,A,1\nT,08:10:00,08:10:00,B,2\n",
        stops="stop_id,stop_lat,stop_lon\nA,45.46,9.18\nB,45.47,9.18\n",
    )
    routes, stops = ga.load_feeds([path], crs=CRS, time_window=("08:00:00", "09:00:00"))
    assert len(routes) == 1 and stops["stop_name"].tolist() == ["A", "B"]


def test_circular_route_keeps_its_last_segment():
    ring = LineString([(0, 0), (1000, 0), (1000, 1000), (0, 1000), (0, 0)])
    routes = gpd.GeoDataFrame(
        {"route_id": ["C"], "route_type": [3], "freq": [6.0], "duration": [40.0]},
        geometry=[ring],
        crs=CRS,
    )
    stops = gpd.GeoDataFrame(
        {"stop_id": list("ABCD"), "route_id": "C"},
        geometry=[Point(0, 0), Point(1000, 0), Point(1000, 1000), Point(0, 1000)],
        crs=CRS,
    )
    segments = ga.split_routes_at_stops(routes, stops)
    assert list(zip(segments["from_stop"], segments["to_stop"], strict=True))[-1] == ("D", "A")
    assert segments["length"].sum() == pytest.approx(4000)
    assert segments["time"].sum() == pytest.approx(40)


def _one_way_bus():
    line = LineString([(0, 0), (1000, 0)])
    routes = gpd.GeoDataFrame(
        {
            "route_id": ["R"],
            "direction_id": ["0"],
            "route_type": [3],
            "freq": [6.0],
            "duration": [4.0],
        },
        geometry=[line],
        crs=CRS,
    )
    stops = gpd.GeoDataFrame(
        {"stop_id": ["a", "b"], "route_id": "R", "direction_id": "0"},
        geometry=[Point(0, 0), Point(1000, 0)],
        crs=CRS,
    )
    nodes = gpd.GeoDataFrame({"nodeID": [0, 1]}, geometry=[Point(0, 5), Point(1000, 5)], crs=CRS)
    edges = gpd.GeoDataFrame(
        {"u": [0], "v": [1]}, geometry=[LineString([(0, 5), (1000, 5)])], crs=CRS
    )
    return ga.build_multiplex(nodes, edges, routes, stops_gdf=stops)


def test_rides_run_one_way():
    nodes, edges = _one_way_bus()
    walk = 1000 * 60 / 4800
    forward = ga.travel_times(nodes, edges, [0]).set_index("m_nodeID")["time"]
    back = ga.travel_times(nodes, edges, [1]).set_index("m_nodeID")["time"]
    assert forward[1] < walk  # by bus
    assert back[0] == pytest.approx(walk)  # on foot: the bus does not go back
    to_b = ga.travel_times(nodes, edges, [1], to_origins=True).set_index("m_nodeID")["time"]
    assert to_b[0] == pytest.approx(forward[1])


def test_centrality_on_a_directed_multiplex():
    nodes, edges = _one_way_bus()
    graph = ga.multiplex_to_graph(nodes, edges)
    assert graph.is_directed()
    networkx = ga.multiplex_centrality(nodes, edges, backend="networkx")
    pytest.importorskip("igraph")
    igraph = ga.multiplex_centrality(nodes, edges, backend="igraph")
    for column in ("betweenness_time_wt", "closeness_time_wt"):
        assert igraph[column].to_numpy() == pytest.approx(networkx[column].to_numpy())


def test_resilience_samples_the_walking_layer():
    nodes, edges = _one_way_bus()
    table = ga.mode_resilience(nodes, edges, sample_size=None)
    assert table["baseline_mean_shortest_path_cost"].iloc[0] < 1000 * 60 / 4800
    assert (
        table["mean_shortest_path_cost"].iloc[0] > table["baseline_mean_shortest_path_cost"].iloc[0]
    )


def test_rides_without_time_take_their_layer_speed():
    edges = gpd.GeoDataFrame(
        {"u": [0, 1], "v": [1, 2], "layer": ["bus", "bus"], "time": [2.0, np.nan]},
        geometry=[LineString([(0, 0), (500, 0)]), LineString([(500, 0), (1500, 0)])],
        crs=CRS,
    )
    nodes = gpd.GeoDataFrame({"m_nodeID": [0, 1, 2]}, geometry=[Point(0, 0)] * 3, crs=CRS)
    assert ga.add_waiting_times(nodes, edges)["time"].tolist() == pytest.approx([2, 4])


def test_hexagons_rasterise_without_gaps():
    points = gpd.GeoDataFrame(
        geometry=[Point(x, y) for x in range(0, 2000, 20) for y in range(0, 2000, 20)], crs=CRS
    )
    points["time"] = 1.0
    hexes = ga.assign_values_to_grid_cells(ga.create_hex_grid(points, 100), points, "time")
    xs, ys, values, covered, step = _raster(hexes, "time", None)
    inner = covered[4:-4, 4:-4]
    assert inner.all() and np.allclose(values[4:-4, 4:-4], 1.0)
    assert xs[-1] - xs[0] == pytest.approx(hexes.total_bounds[2] - hexes.total_bounds[0], rel=0.05)
    fig, _ = ga.plot_isochrones(hexes)
    assert fig is not None


def test_route_stop_graph_across_midnight(tmp_path):
    path = _feed(
        tmp_path / "night",
        "T,24:20:00,24:20:00,A,1\nT,24:30:00,24:30:00,B,2\n",
    )
    supply = ga.build_route_stop_graph(
        path, CRS, date=dt.date(2026, 12, 9), window=("23:30:00", "01:00:00")
    )
    assert len(supply.rides) == 1
    assert supply.rides["time"].iloc[0] == pytest.approx(10)
    assert supply.stops.set_index("stop_id").loc["A", "dep_per_hour"] == pytest.approx(1 / 1.5)


def test_fetch_retries_and_leaves_no_partial_file(tmp_path, monkeypatch):
    from gtfs_access import sources

    calls = []

    def urlopen(request, timeout):
        calls.append(request.full_url)
        if len(calls) == 1:
            raise urllib.error.URLError("busy")
        return io.BytesIO(b"data")

    monkeypatch.setattr(sources.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(sources.time, "sleep", lambda seconds: None)
    source = ga.DataSource(
        key="test",
        title="t",
        publisher="p",
        page="",
        licence="l",
        licence_url="",
        attribution="a",
        filename="test.bin",
        url="https://example.org/test.bin",
    )
    path = ga.fetch(source, tmp_path)
    assert path.read_bytes() == b"data" and len(calls) == 2
    assert not list(tmp_path.glob("*.part"))


def test_route_serving_a_stop_twice_keeps_every_call():
    # out along y = 0 and back along y = 20; the stops between the two carriageways
    line = LineString([(0, 0), (1000, 0), (1000, 20), (0, 20)])
    routes = gpd.GeoDataFrame(
        {"route_id": ["L"], "route_type": [3], "duration": [20.0], "pattern": ["A|B|C|B|A"]},
        geometry=[line],
        crs=CRS,
    )
    stops = gpd.GeoDataFrame(
        {"stop_id": ["A", "B", "C"], "route_id": "L"},
        geometry=[Point(0, 10), Point(500, 10), Point(1000, 10)],
        crs=CRS,
    )
    segments = ga.split_routes_at_stops(routes, stops)
    calls = list(zip(segments["from_stop"], segments["to_stop"], strict=True))
    assert calls == [("A", "B"), ("B", "C"), ("C", "B"), ("B", "A")]
    assert segments["length"].sum() == pytest.approx(line.length, abs=1)
    # without the pattern, B is placed once: A-B, B-C and, as the line ends at its start, C-A
    assert len(ga.split_routes_at_stops(routes.drop(columns="pattern"), stops)) == 3


def test_load_feeds_gives_the_pattern_of_each_route(tmp_path):
    path = _feed(
        tmp_path / "pattern",
        "T,08:00:00,08:00:00,A,1\nT,08:05:00,08:05:00,B,2\nT,08:10:00,08:10:00,C,3\n",
    )
    routes, _ = ga.load_feeds([path], crs=CRS, time_window=("08:00:00", "09:00:00"))
    assert routes["pattern"].tolist() == ["A|B|C"]
