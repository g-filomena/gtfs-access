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


@pytest.mark.parametrize("chunk_rows", [1_000_000, 1])
def test_blank_times_at_the_edges_of_a_window_are_interpolated(tmp_path, monkeypatch, chunk_rows):
    # the blanks at 08:00 and 08:10 lie between a timed stop before the window and one in it
    monkeypatch.setattr(ga.gtfs, "_CHUNK_ROWS", chunk_rows)
    stops = "stop_id,stop_name,stop_lat,stop_lon\n" + "".join(
        f"S{i},S{i},45.4{i},9.18\n" for i in range(6)
    )
    rows = ["07:50:00", "", "", "08:20:00", "", "08:40:00"]
    path = _feed(
        tmp_path / "edges",
        "".join(f"T,{time},{time},S{i},{i + 1}\n" for i, time in enumerate(rows)),
        stops=stops,
    )
    feed = ga.read_feed(path, time_window=("08:00:00", "09:00:00"))
    times = feed["stop_times"].set_index("stop_id")["arrival_time"].to_dict()
    assert times == {
        "S1": "08:00:00",
        "S2": "08:10:00",
        "S3": "08:20:00",
        "S4": "08:30:00",
        "S5": "08:40:00",
    }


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
    # a feed that ends tomorrow, before the next such weekday: the last one it ran
    today = dt.date.today()
    weekday = (today.weekday() + 3) % 7
    ending = calendar(
        f"{today - dt.timedelta(days=30):%Y%m%d}", f"{today + dt.timedelta(days=1):%Y%m%d}"
    )
    later = calendar(
        f"{today - dt.timedelta(days=10):%Y%m%d}", f"{today + dt.timedelta(days=90):%Y%m%d}"
    )
    assert ga.common_service_date([ending, later], weekday) == today - dt.timedelta(days=4)


def test_common_service_date_when_only_holidays_are_left():
    # ten services a day until yesterday, two from today to the end of the feed in ten days
    today = dt.date.today()

    def feed(reduced):
        rows = [
            (f"S{i}", f"{today + dt.timedelta(days=day):%Y%m%d}", 1)
            for day in range(-30, 11)
            for i in range(10 if day < 0 else reduced)
        ]
        columns = ["service_id", "date", "exception_type"]
        return {"calendar_dates": pd.DataFrame(rows, columns=columns)}

    weekday = (today.weekday() + 3) % 7
    upcoming, last = today + dt.timedelta(days=3), today - dt.timedelta(days=4)
    assert ga.common_service_date([feed(2)], weekday) == last
    assert ga.common_service_date([feed(10), feed(2)], weekday) == last
    assert ga.common_service_date([feed(8)], weekday) == upcoming  # a little less: still good
    assert ga.common_service_date([feed(2)], weekday, start=today) == upcoming  # as asked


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
    # a route in pieces (clipped to an area) is left out, not an error
    from shapely.geometry import MultiLineString

    pieces = MultiLineString([[(0, 0), (1000, 0)], [(1000, 1000), (0, 1000)]])
    both = pd.concat([routes, routes.assign(route_id="P", geometry=[pieces])], ignore_index=True)
    stops = pd.concat([stops, stops.assign(route_id="P")], ignore_index=True)
    assert ga.split_routes_at_stops(both, stops)["route_id"].unique().tolist() == ["C"]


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
    # a walking layer of another name: an error, not a table of NaN
    walk = nodes.assign(layer=nodes["layer"].replace("ped", "walk"))
    with pytest.raises(ValueError, match="no nodes in layer 'ped'"):
        ga.mode_resilience(walk, edges, sample_size=None)
    assert len(ga.mode_resilience(walk, edges, sample_size=None, sample_layer="walk"))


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


def test_route_stop_graph_counts_a_vehicle_that_waits_into_the_window(tmp_path):
    path = _feed(
        tmp_path / "dwell",
        "T,08:14:00,08:16:00,A,1\nT,08:20:00,08:20:00,B,2\n",
    )
    supply = ga.build_route_stop_graph(
        path, CRS, date=dt.date(2026, 12, 9), window=("08:15:00", "09:15:00")
    )
    assert len(supply.rides) == 1  # it arrives at A before 08:15 and leaves after
    assert supply.rides["time"].iloc[0] == pytest.approx(4)
    # a departure left blank: the vehicle leaves at its arrival
    blank = _feed(tmp_path / "blank_dep", "T,08:20:00,,A,1\nT,08:24:00,08:24:00,B,2\n")
    rides = ga.build_route_stop_graph(
        blank, CRS, date=dt.date(2026, 12, 9), window=("08:15:00", "09:15:00")
    ).rides
    assert len(rides) == 1 and rides["time"].iloc[0] == pytest.approx(4)
    # a window of 23 hours across midnight reads the whole day
    day = ga.build_route_stop_graph(
        path, CRS, date=dt.date(2026, 12, 9), window=("06:00:00", "05:00:00")
    )
    assert len(day.rides) == 1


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
    # with no attempts left, a failure is still a failure
    calls.clear()
    monkeypatch.setattr(
        sources.urllib.request,
        "urlopen",
        lambda request, timeout: (_ for _ in ()).throw(urllib.error.URLError("down")),
    )
    with pytest.raises(urllib.error.URLError):
        sources._download(source.url, tmp_path / "other.bin", attempts=0)
    assert not (tmp_path / "other.bin").exists()


def test_fetch_refuses_a_web_page_in_place_of_the_file(tmp_path, monkeypatch):
    # the Bus Open Data Service reports its problems in a page, with HTTP 200
    from gtfs_access import sources

    page = b"\n<!DOCTYPE html>\n<html><title>Problem with the service</title></html>"
    answers = [page, b"PK data", page, page]
    monkeypatch.setattr(
        sources.urllib.request, "urlopen", lambda request, timeout: io.BytesIO(answers.pop(0))
    )
    monkeypatch.setattr(sources.time, "sleep", lambda seconds: None)
    feed = tmp_path / "feed.zip"
    sources._download("https://example.org/feed", feed)
    assert feed.read_bytes() == b"PK data"
    # still a page after the last attempt: an error, and the file already there is kept
    with pytest.raises(urllib.error.URLError, match="web page instead of feed.zip"):
        sources._download("https://example.org/feed", feed, attempts=2)
    assert feed.read_bytes() == b"PK data" and [p.name for p in tmp_path.iterdir()] == ["feed.zip"]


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


def test_trips_of_one_shape_stopping_at_different_stops_keep_all_of_them(tmp_path):
    stops = "stop_id,stop_name,stop_lat,stop_lon\n" + "".join(
        f"{name},{name},{45.46 + 0.01 * i:.2f},9.18\n" for i, name in enumerate("ABCD")
    )
    path = _feed(
        tmp_path / "variants",
        "T1,08:00:00,08:00:00,A,1\nT1,08:05:00,08:05:00,B,2\nT1,08:15:00,08:15:00,D,3\n"
        "T2,08:20:00,08:20:00,A,1\nT2,08:30:00,08:30:00,C,2\nT2,08:35:00,08:35:00,D,3\n",
        {
            "trips.txt": "route_id,service_id,trip_id,direction_id,shape_id\n"
            "M,S,T1,0,SH\nM,S,T2,0,SH\n",
            "shapes.txt": "shape_id,shape_pt_lat,shape_pt_lon,shape_pt_sequence\n"
            "SH,45.455,9.18,1\nSH,45.495,9.18,2\n",
        },
        stops=stops,
    )
    routes, route_stops = ga.load_feeds([path], crs=CRS, time_window=("08:00:00", "09:00:00"))
    assert len(routes) == 1 and pd.isna(routes["pattern"].iloc[0])  # A B D and A C D
    segments = ga.split_routes_at_stops(routes, route_stops)
    assert segments["from_stop"].tolist() == ["A", "B", "C"]
    assert segments["to_stop"].tolist() == ["B", "C", "D"]


def test_osm_features_with_no_match_are_empty_soon(monkeypatch, tmp_path):
    import types

    from gtfs_access import osm

    class Insufficient(Exception):
        pass

    answers = []

    def features_from_polygon(polygon, tags):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    fake = types.SimpleNamespace(
        _errors=types.SimpleNamespace(InsufficientResponseError=Insufficient),
        settings=types.SimpleNamespace(overpass_url=None),
        features_from_polygon=features_from_polygon,
    )
    waits = []
    monkeypatch.setattr(osm, "_osmnx", lambda folder: fake)
    monkeypatch.setattr(osm.time, "sleep", waits.append)
    area = gpd.GeoSeries([Point(9.18, 45.46).buffer(0.01)], crs=4326)
    nothing = Insufficient("No matching features. Check query location, tags, and log.")
    # no match: asked once more of the next server, at once; empty, and not cached
    answers[:] = [nothing, nothing]
    cache = tmp_path / "schools.gpkg"
    with pytest.warns(UserWarning, match="no feature"):
        found = ga.osm_features(area, {"amenity": "nothing"}, CRS, cache=cache)
    assert found.empty and found.crs == CRS and not answers and not waits
    assert not cache.exists()
    answers[:] = [nothing, nothing]
    with pytest.warns(UserWarning, match="no feature"):
        assert ga.osm_features(area, {"amenity": "nothing"}).crs == CRS  # its UTM zone
    # a server out of time answers with none too: the next one finds them
    school = gpd.GeoDataFrame({"amenity": ["school"]}, geometry=[Point(9.18, 45.46)], crs=4326)
    answers[:] = [nothing, school]
    assert len(ga.osm_features(area, {"amenity": "school"}, CRS)) == 1 and not waits
    # an answer that is not JSON is a failure: retried after a wait
    answers[:] = [Insufficient("'overpass' responded: 200 OK <html>"), school]
    with pytest.warns(UserWarning, match="retrying"):
        assert len(ga.osm_features(area, {"amenity": "school"}, CRS)) == 1
    assert waits == [30.0]
    answers[:] = [nothing]
    with pytest.raises(Insufficient):  # at least one attempt, whatever attempts says
        osm._with_retries(fake, lambda: features_from_polygon(None, None), attempts=0)


@pytest.mark.parametrize("chunk_rows", [1_000_000, 1])
def test_blank_times_far_from_the_window_are_not_read(tmp_path, monkeypatch, chunk_rows):
    monkeypatch.setattr(ga.gtfs, "_CHUNK_ROWS", chunk_rows)
    read = {}
    coerce = ga.gtfs._coerce_types

    def spy(feed):
        read["trips"] = sorted(feed["stop_times"]["trip_id"].astype(str).unique())
        return coerce(feed)

    monkeypatch.setattr(ga.gtfs, "_coerce_types", spy)
    rows = {
        "EARLY": ["06:00:00", "", "06:20:00"],  # its blanks at 06:10: not wanted
        "ACROSS": ["07:50:00", "", "08:10:00"],  # its blank at 08:00: in the window
        "NIGHT": ["23:50:00", "", "24:30:00"],  # 00:10, in a window just after midnight
    }
    stop_times = "".join(
        f"{trip},{time},{time},{stop},{i + 1}\n"
        for trip, times in rows.items()
        for i, (stop, time) in enumerate(zip("ABC", times, strict=True))
    )
    trips = "route_id,service_id,trip_id,direction_id\n" + "".join(
        f"M,S,{trip},0\n" for trip in rows
    )
    path = _feed(tmp_path / "far", stop_times, {"trips.txt": trips})
    feed = ga.read_feed(path, time_window=("08:00:00", "09:00:00"))
    assert read["trips"] == ["ACROSS"]
    assert feed["stop_times"]["arrival_time"].tolist() == ["08:00:00", "08:10:00"]
    ga.read_feed(path, time_window=("00:00:00", "00:30:00"))
    assert read["trips"] == ["NIGHT"]
