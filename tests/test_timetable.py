"""Timetable routing (RAPTOR) on a straight street with stops A, B and C, 2 km apart."""

from __future__ import annotations

import datetime as dt

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point

import gtfs_access as ga
from gtfs_access.timetable import _fifo_groups

CRS = "EPSG:32632"
X0, Y0 = 500_000, 5_000_000
DATE = dt.date(2026, 12, 9)
STOPS = {"A": 0, "B": 2000, "C": 4000}


def _network():
    xs = np.arange(0, 4001, 100)
    nodes = gpd.GeoDataFrame(
        {"nodeID": np.arange(len(xs))},
        geometry=[Point(X0 + x, Y0) for x in xs],
        crs=CRS,
    )
    edges = gpd.GeoDataFrame(
        {"u": np.arange(len(xs) - 1), "v": np.arange(1, len(xs)), "highway": "footway"},
        geometry=[
            LineString([(X0 + a, Y0), (X0 + b, Y0)]) for a, b in zip(xs[:-1], xs[1:], strict=True)
        ],
        crs=CRS,
    )
    return nodes, edges


def _feed(trips: dict[str, tuple[str, list[tuple[str, str]]]]):
    """``trips``: trip_id -> (route_id, [(stop, time), ...])."""
    points = gpd.GeoSeries([Point(X0 + x, Y0) for x in STOPS.values()], crs=CRS).to_crs(4326)
    stops = pd.DataFrame({"stop_id": list(STOPS), "stop_lat": points.y, "stop_lon": points.x})
    rows = [
        {
            "trip_id": trip,
            "arrival_time": time,
            "departure_time": time,
            "stop_id": stop,
            "stop_sequence": sequence,
        }
        for trip, (_, calls) in trips.items()
        for sequence, (stop, time) in enumerate(calls, start=1)
    ]
    route_ids = sorted({route for route, _ in trips.values()})
    return {
        "routes": pd.DataFrame({"route_id": route_ids, "route_type": 3}),
        "trips": pd.DataFrame(
            {
                "route_id": [route for route, _ in trips.values()],
                "service_id": "S",
                "trip_id": list(trips),
            }
        ),
        "stops": stops,
        "stop_times": pd.DataFrame(rows),
        "calendar": pd.DataFrame(
            {
                "service_id": ["S"],
                **{
                    day: [1]
                    for day in (
                        "monday",
                        "tuesday",
                        "wednesday",
                        "thursday",
                        "friday",
                        "saturday",
                        "sunday",
                    )
                },
                "start_date": ["20260101"],
                "end_date": ["20261231"],
            }
        ),
        "calendar_dates": pd.DataFrame(),
        "frequencies": pd.DataFrame(),
    }


def _places(*names):
    return gpd.GeoDataFrame(
        geometry=[Point(X0 + STOPS[name], Y0) for name in names], crs=CRS, index=list(names)
    )


def _transfer_feed():
    trips = {}
    for minute in range(0, 60, 10):
        trips[f"AB{minute}"] = (
            "R1",
            [("A", f"08:{minute:02d}:00"), ("B", f"08:{minute + 4:02d}:00")],
        )
        trips[f"BC{minute}"] = (
            "R2",
            [("B", f"08:{minute + 7:02d}:00"), ("C", f"08:{minute + 10:02d}:00")],
        )
    return _feed(trips)


def _matrix(feed, origins, destinations, **kwargs):
    nodes, edges = _network()
    options = {"date": DATE, "departure": "08:00:00", "window": 5, "step": 5, "board_slack": 0}
    options.update(kwargs)
    return ga.timetable_travel_time_matrix(
        [feed], nodes, edges, origins, destinations, **options
    ).set_index(["origin", "destination"])


def test_a_change_of_route_on_the_timetable():
    matrix = _matrix(_transfer_feed(), _places("A"), _places("C"))
    # 08:00 from A, at B 08:04, the 08:07 to C, there at 08:10
    assert matrix.loc[("A", "C"), "time"] == pytest.approx(10)


def test_one_ride_only_walks_the_rest():
    matrix = _matrix(_transfer_feed(), _places("A"), _places("C"), max_rides=1)
    # at B 08:04, then 2 km on foot at 4.8 km/h
    assert matrix.loc[("A", "C"), "time"] == pytest.approx(4 + 25)


def test_percentiles_over_the_departures():
    matrix = _matrix(
        _transfer_feed(), _places("A"), _places("C"), window=10, percentiles=(25, 50, 75)
    )
    # leaving at 08:00 takes 10 minutes, at 08:05 15 (the next bus is at 08:10)
    assert matrix.loc[("A", "C"), "time"] == pytest.approx(12.5)
    assert matrix.loc[("A", "C"), "time_p25"] == pytest.approx(11.25)
    assert matrix.loc[("A", "C"), "time_p75"] == pytest.approx(13.75)


def test_on_foot_alone_and_out_of_time():
    feed = _feed({"AB": ("R1", [("A", "07:00:00"), ("B", "07:04:00")])})
    matrix = _matrix(feed, _places("A"), _places("A", "B", "C"), max_time=30)
    assert matrix.loc[("A", "A"), "time"] == pytest.approx(0)
    assert matrix.loc[("A", "B"), "time"] == pytest.approx(25)
    assert ("A", "C") not in matrix.index  # 50 minutes on foot


def test_an_express_that_overtakes_is_taken():
    feed = _feed(
        {
            "slow": ("R", [("A", "08:00:00"), ("B", "08:20:00"), ("C", "08:40:00")]),
            "fast": ("R", [("A", "08:02:00"), ("B", "08:06:00"), ("C", "08:10:00")]),
        }
    )
    matrix = _matrix(feed, _places("A"), _places("C"))
    assert matrix.loc[("A", "C"), "time"] == pytest.approx(10)


def test_fifo_groups():
    departures = np.array([[0, 20], [2, 6], [10, 30]], dtype=float)
    groups = _fifo_groups(departures, departures)
    assert [group.tolist() for group in groups] == [[0, 2], [1]]


def test_unknown_backend():
    with pytest.raises(ValueError, match="backend"):
        _matrix(_transfer_feed(), _places("A"), _places("C"), backend="otp")


def test_walks_start_on_the_nearest_street():
    feed = _feed({"AB": ("R1", [("A", "07:00:00"), ("B", "07:04:00")])})
    nodes, edges = _network()
    places = gpd.GeoDataFrame(
        geometry=[Point(X0 + 50, Y0 + 30), Point(X0 + 250, Y0)], crs=CRS, index=["p", "q"]
    )
    matrix = ga.timetable_travel_time_matrix(
        [feed], nodes, edges, places, places, date=DATE, window=5, step=5
    ).set_index(["origin", "destination"])["time"]
    # 30 m to the street, then 200 m along it, at 80 m a minute
    assert matrix["p", "q"] == pytest.approx(230 / 80)
    assert matrix["q", "q"] == pytest.approx(0)


def test_board_slack():
    # at B 08:04 by the 08:00 from A: with 4 minutes to board, the 08:07 to C is missed
    matrix = _matrix(_transfer_feed(), _places("A"), _places("C"), board_slack=4)
    # the 08:00 from A is missed too: the 08:10, at B 08:14, the 08:27 (08:17 is 3 away)
    assert matrix.loc[("A", "C"), "time"] == pytest.approx(30)


def test_points_are_not_placed_on_islands():
    # a footpath of two nodes, unconnected, right next to A
    nodes, edges = _network()
    island = gpd.GeoDataFrame(
        {"nodeID": [900, 901]},
        geometry=[Point(X0 - 5, Y0 + 20), Point(X0 + 5, Y0 + 20)],
        crs=CRS,
    )
    path = gpd.GeoDataFrame(
        {"u": [900], "v": [901]},
        geometry=[LineString([(X0 - 5, Y0 + 20), (X0 + 5, Y0 + 20)])],
        crs=CRS,
    )
    nodes = pd.concat([nodes, island], ignore_index=True)
    edges = pd.concat([edges, path], ignore_index=True)
    origin = gpd.GeoDataFrame(geometry=[Point(X0, Y0 + 19)], crs=CRS, index=["o"])
    matrix = ga.timetable_travel_time_matrix(
        [_transfer_feed()], nodes, edges, origin, _places("B"), date=DATE, window=5, step=5
    ).set_index(["origin", "destination"])["time"]
    # 19 m to the street at A; a minute to board misses the 08:00, so the 08:10, at B 08:14
    assert matrix["o", "B"] == pytest.approx(14)


def test_the_trips_of_the_day_before_run_past_midnight():
    feed = _feed({"NIGHT": ("N", [("A", "24:30:00"), ("C", "24:36:00")])})
    weekdays = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    yesterday = weekdays[(DATE - dt.timedelta(days=1)).weekday()]
    for day in weekdays:
        feed["calendar"][day] = int(day == yesterday)  # it runs on the evening before only
    matrix = _matrix(feed, _places("A"), _places("C"), departure="00:20:00")
    assert matrix.loc[("A", "C"), "time"] == pytest.approx(16)  # 10 minutes' wait, 6 riding
    later = _matrix(feed, _places("A"), _places("C"), departure="00:40:00")
    assert later.loc[("A", "C"), "time"] == pytest.approx(50)  # gone: 4 km on foot


def test_a_late_window_takes_the_trips_of_the_day_after(tmp_path):
    feed = _feed({"EARLY": ("E", [("A", "00:20:00"), ("C", "00:26:00")])})
    weekdays = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    tomorrow = weekdays[(DATE + dt.timedelta(days=1)).weekday()]
    for day in weekdays:
        feed["calendar"][day] = int(day == tomorrow)  # it runs on the day after only
    path = ga.write_feed(feed, tmp_path / "early.zip")
    for source in (feed, path):  # read whole, or read for the window
        timetable = _timetable(source, start="23:30:00", end="25:30:00")
        matrix = ga.timetable_travel_time_matrix(
            timetable,
            None,
            None,
            _places("A"),
            _places("C"),
            departure="24:10:00",
            window=1,
            board_slack=0,
        ).set_index(["origin", "destination"])
        assert matrix.loc[("A", "C"), "time"] == pytest.approx(16)  # 10' wait, 6' riding


def test_a_network_without_u_and_v():
    nodes, edges = _network()
    feed = _transfer_feed()
    options = {"date": DATE, "start": "07:00:00", "end": "10:00:00"}
    full = ga.prepare_timetable([feed], nodes, edges, **options)
    bare = ga.prepare_timetable([feed], nodes, edges.drop(columns=["u", "v"]), **options)
    times = [
        ga.timetable_travel_time_matrix(
            tt, None, None, _places("A"), _places("C"), window=1, board_slack=0
        )["time"].tolist()
        for tt in (full, bare)
    ]
    assert times[0] == times[1]


def test_write_feed_reads_back(tmp_path):
    feed = _feed({"T": ("R", [("A", "08:00:00"), ("B", "08:04:00"), ("C", "08:09:00")])})
    feed["stop_times"]["stop_sequence"] = feed["stop_times"]["stop_sequence"].astype(float)
    path = ga.write_feed(feed, tmp_path / "feed.zip")
    back = ga.read_feed(path)
    assert back["stop_times"]["stop_sequence"].tolist() == [1, 2, 3]
    assert back["stop_times"]["arrival_time"].tolist() == ["08:00:00", "08:04:00", "08:09:00"]
    assert back["stops"]["stop_id"].tolist() == ["A", "B", "C"]
    assert back["calendar"]["monday"].tolist() == [1]
    again = ga.write_feed(feed, tmp_path / "again.zip")
    assert again.read_bytes() == path.read_bytes()


def _timetable(feed, **kwargs):
    nodes, edges = _network()
    options = {"date": DATE, "start": "07:00:00", "end": "10:00:00"}
    options.update(kwargs)
    return ga.prepare_timetable([feed], nodes, edges, **options)


def test_a_prepared_timetable_routes_again():
    timetable = _timetable(_transfer_feed())
    assert "Timetable(2026-12-09, 07:00:00-10:00:00" in repr(timetable)
    again = ga.timetable_travel_time_matrix(
        timetable, None, None, _places("A"), _places("C"), window=5, board_slack=0
    ).set_index(["origin", "destination"])
    assert again.loc[("A", "C"), "time"] == pytest.approx(10)
    with pytest.raises(ValueError, match="the timetable has those from"):
        ga.timetable_travel_time_matrix(
            timetable, None, None, _places("A"), _places("C"), departure="09:30:00"
        )


def test_several_departures_through_the_day():
    matrix = ga.timetable_travel_time_matrix(
        _timetable(_transfer_feed()),
        None,
        None,
        _places("A"),
        _places("C"),
        departure=["08:00:00", 485],
        window=1,
        step=1,
        board_slack=0,
    )
    assert matrix.columns.tolist() == ["origin", "destination", "departure", "time"]
    times = matrix.set_index("departure")["time"]
    assert times["08:00:00"] == pytest.approx(10)
    assert times["08:05:00"] == pytest.approx(15)  # waits for the 08:10
    # the measures take one departure at a time: the copies of each pair would add up
    with pytest.raises(ValueError, match="several departures"):
        ga.cumulative_opportunities(matrix, thresholds=(20,))
    with pytest.raises(ValueError, match="several departures"):
        ga.floating_catchment(
            matrix,
            _places("C").assign(supply=1),
            _places("A").assign(people=1),
            supply="supply",
            demand="people",
            threshold=20,
        )
    each = {
        departure: ga.cumulative_opportunities(hour, thresholds=(20,))["within_20"].sum()
        for departure, hour in matrix.groupby("departure")
    }
    assert each == {"08:00:00": 1, "08:05:00": 1}
    # NumPy's numbers: one departure, percentiles as an array
    one = ga.timetable_travel_time_matrix(
        _timetable(_transfer_feed()),
        None,
        None,
        _places("A"),
        _places("C"),
        departure=np.int64(480),
        window=1,
        step=1,
        board_slack=0,
        percentiles=np.array([25, 50]),
    )
    assert "departure" not in one and one["time"].iloc[0] == pytest.approx(10)


def test_a_window_of_zero_times_the_departure_alone():
    timetable = _timetable(_transfer_feed())
    matrix = ga.timetable_travel_time_matrix(
        timetable,
        None,
        None,
        _places("A"),
        _places("C"),
        departure="08:00:00",
        window=0,
        board_slack=0,
    ).set_index(["origin", "destination"])
    assert matrix.loc[("A", "C"), "time"] == pytest.approx(10)
    with pytest.raises(ValueError, match="step"):
        ga.timetable_travel_time_matrix(
            timetable, None, None, _places("A"), _places("C"), window=5, step=0
        )


def test_the_itinerary_behind_a_travel_time():
    timetable = _timetable(_transfer_feed())
    legs = ga.timetable_itinerary(
        timetable, Point(X0, Y0), Point(X0 + 4000, Y0), "08:00:00", board_slack=0
    )
    rides = legs.loc[legs["mode"].ne("walk")]
    assert rides["route"].tolist() == ["R1", "R2"]
    assert rides["mode"].tolist() == ["bus", "bus"]
    assert rides[["from", "to"]].values.tolist() == [["A", "B"], ["B", "C"]]
    assert rides["departure"].tolist() == ["08:00:00", "08:07:00"]
    assert rides["wait"].tolist() == pytest.approx([0, 3])
    assert legs["arrival"].iloc[-1] == "08:10:00"
    nowhere = ga.timetable_itinerary(
        timetable, Point(X0, Y0), Point(X0 + 4000, Y0), "08:00:00", max_time=5
    )
    assert nowhere.empty


def _changing_feed(transfer=None):
    feed = _feed(
        {
            "AB": ("R1", [("A", "08:00:00"), ("B", "08:04:00")]),
            "B2C": ("R2", [("B2", "08:07:00"), ("C", "08:10:00")]),
            "B2C2": ("R2", [("B2", "08:17:00"), ("C", "08:20:00")]),
        }
    )
    point = gpd.GeoSeries([Point(X0 + 2050, Y0)], crs=CRS).to_crs(4326).iloc[0]
    feed["stops"] = pd.concat(
        [
            feed["stops"],
            pd.DataFrame({"stop_id": ["B2"], "stop_lat": [point.y], "stop_lon": [point.x]}),
        ],
        ignore_index=True,
    )
    if transfer is not None:
        feed["transfers"] = pd.DataFrame({"from_stop_id": ["B"], "to_stop_id": ["B2"], **transfer})
    return feed


@pytest.mark.parametrize(
    ("transfer", "minutes"),
    [
        (None, 10),  # 50 m on foot, in time for the 08:07
        ({"transfer_type": [2], "min_transfer_time": [600]}, 20),  # 10 minutes: the 08:17
        ({"transfer_type": [3], "min_transfer_time": [None]}, 29),  # no change: walk on
        # for some routes only: not for every journey, so the walk stands
        ({"transfer_type": [3], "from_route_id": ["R9"], "to_route_id": ["R2"]}, 10),
        ({"transfer_type": [3], "from_trip_id": ["XX"], "to_trip_id": [""]}, 10),
    ],
)
def test_transfers_txt(transfer, minutes):
    matrix = ga.timetable_travel_time_matrix(
        _timetable(_changing_feed(transfer)),
        None,
        None,
        _places("A"),
        _places("C"),
        window=1,
        step=1,
        board_slack=0,
    ).set_index(["origin", "destination"])
    assert matrix.loc[("A", "C"), "time"] == pytest.approx(minutes)


@pytest.mark.parametrize(
    ("rules", "minutes"),
    [
        ({"from_stop_id": ["ST"], "to_stop_id": ["ST"], "transfer_type": [3]}, 29),
        # a rule for the stops is more specific than the station's, and wins
        ({"from_stop_id": ["ST", "B"], "to_stop_id": ["ST", "B2"], "transfer_type": [3, 0]}, 10),
    ],
)
def test_transfer_rules_of_a_station_apply_to_its_stops(rules, minutes):
    feed = _changing_feed()
    stops = feed["stops"].assign(parent_station=None)
    stops.loc[stops["stop_id"].isin(["B", "B2"]), "parent_station"] = "ST"
    station = stops.loc[stops["stop_id"].eq("B")].assign(stop_id="ST", parent_station=None)
    feed["stops"] = pd.concat([stops, station.assign(location_type=1)], ignore_index=True)
    feed["transfers"] = pd.DataFrame(rules)
    matrix = ga.timetable_travel_time_matrix(
        _timetable(feed), None, None, _places("A"), _places("C"), window=1, board_slack=0
    ).set_index(["origin", "destination"])
    assert matrix.loc[("A", "C"), "time"] == pytest.approx(minutes)


def test_a_listed_transfer_without_a_walk_is_left_out():
    feed = _changing_feed({"transfer_type": [2], "min_transfer_time": [60]})
    # Z, 5 km from any street, has a train to C at 08:06: a minute from B on paper
    far = gpd.GeoSeries([Point(X0 + 2050, Y0 + 5000)], crs=CRS).to_crs(4326).iloc[0]
    feed["stops"] = pd.concat(
        [feed["stops"], pd.DataFrame({"stop_id": ["Z"], "stop_lat": [far.y], "stop_lon": [far.x]})],
        ignore_index=True,
    )
    feed["trips"] = pd.concat(
        [feed["trips"], feed["trips"].iloc[[0]].assign(trip_id="ZC", route_id="R2")],
        ignore_index=True,
    )
    feed["stop_times"] = pd.concat(
        [
            feed["stop_times"],
            pd.DataFrame(
                {
                    "trip_id": "ZC",
                    "stop_id": ["Z", "C"],
                    "stop_sequence": [1, 2],
                    "arrival_time": ["08:06:00", "08:08:00"],
                    "departure_time": ["08:06:00", "08:08:00"],
                }
            ),
        ],
        ignore_index=True,
    )
    feed["transfers"] = pd.DataFrame(
        {
            "from_stop_id": ["B"],
            "to_stop_id": ["Z"],
            "transfer_type": [2],
            "min_transfer_time": [60],
        }
    )
    matrix = ga.timetable_travel_time_matrix(
        _timetable(feed), None, None, _places("A"), _places("C"), window=1, board_slack=0
    ).set_index(["origin", "destination"])
    assert matrix.loc[("A", "C"), "time"] == pytest.approx(10)  # by B2, not by Z


def test_wheelchair_users_skip_the_stops_they_cannot_use():
    feed = _transfer_feed()
    feed["stops"]["wheelchair_boarding"] = ["1", "2", "1"]  # no lift at B

    def minutes(**kwargs):
        matrix = ga.timetable_travel_time_matrix(
            _timetable(feed, **kwargs),
            None,
            None,
            _places("A"),
            _places("C"),
            window=1,
            step=1,
            board_slack=0,
        ).set_index(["origin", "destination"])
        return matrix.loc[("A", "C"), "time"]

    assert minutes() == pytest.approx(10)
    assert minutes(wheelchair=True) == pytest.approx(50)  # 4 km on foot
    feed["stops"]["wheelchair_boarding"] = ["1", "", "1"]  # unknown: usable, unless strict
    assert minutes(wheelchair=True) == pytest.approx(10)
    assert minutes(wheelchair="strict") == pytest.approx(50)


def test_isochrones_on_the_timetable_and_parallel_chunks():
    timetable = _timetable(_transfer_feed())
    grid = ga.timetable_isochrone_grid(
        timetable, Point(X0, Y0), side_length=500, shape="square", window=5, board_slack=0
    )
    assert grid["time"].min() == pytest.approx(6.25)  # 250 m to the street, 250 m along it
    assert grid.loc[grid.contains(Point(X0 + 3990, Y0 + 1)), "time"].iloc[0] < 20  # by bus
    places = _places("A", "B", "C")
    one = ga.timetable_travel_time_matrix(timetable, None, None, places, places, window=5)
    many = ga.timetable_travel_time_matrix(
        timetable, None, None, places, places, window=5, chunk_size=1, n_jobs=3
    )
    pd.testing.assert_frame_equal(one, many)


def test_step_free_leaves_out_steps_and_ways_tagged_no():
    _, edges = _network()
    edges["highway"] = "footway"
    edges["wheelchair"] = None
    edges.loc[3, "highway"] = "steps"
    edges.loc[4, "highway"] = "footway;steps"  # ways merged into one edge
    edges.loc[5, "wheelchair"] = "no"
    edges.loc[6, "wheelchair"] = "limited"
    edges.loc[7, "highway"] = "stepsandmore"  # not steps
    kept = ga.step_free(edges)
    assert sorted(set(edges.index) - set(kept.index)) == [3, 4, 5]
    assert ga.step_free(edges[["u", "v", "geometry"]]).equals(edges[["u", "v", "geometry"]])


def test_wheelchair_routing_walks_without_steps():
    nodes, edges = _network()
    edges["highway"] = "footway"
    edges.loc[20, "highway"] = "steps"  # 2000-2100 m, next to B
    timetable = ga.prepare_timetable(
        [_transfer_feed()],
        nodes,
        edges,
        date=DATE,
        start="07:00:00",
        end="10:00:00",
        wheelchair=True,
    )
    assert 20 not in timetable.edges.index and 20 not in timetable.streets.index
    nodes, edges = _network()
    with pytest.warns(UserWarning, match="no 'highway' column"):
        ga.prepare_timetable(
            [_transfer_feed()],
            nodes,
            edges.drop(columns="highway"),
            date=DATE,
            start="07:00:00",
            end="10:00:00",
            wheelchair=True,
        )
