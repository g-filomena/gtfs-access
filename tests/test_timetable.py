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
        {"u": np.arange(len(xs) - 1), "v": np.arange(1, len(xs))},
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


def test_write_feed_reads_back(tmp_path):
    feed = _feed({"T": ("R", [("A", "08:00:00"), ("B", "08:04:00"), ("C", "08:09:00")])})
    feed["stop_times"]["stop_sequence"] = feed["stop_times"]["stop_sequence"].astype(float)
    path = ga.write_feed(feed, tmp_path / "feed.zip")
    back = ga.read_feed(path)
    assert back["stop_times"]["stop_sequence"].tolist() == [1, 2, 3]
    assert back["stop_times"]["arrival_time"].tolist() == ["08:00:00", "08:04:00", "08:09:00"]
    assert back["stops"]["stop_id"].tolist() == ["A", "B", "C"]
    assert back["calendar"]["monday"].tolist() == [1]
