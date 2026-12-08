"""CIF to GTFS on a small hand-written timetable."""

import datetime as dt
import zipfile

import pandas as pd
import pytest

from gtfs_access.cif import cif_to_gtfs, read_cif


def _record(*fields: tuple[int, str]) -> str:
    """An 80-column CIF record from (1-based column, text) pairs."""
    line = [" "] * 80
    for column, text in fields:
        line[column - 1 : column - 1 + len(text)] = text
    return "".join(line)


def _bs(uid, start, end, days, stp, status="P", category="OO"):
    return _record(
        (1, "BSN"),
        (4, uid),
        (10, start),
        (16, end),
        (22, days),
        (30, status),
        (31, category),
        (33, "2A15"),
        (80, stp),
    )


def _bx(atoc):
    return _record((1, "BX"), (12, atoc))


def _lo(tiploc, time):
    return _record((1, "LO"), (3, tiploc), (11, time), (16, time), (43, "TB"))


def _li(tiploc, arrival, departure, activity="T "):
    return _record(
        (1, "LI"),
        (3, tiploc),
        (11, arrival),
        (16, departure),
        (26, arrival),
        (30, departure),
        (43, activity),
    )


def _pass(tiploc, time):
    return _record((1, "LI"), (3, tiploc), (21, time), (26, "0000"), (30, "0000"))


def _lt(tiploc, time):
    return _record((1, "LT"), (3, tiploc), (11, time), (16, time), (26, "TF"))


WED, THU = dt.date(2026, 12, 9), dt.date(2026, 12, 10)

TIMETABLE = [
    _record((1, "HDTPS.UDFROC1.PD261205")),
    _record((1, "TIAAAAAAA"), (19, "STATION A")),
    # a permanent train every weekday, past midnight, with a passing point and a halt that
    # NaPTAN does not know
    _bs("C10001", "261201", "270301", "1111100", "P"),
    _bx("ME"),
    _lo("AAAAAAA", "2350"),
    _pass("JUNCTN1", "2355"),
    _li("BBBBBBB", "2358", "0000"),
    _li("NOSTATN", "0002", "0003"),
    _lt("CCCCCCC", "0010"),
    # cancelled on Thursday 10 December
    _bs("C10001", "261210", "261210", "0001000", "C", status=" ", category="  "),
    # another train, overlaid on Wednesday with a later departure
    _bs("C20002", "261201", "270301", "1111100", "P"),
    _bx("NT"),
    _lo("CCCCCCC", "0800"),
    _lt("AAAAAAA", "0820"),
    _bs("C20002", "261209", "261209", "0010000", "O"),
    _bx("NT"),
    _lo("CCCCCCC", "0830"),
    _lt("AAAAAAA", "0850"),
    # empty stock: never in the feed
    _bs("C30003", "261201", "270301", "1111111", "P", category="EE"),
    _lo("AAAAAAA", "0900"),
    _lt("CCCCCCC", "0910"),
    _record((1, "ZZ")),
]

STATIONS = pd.DataFrame(
    {
        "tiploc": ["AAAAAAA", "BBBBBBB", "CCCCCCC"],
        "stop_name": ["Alpha", "Beta", "Gamma"],
        "stop_lat": [53.40, 53.41, 53.42],
        "stop_lon": [-2.97, -2.98, -2.99],
    }
)


@pytest.fixture
def cif(tmp_path):
    path = tmp_path / "timetable.MCA"
    path.write_text("\n".join(TIMETABLE) + "\n", encoding="latin-1")
    return path


def _read(path, name):
    with zipfile.ZipFile(path) as archive:
        return pd.read_csv(archive.open(name), dtype=str)


def test_read_cif_keeps_passenger_calls(cif):
    schedules, names = read_cif(cif, [WED])
    assert names["AAAAAAA"] == "Station A"
    first = schedules[0]
    assert first.atoc == "ME"
    assert [call[0] for call in first.calls] == ["AAAAAAA", "BBBBBBB", "NOSTATN", "CCCCCCC"]
    assert all(schedule.category != "EE" for schedule in schedules)


def test_cif_to_gtfs(cif, tmp_path):
    with pytest.warns(UserWarning, match="1 timetable locations"):
        out = cif_to_gtfs(cif, tmp_path / "rail.zip", [WED, THU], stations=STATIONS)
    trips = _read(out, "trips.txt").set_index("trip_id")
    calendar = _read(out, "calendar_dates.txt")
    stop_times = _read(out, "stop_times.txt")

    runs = calendar.groupby("service_id")["date"].apply(sorted).to_dict()
    assert runs == {
        "C10001_20261201_P": ["20261209"],  # cancelled on Thursday
        "C20002_20261201_P": ["20261210"],  # overlaid on Wednesday
        "C20002_20261209_O": ["20261209"],
    }

    late = stop_times.loc[stop_times["trip_id"].eq("C10001_20261201_P")]
    assert late["stop_id"].tolist() == ["AAAAAAA", "BBBBBBB", "CCCCCCC"]
    assert late["departure_time"].tolist() == ["23:50:00", "24:00:00", "24:10:00"]

    overlay = stop_times.loc[stop_times["trip_id"].eq("C20002_20261209_O")]
    assert overlay["departure_time"].iloc[0] == "08:30:00"

    # one route between Alpha and Gamma per operator, the two directions apart
    routes = _read(out, "routes.txt").set_index("route_id")
    assert routes.loc["ME_AAAAAAA_CCCCCCC", "route_long_name"] == "Alpha - Gamma"
    assert trips.loc["C10001_20261201_P", "direction_id"] == "0"
    assert trips.loc["C20002_20261209_O", "direction_id"] == "1"
    assert _read(out, "agency.txt")["agency_name"].tolist() == ["Merseyrail", "Northern"]


def test_cif_gtfs_reads_back(cif, tmp_path):
    from gtfs_access import load_feeds

    with pytest.warns(UserWarning):
        out = cif_to_gtfs(cif, tmp_path / "rail.zip", [WED], stations=STATIONS)
    routes, stops = load_feeds([out], crs=27700, date=WED, use_shapes=False)
    assert set(routes["route_type"]) == {2}
    assert set(stops["stop_id"]) == {"AAAAAAA", "BBBBBBB", "CCCCCCC"}
