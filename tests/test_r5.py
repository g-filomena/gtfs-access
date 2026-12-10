"""R5 (through r5py) against RAPTOR on the street of ``test_timetable``: needs r5py and Java 21.

``data/street.osm.pbf`` is that street, 5 km long, as OpenStreetMap data, crossed every 100 m by
a side street (R5 drops the parts of a network with fewer than about 40 edges).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pandas as pd
import pytest

import gtfs_access as ga

r5py = pytest.importorskip("r5py")
if not (shutil.which("java") or os.environ.get("JAVA_HOME")):
    pytest.skip("R5 needs Java 21", allow_module_level=True)

from test_timetable import DATE, _network, _places, _transfer_feed  # noqa: E402

STREET = Path(__file__).parent / "data" / "street.osm.pbf"


def test_r5_agrees_with_raptor_on_a_read_feed():
    feed = _transfer_feed()
    feed["agency"] = pd.DataFrame(
        {
            "agency_id": ["T"],
            "agency_name": ["Test"],
            "agency_url": ["https://example.org"],
            "agency_timezone": ["Europe/Rome"],
        }
    )
    feed["routes"]["agency_id"] = "T"
    feed["stops"]["stop_name"] = feed["stops"]["stop_id"]  # R5 needs them
    for column in ("arrival_time", "departure_time"):  # and 08:60:00 written 09:00:00
        times = ga.gtfs_time_to_minutes(feed["stop_times"][column])
        feed["stop_times"][column] = ga.minutes_to_gtfs_time(times)
    places = _places("A", "B", "C")
    options = {"date": DATE, "departure": "08:00:00", "window": 10, "percentiles": (50,)}
    nodes, edges = _network()
    raptor = ga.timetable_travel_time_matrix(
        [feed], nodes, edges, places, places, step=1, **options
    )
    r5 = ga.timetable_travel_time_matrix(
        [feed], None, None, places, places, backend="r5py", osm_pbf=STREET, **options
    )
    both = raptor.merge(r5, on=["origin", "destination"], suffixes=("_raptor", "_r5"))
    assert len(both) == len(raptor) == 9
    # R5 gives whole minutes
    assert (both["time_raptor"] - both["time_r5"]).abs().max() <= 1.0
