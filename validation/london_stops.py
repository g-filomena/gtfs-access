"""Stops by route with their AM-peak frequency, from the BODS GTFS for London and, with a
Transitland API key in TRANSITLAND_API_KEY, the National Rail GTFS.

Usage: python london_stops.py DATA [DATE]; downloads ``bods_london.zip`` into DATA and
``uk_rail.zip`` into its parent if missing. DATE (ISO) is a term-time weekday; by default the
Wednesday on which all the feeds run their full service (``common_service_date``). Writes ``DATA/bods_stops_ampeak.gpkg``.
"""

import datetime as dt
import os
import sys
import time
from pathlib import Path

import pandas as pd

from gtfs_access import (
    PTAL_AM_PEAK,
    common_service_date,
    feed_to_gdfs,
    fetch,
    load_feeds,
    read_feed,
)

data = Path(sys.argv[1])
start = time.time()
bods = fetch("bods_london", data)
uk_rail = (
    fetch("uk_rail", data.parent, max_age_days=28)
    if os.environ.get("TRANSITLAND_API_KEY")
    else None
)
feed = read_feed(bods, time_window=PTAL_AM_PEAK)
print("read", {name: len(table) for name, table in feed.items()}, f"{time.time() - start:.0f} s")
if len(sys.argv) > 2:
    date = dt.date.fromisoformat(sys.argv[2])
else:
    date = common_service_date([bods, uk_rail] if uk_rail else [bods], "wednesday")
print("service date", date)

_, stops = feed_to_gdfs(
    feed, crs=27700, time_window=PTAL_AM_PEAK, date=date, use_shapes=False, feed_name="bods"
)
agency = feed["agency"].set_index("agency_id")["agency_name"]
stops["agency"] = stops["route_id"].map(
    feed["routes"].set_index("route_id")["agency_id"].map(agency)
)
if uk_rail:
    _, rail = load_feeds(
        [uk_rail],
        crs=27700,
        time_window=PTAL_AM_PEAK,
        date=date,
        use_shapes=False,
        study_area=stops.union_all().convex_hull,
    )
    rail["agency"] = rail["feed"]
    stops = pd.concat([stops, rail], ignore_index=True)
print(stops.groupby("route_type")["route_id"].nunique())
stops.to_file(data / "bods_stops_ampeak.gpkg", driver="GPKG")
print(f"{len(stops)} stop-routes in {time.time() - start:.0f} s")
