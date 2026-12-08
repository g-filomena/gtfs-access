"""The Greater London walk network and railway stations from OpenStreetMap.

Usage: python london_osm.py DATA; writes ``DATA/london_walk.gpkg`` (layers ``nodes`` and
``edges``, EPSG:27700) and ``DATA/london_stations.gpkg``. Files already there are kept.
"""

import sys
import time
from pathlib import Path

import osmnx as ox

from gtfs_access import osm_boundary, walk_network

STATION_COLUMNS = [
    "id",
    "name",
    "railway",
    "train",
    "subway",
    "light_rail",
    "tram",
    "network",
    "operator",
    "station",
]


def retry(function, attempts=6, wait=30):
    for attempt in range(attempts):
        try:
            return function()
        except Exception as error:  # Overpass is often busy
            if attempt == attempts - 1:
                raise
            print(f"{error.__class__.__name__}; retrying in {wait} s", flush=True)
            time.sleep(wait)
            wait *= 2


data = Path(sys.argv[1])
data.mkdir(parents=True, exist_ok=True)
ox.settings.use_cache = True
ox.settings.cache_folder = str(data / "osm_cache")
ox.settings.requests_timeout = 600
start = time.time()
area = osm_boundary("Greater London, UK", 27700, cache_folder=data / "osm_cache")
polygon = area.buffer(1000).to_crs(4326).iloc[0]  # streets just outside count

nodes, edges = walk_network(
    area, 27700, buffer=1000, cache=data / "london_walk.gpkg", cache_folder=data / "osm_cache"
)
print(f"walk network: {len(nodes)} nodes, {len(edges)} edges, {time.time() - start:.0f} s")

stations_path = data / "london_stations.gpkg"
if not stations_path.exists():
    stations = retry(
        lambda: ox.features_from_polygon(polygon, tags={"railway": ["station", "halt"]})
    )
    stations = stations.reset_index()
    stations = stations[
        [c for c in [*STATION_COLUMNS, "geometry"] if c in stations.columns]
    ].to_crs(27700)
    stations["geometry"] = stations.geometry.representative_point()
    for column in stations.columns.drop("geometry"):
        stations[column] = stations[column].astype(str).replace("nan", None)
    stations.to_file(stations_path, driver="GPKG")
    print(f"{len(stations)} stations, {time.time() - start:.0f} s")
