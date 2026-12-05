"""The Greater London walk network and railway stations from OpenStreetMap, with OSMnx.

Usage: python london_osm.py DATA; writes ``DATA/london_walk.gpkg`` (layers ``nodes`` and
``edges``, EPSG:27700) and ``DATA/london_stations.gpkg``. Files already there are kept.
"""

import sys
import time
from pathlib import Path

import osmnx as ox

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
ox.settings.use_cache = True
ox.settings.cache_folder = str(data / "osm_cache")
ox.settings.requests_timeout = 600
start = time.time()
area = ox.geocode_to_gdf("Greater London, UK")
polygon = area.to_crs(27700).buffer(1000).to_crs(4326).iloc[0]  # streets just outside count

walk = data / "london_walk.gpkg"
if not walk.exists():
    G = retry(lambda: ox.graph_from_polygon(polygon, network_type="walk", retain_all=False))
    nodes, edges = ox.graph_to_gdfs(ox.convert.to_undirected(G))
    nodes = nodes.to_crs(27700).reset_index().rename(columns={"osmid": "nodeID"})
    edges = edges.to_crs(27700).reset_index()
    edges["highway"] = edges["highway"].astype(str)
    nodes[["nodeID", "geometry"]].to_file(walk, layer="nodes", driver="GPKG")
    edges[["u", "v", "key", "length", "highway", "geometry"]].to_file(
        walk, layer="edges", driver="GPKG"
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
