"""PTAL for the Liverpool City Region from local GTFS zips and the pre-built walk network."""
import importlib.util
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / "src" / "gtfs_access"  # load without installing the package
spec = importlib.util.spec_from_file_location("gtfs_access", PKG / "__init__.py", submodule_search_locations=[str(PKG)])
mod = importlib.util.module_from_spec(spec)
sys.modules["gtfs_access"] = mod
spec.loader.exec_module(mod)
from gtfs_access import create_square_grid, compute_ptal_by_mode, read_feed  # noqa: E402
from gtfs_access.gtfs import _merged_trip_tables, frequencies_at_stops  # noqa: E402

ROOT = HERE.parent.parent / "gtfs-outputs"
OUT = ROOT / "ptal"
OUT.mkdir(exist_ok=True)
CRS = "EPSG:27700"
FEEDS = [
    "Merseyrail", "Stagecoach Merseyside and South Lancashire", "Arriva North West", "Arriva North West_1",
    "Northern Rail", "London Midland", "Hattons Travel", "Huyton Travel", "Maghull Coaches", "Warrington's Own Buses",
]
WINDOW = ("08:00:00", "09:00:00")
WEEKDAY = "wednesday"
GRID = 250

boundary = gpd.read_file(ROOT / "input/LCR-Boundary.gpkg").to_crs(CRS)
area = boundary.unary_union
catch = area.buffer(2500)  # stops beyond the boundary still serve edge cells

stops_path = OUT / "stops_route_level.gpkg"
if stops_path.exists():
    stops = gpd.read_file(stops_path)
else:
    parts = []
    for name in FEEDS:
        feed = read_feed(ROOT / "input" / f"{name}.zip")
        trips, stop_times, st = _merged_trip_tables(feed, time_window=WINDOW, weekday=WEEKDAY)
        if stop_times.empty:
            print(name, "no trips in window"); continue
        freq = frequencies_at_stops(stop_times).merge(st[["stop_id", "stop_name", "geometry"]], on="stop_id", how="left")
        g = gpd.GeoDataFrame(freq, geometry="geometry", crs="EPSG:4326").to_crs(CRS)
        g["provider"] = name
        g["route_id"] = name + ":" + g["route_id"].astype(str)
        g = g.loc[g.geometry.within(catch)]
        print(name, len(g), "stop-route rows", g["route_type"].value_counts().to_dict(), flush=True)
        parts.append(g)
    stops = pd.concat(parts, ignore_index=True)
    stops = gpd.GeoDataFrame(stops, geometry="geometry", crs=CRS)
    stops.to_file(stops_path, driver="GPKG")

nodes = gpd.read_file(ROOT / "output/nodes.gkpg")
edges = gpd.read_file(ROOT / "output/edges_ped.gpkg")
grid = create_square_grid(nodes, side_length=GRID, study_area=area)
print("stops", len(stops), "grid cells", len(grid), flush=True)

ptal = compute_ptal_by_mode(nodes, edges, grid, stops, show_progress=True)
ptal.to_file(OUT / "lcr_ptal_by_mode.gpkg", layer="ptal", driver="GPKG")
print(ptal[["ix"]].describe())
print(ptal.groupby("dominant_mode")["ix"].agg(["count", "mean", "median"]))
