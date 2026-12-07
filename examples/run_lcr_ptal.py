"""PTAL for the Liverpool City Region from local GTFS zips and a pre-built walk network.

Usage: python run_lcr_ptal.py [ROOT]; ROOT (default ../data/lcr) holds feeds_2025/*.zip,
LCR-Boundary.gpkg, network/nodes.gpkg and network/edges_ped.gpkg. Writes outputs/ptal/.
"""

import sys
from pathlib import Path

import geopandas as gpd

from gtfs_access import PTAL_AM_PEAK, compute_ptal, create_square_grid, load_feeds

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "data" / "lcr"
OUT = ROOT / "outputs" / "ptal"
OUT.mkdir(parents=True, exist_ok=True)
CRS = "EPSG:27700"
FEEDS = [
    "Merseyrail",
    "Stagecoach Merseyside and South Lancashire",
    "Arriva North West",
    "Arriva North West_1",
    "Northern Rail",
    "London Midland",
    "Hattons Travel",
    "Huyton Travel",
    "Maghull Coaches",
    "Warrington's Own Buses",
]
GRID = 250

area = gpd.read_file(ROOT / "LCR-Boundary.gpkg").to_crs(CRS).union_all()
routes, stops = load_feeds(
    [ROOT / "feeds_2025" / f"{name}.zip" for name in FEEDS],
    crs=CRS,
    time_window=PTAL_AM_PEAK,
    weekday="wednesday",
    study_area=area.buffer(2500),  # stops beyond the boundary still serve edge cells
)
stops.to_file(OUT / "stops_route_level.gpkg", driver="GPKG")

nodes = gpd.read_file(ROOT / "network" / "nodes.gpkg")
edges = gpd.read_file(ROOT / "network" / "edges_ped.gpkg")
grid = create_square_grid(nodes, side_length=GRID, study_area=area)
print("stops", len(stops), "grid cells", len(grid), flush=True)

ptal = compute_ptal(nodes, edges, grid, stops, diagnostics=True)
ptal.to_file(OUT / "lcr_ptal_by_mode.gpkg", layer="ptal", driver="GPKG")
print(ptal["ai"].describe())
print(ptal["ptal"].value_counts().sort_index())
print(ptal.groupby("dominant_mode")["ai"].agg(["count", "mean", "median"]))
