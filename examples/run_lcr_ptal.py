"""PTAL for the Liverpool City Region, from open data downloaded on the first run.

Usage: python run_lcr_ptal.py [DATE [ROOT]]

DATE (ISO, e.g. 2026-12-09) is the day of the timetables, by default the Wednesday that
common_service_date picks from the feeds; ROOT (default ../data/lcr) is where downloads and
outputs go. The script downloads:

- the boundary of the Combined Authority (ONS);
- the walking network (OpenStreetMap), about 20 minutes the first time;
- bus timetables (Bus Open Data Service, north west);
- rail timetables (National Rail, through Transitland: Merseyrail, Northern and the
  others), which need a free API key in TRANSITLAND_API_KEY.

It writes outputs/ptal_<DATE>/lcr_ptal.gpkg and stops.gpkg; plot_lcr_ptal.py maps them.
"""

import datetime as dt
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

import gtfs_access as ga

HERE = Path(__file__).resolve().parent
DATE = dt.date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "-" else None
ROOT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "data" / "lcr"
DATA = ROOT.parent  # national downloads, shared with other areas
CRS = "EPSG:27700"
GRID = 250  # metres

authorities = gpd.read_file(ga.fetch("ons_combined_authorities", DATA))
lcr = authorities.loc[authorities["CAUTH25NM"].eq("Liverpool City Region")].to_crs(CRS)
area = lcr.union_all()

nodes, edges = ga.walk_network(
    lcr, CRS, buffer=2500, cache=ROOT / "walk.gpkg", cache_folder=DATA / "osm_cache"
)
print(f"{len(nodes):,} walking nodes", flush=True)

feeds = [
    ga.fetch("bods_north_west", ROOT, max_age_days=28),
    ga.fetch("uk_rail", DATA, max_age_days=28),
]
DATE = DATE or ga.common_service_date(feeds, "wednesday")
OUT = ROOT / "outputs" / f"ptal_{DATE.isoformat()}"
OUT.mkdir(parents=True, exist_ok=True)
print(f"timetables of {DATE}", flush=True)
_, stops = ga.load_feeds(
    feeds,
    crs=CRS,
    time_window=ga.PTAL_AM_PEAK,
    date=DATE,
    use_shapes=False,
    study_area=area.buffer(2500),  # stops beyond the boundary still serve edge cells
)
stops = stops.loc[~pd.to_numeric(stops["route_type"]).between(200, 299)]  # no coaches
stops.to_file(OUT / "stops.gpkg", driver="GPKG")

grid = ga.create_square_grid(nodes, side_length=GRID, study_area=area)
print(f"{len(stops):,} stop-route rows, {len(grid):,} grid cells", flush=True)

ptal = ga.compute_ptal(nodes, edges, grid, stops, diagnostics=True)
ptal.to_file(OUT / "lcr_ptal.gpkg", layer="ptal", driver="GPKG")
print(ptal["ptal"].value_counts().sort_index())
print(ptal.groupby("dominant_mode")["ai"].agg(["count", "mean", "median"]).round(1))
