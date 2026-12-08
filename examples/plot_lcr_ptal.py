"""Smoothed maps of the LCR PTAL surface, in the four styles of the LCRCA maps.

Usage: python plot_lcr_ptal.py [DATE [ROOT]], with the same arguments as run_lcr_ptal.py,
whose outputs it maps (by default the latest). The maps go in outputs/ptal_<DATE>/maps/.
"""

import datetime as dt
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import gtfs_access as ga

HERE = Path(__file__).resolve().parent
if len(sys.argv) > 1 and sys.argv[1] != "-":
    DATE = dt.date.fromisoformat(sys.argv[1])
else:  # the latest output of run_lcr_ptal.py
    DATE = None
ROOT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "data" / "lcr"
if DATE is None:
    latest = max((ROOT / "outputs").glob("ptal_????-??-??"))
    DATE = dt.date.fromisoformat(latest.name.removeprefix("ptal_"))
OUT = ROOT / "outputs" / f"ptal_{DATE.isoformat()}"
MAPS = OUT / "maps"
MAPS.mkdir(parents=True, exist_ok=True)

ptal = gpd.read_file(OUT / "lcr_ptal.gpkg")
authorities = gpd.read_file(ga.fetch("ons_combined_authorities", ROOT.parent))
boundary = authorities.loc[authorities["CAUTH25NM"].eq("Liverpool City Region")].to_crs(ptal.crs)
attribution = (
    f"PTAL, AM peak of {DATE.day} {DATE:%B %Y}. Timetables: Bus Open Data Service (OGL v3); "
    "Powered by National Rail Enquiries. © OpenStreetMap contributors. "
    "Boundary: ONS (OGL v3)."
)
# Office theme colours: Blue-Gray Text 2, white, Brown Accent 5
blue_grey_brown = LinearSegmentedColormap.from_list("bgb", ["#44546A", "white", "#B74919"])

for name, options in {
    "picture_lcr_ptal.png": {},
    "picture_lcr_ptal_white.png": {"dark": False},
    "picture_lcr_ptal_orange.png": {"cmap": blue_grey_brown},
    "picture_lcr_ptal_orange_white.png": {"cmap": blue_grey_brown, "dark": False},
}.items():
    fig, ax = ga.plot_ptal_surface(ptal, boundary=boundary, attribution=attribution, **options)
    out = MAPS / name
    out.unlink(missing_ok=True)  # OneDrive can lock an existing file
    fig.savefig(out, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
