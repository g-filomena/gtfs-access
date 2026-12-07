"""Smoothed maps of the LCR PTAL surface, as in data/lcr/outputs/ptal/maps.

Usage: python plot_lcr_ptal.py [ROOT]; ROOT (default ../data/lcr) holds LCR-Boundary.gpkg and
outputs/ptal/lcr_ptal_by_mode.gpkg (from run_lcr_ptal.py).
"""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from gtfs_access import plot_ptal_surface

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "data" / "lcr"
MAPS = ROOT / "outputs" / "ptal" / "maps"
MAPS.mkdir(parents=True, exist_ok=True)

ptal = gpd.read_file(ROOT / "outputs" / "ptal" / "lcr_ptal_by_mode.gpkg")
boundary = gpd.read_file(ROOT / "LCR-Boundary.gpkg").to_crs(ptal.crs)
# Office theme colours: Blue-Gray Text 2, white, Brown Accent 5
blue_grey_brown = LinearSegmentedColormap.from_list("bgb", ["#44546A", "white", "#B74919"])

for name, options in {
    "picture_lcr_ptal.png": {},
    "picture_lcr_ptal_white.png": {"dark": False},
    "picture_lcr_ptal_orange.png": {"cmap": blue_grey_brown},
    "picture_lcr_ptal_orange_white.png": {"cmap": blue_grey_brown, "dark": False},
}.items():
    fig, ax = plot_ptal_surface(ptal, boundary=boundary, **options)
    out = MAPS / name
    out.unlink(missing_ok=True)  # OneDrive can lock an existing file
    fig.savefig(out, dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
