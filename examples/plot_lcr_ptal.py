"""Smoothed map of the LCR PTAL surface in the style of picture.jpg (dark background, blue -> red)."""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import shapely
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent.parent / "gtfs-outputs"
CELL = 250
SIGMA_CELLS = 1.0  # gaussian smoothing, in grid cells
ptal = gpd.read_file(sys.argv[1] if len(sys.argv) > 1 else ROOT / "ptal" / "lcr_ptal_by_mode.gpkg")
boundary = gpd.read_file(ROOT / "input/LCR-Boundary.gpkg").to_crs(ptal.crs)

# Rasterise cell scores on the 250 m grid; cells without service count as 0 so the surface decays at the edges.
c = ptal.geometry.centroid
x0, y0 = c.x.min(), c.y.min()
cols = np.rint((c.x - x0) / CELL).astype(int).to_numpy()
rows = np.rint((c.y - y0) / CELL).astype(int).to_numpy()
raster = np.zeros((rows.max() + 1, cols.max() + 1))
raster[rows, cols] = ptal["ix"].fillna(0).to_numpy()
smooth = gaussian_filter(raster, SIGMA_CELLS)

xs = x0 + np.arange(raster.shape[1]) * CELL
ys = y0 + np.arange(raster.shape[0]) * CELL
X, Y = np.meshgrid(xs, ys)
# Keep the surface within ~1 cell of the scored footprint, not the whole bounding box.
footprint = gaussian_filter((raster > 0).astype(float), SIGMA_CELLS) > 0.15
smooth = np.ma.masked_where(~footprint | (smooth < 0.5), smooth)

bins = [0.5, 2.5, 5, 10, 15, 20, 25, 40, 200]  # PTAL band edges (1a/1b ... 6b); 200 is a finite cap for 40+
cmap = plt.get_cmap("RdYlBu_r", len(bins) - 1)
BROWN, BLUE_GREY = "#B74919", "#44546A"  # Office theme colours: Brown Accent 5, Blue-Gray Text 2
cmap_orange = LinearSegmentedColormap.from_list("bluegrey_white_brown", [BLUE_GREY, "white", BROWN], N=len(bins) - 1)
norm = BoundaryNorm(bins, cmap.N)

def draw(white: bool, colormap=cmap, suffix=None, nodata_black=True):
    """White variant: white page, with the LCR boundary kept black so only the unserved interior stays dark."""
    page, text = ("white", "black") if white else ("black", "white")
    fig, ax = plt.subplots(figsize=(8, 8), facecolor=page)
    ax.set_facecolor(page)
    if white and nodata_black:
        boundary.plot(ax=ax, color="black", linewidth=0, zorder=0)
    cs = ax.contourf(X, Y, smooth, levels=bins, cmap=colormap, norm=norm, extend="max", zorder=1)
    boundary.boundary.plot(ax=ax, color="#b22222", linewidth=0.6, zorder=2)
    ax.set_xlim(*ptal.total_bounds[[0, 2]]); ax.set_ylim(*ptal.total_bounds[[1, 3]])
    ax.set_aspect("equal"); ax.set_axis_off()
    cb = fig.colorbar(cs, ax=ax, shrink=0.5, pad=0.04, ticks=bins[:-1])
    cb.set_label("PTAL index", color=text)
    cb.ax.yaxis.set_tick_params(color=text, labelcolor=text)
    out = Path(__file__).resolve().parent.parent / (suffix or ("picture_lcr_ptal_white.png" if white else "picture_lcr_ptal.png"))
    out.unlink(missing_ok=True)  # OneDrive can lock an existing file
    fig.savefig(out, dpi=200, facecolor=page, bbox_inches="tight")


draw(white=False)
draw(white=True)
draw(white=False, colormap=cmap_orange, suffix="picture_lcr_ptal_orange.png")
draw(white=True, colormap=cmap_orange, suffix="picture_lcr_ptal_orange_white.png", nodata_black=False)
