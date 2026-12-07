"""Smoothed surfaces from grids of cells and of points."""

import geopandas as gpd
import matplotlib
import numpy as np
import pytest
from shapely.geometry import Point, box

from gtfs_access import plot_isochrones, plot_ptal_surface
from gtfs_access.plot import _cell_size

matplotlib.use("Agg")


def _grid(points: bool):
    xs, ys = np.meshgrid(np.arange(10) * 100.0, np.arange(8) * 100.0)
    geometry = (
        [Point(x, y) for x, y in zip(xs.ravel(), ys.ravel(), strict=True)]
        if points
        else [
            box(x - 50, y - 50, x + 50, y + 50) for x, y in zip(xs.ravel(), ys.ravel(), strict=True)
        ]
    )
    values = 30 * np.exp(-((xs - 450) ** 2 + (ys - 350) ** 2) / 2e5)
    return gpd.GeoDataFrame(
        {"ai": values.ravel(), "time": values.ravel()}, geometry=geometry, crs=27700
    )


@pytest.mark.parametrize("points", [False, True])
def test_cell_size(points):
    assert _cell_size(_grid(points)) == pytest.approx(100)


@pytest.mark.parametrize("points", [False, True])
def test_surfaces_draw(points):
    grid = _grid(points)
    fig, ax = plot_ptal_surface(grid, attribution="test")
    assert ax.collections  # the filled contours
    fig, ax = plot_isochrones(grid, levels=(0, 10, 20, 30), dark=False)
    assert ax.get_facecolor()[:3] == (1.0, 1.0, 1.0)


def test_cell_size_of_jittered_points():
    grid = _grid(points=True)
    rng = np.random.default_rng(0)
    grid.geometry = grid.geometry.translate(0, 0).apply(
        lambda p: Point(p.x + rng.uniform(-8, 8), p.y + rng.uniform(-8, 8))
    )
    assert _cell_size(grid) == pytest.approx(100, abs=10)
