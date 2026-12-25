"""Functions for creating spatial grids and assigning values to their cells."""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
from shapely.geometry import MultiPolygon, Polygon


def _validate_positive_side_length(side_length: float) -> float:
    side_length = float(side_length)
    if side_length <= 0:
        raise ValueError("side_length must be positive")
    return side_length


def _normalise_study_area(study_area):
    if study_area is None:
        return None
    if isinstance(study_area, (Polygon, MultiPolygon)):
        return study_area
    if hasattr(study_area, "union_all"):
        return study_area.union_all()
    raise TypeError(
        f"study_area must be a Polygon, MultiPolygon, GeoSeries or GeoDataFrame; got {type(study_area).__name__}"
    )


def create_hex_grid(gdf: gpd.GeoDataFrame, side_length: float, study_area=None) -> gpd.GeoDataFrame:
    """Create a hexagonal grid that covers ``gdf`` and, optionally, clip it to ``study_area``.

    Parameters
    ----------
    gdf:
        The GeoDataFrame that provides the CRS and the extent of the grid.
    side_length:
        The length of the side of the hexagons, in the units of the CRS.
    study_area:
        An optional geometry. When provided, only the hexagons that intersect it are kept.
    """
    side_length = _validate_positive_side_length(side_length)
    if gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs=gdf.crs)

    study_area = _normalise_study_area(study_area)
    bounds_source = (
        gpd.GeoSeries([study_area], crs=gdf.crs) if study_area is not None else gdf.geometry
    )
    xmin, ymin, xmax, ymax = bounds_source.total_bounds

    hex_height = math.sqrt(3) * side_length
    hex_width = 2 * side_length
    horizontal_step = 1.5 * side_length
    vertical_step = hex_height

    polygons: list[Polygon] = []
    x = xmin - hex_width
    column = 0
    while x <= xmax + hex_width:
        y_offset = 0.5 * vertical_step if column % 2 else 0.0
        y = ymin - hex_height + y_offset
        while y <= ymax + hex_height:
            angles = [math.radians(angle) for angle in range(0, 360, 60)]
            polygons.append(
                Polygon(
                    (x + side_length * math.cos(angle), y + side_length * math.sin(angle))
                    for angle in angles
                )
            )
            y += vertical_step
        x += horizontal_step
        column += 1

    grid = gpd.GeoDataFrame({"geometry": polygons}, geometry="geometry", crs=gdf.crs)
    if study_area is not None:
        grid = grid.loc[grid.geometry.intersects(study_area)].copy()
    grid["cell_id"] = np.arange(len(grid), dtype=int)
    return grid.reset_index(drop=True)


def create_square_grid(
    gdf: gpd.GeoDataFrame,
    side_length: float = 200,
    study_area=None,
) -> gpd.GeoDataFrame:
    """Create a square grid that covers ``gdf`` and, optionally, clip it to ``study_area``."""
    side_length = _validate_positive_side_length(side_length)
    if gdf.empty:
        return gpd.GeoDataFrame(geometry=[], crs=gdf.crs)

    study_area = _normalise_study_area(study_area)
    bounds_source = (
        gpd.GeoSeries([study_area], crs=gdf.crs) if study_area is not None else gdf.geometry
    )
    xmin, ymin, xmax, ymax = bounds_source.total_bounds

    xs = np.arange(xmin, xmax + side_length, side_length)
    ys = np.arange(ymin, ymax + side_length, side_length)
    polygons = [
        Polygon(
            [(x, y), (x + side_length, y), (x + side_length, y + side_length), (x, y + side_length)]
        )
        for x in xs[:-1]
        for y in ys[:-1]
    ]
    grid = gpd.GeoDataFrame({"geometry": polygons}, geometry="geometry", crs=gdf.crs)
    if study_area is not None:
        grid = grid.loc[grid.geometry.intersects(study_area)].copy()
    grid["cell_id"] = np.arange(len(grid), dtype=int)
    return grid.reset_index(drop=True)


def assign_values_to_grid_cells(
    grid_gdf: gpd.GeoDataFrame,
    other_gdf: gpd.GeoDataFrame,
    value_column: str,
    *,
    fill_empty: bool = True,
) -> gpd.GeoDataFrame:
    """Assign to each grid cell the mean value of the points that it contains.

    ``other_gdf`` should contain point geometries and the column ``value_column``. Optionally,
    the empty cells are assigned the value of the nearest non-empty cell.
    """
    if value_column not in other_gdf.columns:
        raise KeyError(f"{value_column!r} not found in other_gdf")
    grid = grid_gdf.copy()
    if grid.empty:
        grid[value_column] = np.nan
        return grid
    if other_gdf.empty:
        grid[value_column] = np.nan
        return grid

    if grid.crs != other_gdf.crs:
        other_gdf = other_gdf.to_crs(grid.crs)

    joined = gpd.sjoin(
        other_gdf[[value_column, "geometry"]],
        grid[["geometry"]],
        how="inner",
        predicate="intersects",  # "within" would drop points on cell edges
    )
    joined = joined[~joined.index.duplicated(keep="first")]  # a point on a shared edge counts once
    means = joined.groupby("index_right")[value_column].mean()
    grid[value_column] = grid.index.map(means).astype(float)
    if fill_empty:
        grid = fill_grid_from_nearest(grid, value_column)
    return grid


def fill_grid_from_nearest(grid: gpd.GeoDataFrame, column: str) -> gpd.GeoDataFrame:
    """Fill the missing values of ``column`` with the value of the nearest cell that has one."""
    grid = grid.copy()
    if column not in grid:
        raise KeyError(f"{column!r} not found in grid")
    missing = grid[column].isna()
    if not missing.any() or missing.all():
        return grid
    empty = gpd.GeoDataFrame(geometry=grid.loc[missing].geometry.centroid, crs=grid.crs)
    filled = gpd.GeoDataFrame(
        {"_value": grid.loc[~missing, column]}, geometry=grid.loc[~missing].geometry, crs=grid.crs
    )
    nearest = gpd.sjoin_nearest(empty, filled, how="left")
    nearest = nearest[~nearest.index.duplicated(keep="first")]
    grid.loc[missing, column] = nearest["_value"].to_numpy()
    return grid
