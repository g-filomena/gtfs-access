import pandas as pd
import geopandas as gpd

import numpy as np
from shapely.geometry import Point, Polygon
from cityImage.utilities import min_distance_geometry_gdf
import math
  
def create_hex_grid(gdf, study_area, side_length):
    """
    Generate a hexagonal grid (as GeoDataFrame) clipped to a target area.

    Parameters
    ----------
    gdf : GeoDataFrame
        Input GeoDataFrame used only to extract the CRS and total bounds for grid coverage.
    study_area : shapely Polygon or MultiPolygon or GeoSeries
        Geometry to which the grid cells will be clipped (only hexes that intersect this area are retained).
    side_length : float
        The length of each hexagon side (in the units of the CRS, e.g., meters).
    
    Returns
    -------
    grid_gdf : GeoDataFrame
        GeoDataFrame of hexagonal polygons, CRS-matched to input, clipped to `study_area`.
        Only hexagons intersecting the `study_area` geometry are included.
    """
    xmin, ymin, xmax, ymax = gdf.total_bounds
    height = int(side_length * np.sqrt(3))
    width = side_length*2

    cols = list(range(int(np.floor(xmin)), int(np.ceil(xmax)), width))
    rows = list(range(int(np.floor(ymin)), int(np.ceil(ymax)), height))
    rows.reverse()
    polygons = []
    odd = False

    to_reach = cols[-1]
    x = cols[0]
    
    def _create_hexagon(side_length, x, y):
        """
        Create a regular hexagon centered on (x, y).
        """
        angles = [math.radians(a) for a in range(0, 360, 60)]
        points = [
            (x + side_length * math.cos(angle), y + side_length * math.sin(angle))
            for angle in angles
        ]
        return Polygon(points)
    
    while (x < to_reach):
        if odd: 
            x = x-side_length/2
        for y in rows:
            if odd: 
                y = y-height/2
            centroid = Polygon([(x,y), (x+side_length, y), (x+side_length, y-side_length), (x, y-side_length)]).centroid       
            polygons.append(_create_hexagon(side_length, centroid.coords[0][0], centroid.coords[0][1] ))
        if odd: 
            x = x + width-side_length/2
        else: x = x+width
        odd = not odd

    grid_gdf = gpd.GeoDataFrame({'geometry':polygons}, crs = gdf.crs)
    return grid_gdf[grid_gdf.geometry.intersects(study_area)] 
    
def create_grid_squares(gdf, side_length=200):
    """
    Create a grid of squares covering a GeoDataFrame's extent.

    Parameters
    ----------
    gdf : GeoDataFrame
        Input geometry to define the extent.
    side_length : float
        Length of the square's edge.

    Returns
    -------
    grid : GeoDataFrame
        The resulting grid of squares.
    """
    xmin, ymin, xmax, ymax = gdf.total_bounds
    rows = int(np.ceil((ymax - ymin) / side_length))
    cols = int(np.ceil((xmax - xmin) / side_length))
    x_leftOrigin = xmin
    x_rightOrigin = xmin + side_length
    y_topOrigin = ymax
    y_bottomOrigin = ymax - side_length
    polygons = []
    
    for i in range(cols):
        y_top = y_topOrigin
        y_bottom = y_bottomOrigin
        for j in range(rows):
            polygons.append(Polygon([(x_leftOrigin, y_top), (x_rightOrigin, y_top), (x_rightOrigin, y_bottom),
                                     (x_leftOrigin, y_bottom)]))
            y_top = y_top - side_length
            y_bottom = y_bottom - side_length
        x_leftOrigin = x_leftOrigin + side_length
        x_rightOrigin = x_rightOrigin + side_length
        
    grid_gdf = gpd.GeoDataFrame({'geometry': polygons}, crs=gdf.crs)
    return grid_gdf[grid_gdf.geometry.intersects(study_area)]
           
def assign_values_to_grid_cells_fromGDF(grid_gdf, other_gdf, value_column_name):
    """
    Assign the average of a node attribute to each hexagon in a hexagonal grid.
    For each hexagon, computes the mean of `value_column_name` for all nodes contained within that hexagon.
    
    Parameters
    ----------
    grid_gdf : GeoDataFrame
        GeoDataFrame of hexagonal cells (polygons).
    other_gdf : GeoDataFrame
        GeoDataFrame of Point geometric features, each with a value in `value_column_name`.
    value_column_name : str
        Name of the column in other_gdf whose values to average.
    
    Returns
    -------
    GeoDataFrame
        The input hexagons_gdf with a new/updated column containing the average value.
    """
    # Initialize column
    grid_gdf[value_column_name] = float("nan")
    sindex = other_gdf.sindex

    def _compute_average_value(hexagon):
        possible_matches_indexes = list(sindex.intersection(hexagon.geometry.bounds))
        possible_matches = other_gdf.iloc[possible_matches_indexes]
        matches = possible_matches[possible_matches.geometry.within(hexagon.geometry)]
        if len(matches) == 0:
            return float("nan")
        return matches[value_column_name].mean()

    grid_gdf[value_column_name] = grid_gdf.apply(_compute_average_value, axis=1)
    grid_gdf = _fill_grid(grid_gdf, value_column_name)
    return grid_gdf
   
def _fill_grid(grid, column):
    """
    Fill missing values in a grid by assigning each empty cell the value of the nearest non-empty cell.
    
    Parameters
    ----------
    grid : GeoDataFrame
        GeoDataFrame with cells (e.g., polygons) and possibly missing values in `column`.
    column : str
        Name of the column to fill.
    
    Returns
    -------
    GeoDataFrame
        The grid with missing values filled from nearest cell.
    """
    grid = grid.copy()
    not_empty = grid[~grid[column].isna()]
    empty = grid[grid[column].isna()]

    # For each empty cell, assign value from the nearest non-empty cell
    empty[column] = empty.geometry.apply(lambda row: not_empty.loc[min_distance_geometry_gdf(row, not_empty)[1], column])
    grid.loc[grid[column].isna(), column] = empty[column]
    return grid
