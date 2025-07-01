import pandas as pd
import geopandas as gpd

import numpy as np
import matplotlib as mpl
from shapely.geometry import Point, LineString, Polygon
from shapely.wkt import loads
from zipfile import ZipFile, Path
import datetime
import math
import zipfile
import os

def GTFS_to_gpd(companies, crs, input_path, filter_service_strings = [], route_shape_geometries = False, times = []):
    """
    Read GTFS data for multiple companies and return two GeoDataFrames: routes/trips and stops.

    This function imports and processes GTFS files for a list of companies, including filtering by service
    strings, time windows, and optionally creating route geometries using either shapes.txt or stops.
    Aggregates trip data and computes frequencies and average durations per route or service.

    Parameters
    ----------
    companies: list of str
        List of company GTFS base file names (without extension).
    crs: str or dict
        Coordinate Reference System to project the output GeoDataFrames.
    input_path: str
        Directory path where GTFS zip files are located.
    filter_service_strings: list of list of str, optional
        Service strings for filtering trips (e.g. for weekday filtering) for each company.
    route_shape_geometries: bool, optional
        If True, tries to use shapes.txt for geometry; otherwise constructs routes from stops.
    times: list of str, optional
        If provided (length 2), filters stop_times to only those within [times[0], times[1]) (e.g., peak hour).

    Returns
    -------
    routes_gdf: geopandas.GeoDataFrame
        GeoDataFrame with information on routes, their frequencies, and durations.
    stops_gdf: geopandas.GeoDataFrame
        GeoDataFrame with information on stops along those routes.

    Notes
    -----
    - Assumes standard GTFS file structure within zipped archives.
    - Aggregates trip data to report frequency and mean duration, either by route+geometry or route+geometry+service.
    - Stops and routes are reprojected to the given CRS.

    """
    
    trips_dfs = []
    stops_dfs = []
    
    # Loop over each GTFS file in the input list
    for n, company in enumerate(companies):
        print("importing", company)
        gtfs_dict = read_gtfs_zips(input_path+company+".zip")
        
        # Sort the stop_times table and select only the relevant columns from the routes table
        stop_times = gtfs_dict['stop_times'].sort_values(by = ['trip_id','stop_sequence', 'stop_id'])
        
        columns = ['route_id','route_short_name', 'route_long_name', 'route_type']
        routes = gtfs_dict['routes'][columns]
        routes['company'] = company
        
        # Merge the trips and routes tables together and select only the relevant columns from the stop_times and stops tables
        trips = gtfs_dict['trips'].merge(routes, on = 'route_id')
        stop_times = stop_times.merge(trips[['trip_id', 'route_type']], on = 'trip_id')
        stops = gtfs_dict['stops']
        stop_times = stop_times.merge(stops[['geometry', 'stop_id','stop_name']], on = 'stop_id')
        
        # filter within a temporal window
        if len(times) ==  2:
            stop_times = stop_times[(stop_times['arrival_time'] >= times[0]) & (stop_times['arrival_time'] < times[1])]
            trips = trips[trips.trip_id.isin(stop_times.trip_id.unique())]
        
        # filter by details on service (e.g. weekdays only)
        if not filter_service_strings:
            company_filter_strings = []
        else:
            company_filter_strings = filter_service_strings[n]
            
        calendar = gtfs_dict['calendar']
        trips, stop_times = filter_week_days_trips(trips, calendar, stop_times = stop_times, filter_strings = company_filter_strings)            
        trips = assign_duration(trips, stop_times)                              
        
        # If shape geometries, form geometries from the shapes.txt file.
        if (route_shape_geometries) and (not gtfs_dict['shapes'].empty):
            shapes = gtfs_dict['shapes']
            trips = _form_geometries_from_shapes(trips, shapes)
        # Otherwise, form geometries from stops
        else:         
            trips = _form_geometries_from_stops(trips, stop_times)
       
        trips['wkt'] = trips['geometry'].apply(lambda x: x.wkt)
        # Check if 'shape_id' exists in the trips DataFrame columns before including it
        columns_to_include = ['route_id', 'service_id', 'trip_id', 'wkt', 'duration']
        if 'shape_id' in trips.columns:
            columns_to_include.insert(3, 'shape_id')  # Insert 'shape_id' after 'trip_id'
        trips = trips[columns_to_include].copy()
           
        ## Obtaining frequencies:  
        # Aggregate by route and geometry if all trip_ids are unique
        # Implication: Each trip is distinct, so aggregation gives trip frequency per route-geometry
        if len(trips.trip_id.unique()) == len(trips.trip_id):
            trips = trips.groupby(['route_id', 'wkt'], as_index=False).agg({'trip_id': 'count','duration': 'mean'})

        # Aggregate also by service_id if trip_id uniqueness matches service_id uniqueness
        # Implication: Service patterns differ (e.g., weekday vs weekend), so you preserve separate stats for each service type
        elif len(trips.trip_id.unique()) == len(trips.service_id.unique()):
            trips = trips.groupby(['route_id', 'wkt', 'service_id'], as_index=False).agg({'trip_id': 'count','duration': 'mean'})

        # Otherwise, fallback to aggregate by route and geometry
        # Implication: Some trips share trip_ids/service_ids, so only aggregate by route-geometry as fallback
        else:
            trips = trips.groupby(['route_id', 'wkt'], as_index=False).agg({'trip_id': 'count', 'duration': 'mean'})

        trips = trips.merge(routes, on = 'route_id') # reattaching route_type info
        trips['geometry'] = trips.apply(lambda x: loads(x['wkt']), axis = 1)
        trips.drop('wkt', axis = 1, inplace = True)
        trips.rename(columns = {'trip_id' : 'freq'}, inplace = True)
        
        stops_times_tmp = stop_times[['stop_id', 'stop_name', 'geometry', 'route_type']].drop_duplicates(subset=['stop_id', 'route_type'], keep = 'first')
       
        trips_dfs.append(trips)
        stops_dfs.append(stops_times_tmp)

    trips_df = pd.concat(trips_dfs, ignore_index=True)
    stops_df = pd.concat(stops_dfs, ignore_index=True)
      
    routes_gdf = gpd.GeoDataFrame(trips_df, geometry= trips_df['geometry'], crs = 'EPSG:4326')
    routes_gdf = routes_gdf.to_crs(crs)
    routes_gdf['length'] = routes_gdf.geometry.length
    routes_gdf.drop('service_id', inplace = True, axis = 1, errors = 'ignore')
    
    stops_gdf = gpd.GeoDataFrame(stops_df, geometry = stops_df['geometry'], crs = 'EPSG:4326')
    stops_gdf = stops_gdf.to_crs(crs)
    
    return routes_gdf, stops_gdf
    
def GTFS_to_pd(companies, input_path, filter_service_strings = [], times = [], study_area_polygon = None, crs = None):
    """
    Load and aggregate GTFS transit data from multiple providers into pandas DataFrames.

    This function reads GTFS zip files for multiple companies, merges and filters the tables,
    optionally restricts trips and stops by time window and/or geographic area, computes trip
    frequencies at stops, and returns flat (non-geospatial) DataFrames suitable for further
    analysis.

    Parameters
    ----------
    companies : list of str
        List of company names (base names of GTFS .zip files to read).
    input_path : str
        Path to the directory containing GTFS zip files.
    filter_service_strings : list of list of str, optional
        List (per company) of string filters for trip selection (e.g., weekdays only).
    times : list of str, optional
        If provided and length 2, filter stop_times to only those between times[0] and times[1]
        (e.g., ["08:00:00", "09:00:00"]).
    study_area_polygon : shapely.geometry.Polygon, optional
        If provided, restricts trips and stops to those within the given area.
    crs : str or dict, optional
        Target coordinate reference system for output DataFrames (used if polygon filtering).

    Returns
    -------
    trips_df : pandas.DataFrame
        DataFrame of trips, with selected fields and optionally filtered by area/service/time.
    stops_times_df : pandas.DataFrame
        DataFrame of stops with associated frequencies and trip/route metadata.

    Notes
    -----
    - Requires standard GTFS files within each .zip (routes.txt, trips.txt, stops.txt, stop_times.txt, calendar.txt).
    - Frequencies at stops are computed by counting trips per stop, route, and type.
    - Optionally filters to services present in weekdays or custom filters.
    - Output DataFrames are not geospatial (see GTFS_to_gpd for GeoDataFrame output).
    """

    trips_dfs = []
    stops_dfs = []
    
    # Loop over each GTFS file in the input list
    for n, company in enumerate(companies):
        print("importing", company)
        gtfs_dict = read_gtfs_zips(input_path+company+".zip")
        routes = gtfs_dict['routes']
        trips = gtfs_dict['trips']
        calendar = gtfs_dict['calendar']
        stops = gtfs_dict['stops']
        stop_times = gtfs_dict['stop_times']

        stops['geometry'] = gpd.points_from_xy(stops['stop_lon'], stops['stop_lat'])
        
        stop_times['stop_id'] = stop_times['stop_id'].astype(str)
        stop_times = stop_times.sort_values(by = ['trip_id', 'stop_sequence', 'stop_id'])
        
        # peak time: select services
        if len(times) == 2:
            stop_times = stop_times[(stop_times['arrival_time'] >= times[0]) & (stop_times['arrival_time'] < times[1])]
            trips = trips[trips.trip_id.isin(stop_times.trip_id.unique())]            
        
        trips = trips.merge(routes, on = 'route_id')
        stop_times = stop_times.merge(trips[['trip_id','route_id', 'route_type']], on = 'trip_id')
       
        if not filter_service_strings:
            company_filter_strings = []
        else:
            company_filter_strings = filter_service_strings[n]
       
        trips, stop_times = filter_week_days_trips(trips, calendar, stop_times = stop_times, filter_strings = company_filter_strings)                       
        trips = trips[['route_id', 'service_id', 'trip_id', 'route_type']]
        stops = stops[['stop_id', 'stop_name', 'geometry']]   
        stops['stop_id'] = stops['stop_id'].astype(str)
        
        if study_area_polygon is not None:
            trips, stop_times = filter_trips_by_area(trips, stops, stop_times, study_area_polygon, crs)
            trips, stop_times = disregard_one_stop_trips(trips, stop_times) 
        
        stop_times = frequencies_at_stops(stop_times)
        stop_times = stop_times.merge(stops, on = 'stop_id') 
        stop_times = stop_times[['freq', 'route_id', 'route_type', 'stop_id', 'stop_name', 'geometry']]  
        trips['agency'] = company
        stop_times['agency'] = company
            
        trips_dfs.append(trips)
        stops_dfs.append(stop_times)

    trips_df = pd.concat(trips_dfs, ignore_index=True)
    stops_times_df = pd.concat(stops_dfs, ignore_index=True)    
    
    return trips_df, stops_times_df

def read_gtfs_zips(zip_path):
    """
    Read standard GTFS tables from a ZIP archive into pandas DataFrames.

    Parameters
    ----------
    zip_path : str
        Path to the GTFS .zip file.

    Returns
    -------
    dfs : dict of {str: DataFrame}
        Dictionary with keys as table names
        ('routes', 'trips', 'calendar', 'stops', 'stop_times', 'shapes')
        and values as the corresponding DataFrames. If a file is missing in the archive,
        its DataFrame will be empty.
        The 'stops' DataFrame will have an added 'geometry' column of shapely Points if not empty.

    Notes
    -----
    The function attempts to read standard GTFS files. If a file (e.g., 'calendar.txt' or 'shapes.txt')
    is missing, it silently assigns an empty DataFrame for that table.
    """
    dfs = {
        'routes': pd.DataFrame(),
        'trips': pd.DataFrame(),
        'calendar': pd.DataFrame(),
        'stops': pd.DataFrame(),
        'stop_times': pd.DataFrame(),
        'shapes': pd.DataFrame()
    }

    with ZipFile(zip_path) as gtfs_zip:
        for file_name in dfs:
            try:
                dfs[file_name] = pd.read_csv(gtfs_zip.open(file_name + ".txt"), low_memory=False)
            except KeyError:
                dfs[file_name] = pd.DataFrame()

    if not dfs['stops'].empty:
        dfs['stops']['geometry'] = gpd.points_from_xy(dfs['stops']['stop_lon'], dfs['stops']['stop_lat'])

    return dfs

def assign_duration(trips, stop_times):
    """
    Compute and assign the total duration (in minutes) of each trip, and merge as a new column.

    For each trip_id, calculates the difference between its first departure_time and its last arrival_time
    (across all stops and stop sequences). Handles trips that cross midnight.

    Parameters
    ----------
    trips : DataFrame
        GTFS trips DataFrame, must contain 'trip_id'.
    stop_times : DataFrame
        GTFS stop_times DataFrame, must contain 'trip_id', 'departure_time', and 'arrival_time'.

    Returns
    -------
    DataFrame
        The trips DataFrame with a new 'duration' column (in minutes) for each trip.
    """
    stop_times = stop_times.copy()

    def trip_duration(departure_time, arrival_time):
        dh, dm, _ = map(int, departure_time.split(':'))
        ah, am, _ = map(int, arrival_time.split(':'))
        if ah < dh:  # Handles overnight trips
            ah += 24
        return (ah * 60 + am) - (dh * 60 + dm)

    # For each stop on each trip, get first dep and arr
    grouped = stop_times.groupby(['trip_id', 'stop_sequence'], as_index=False).agg({
        'arrival_time': 'first', 'departure_time': 'first'
    })
    grouped = grouped.sort_values(['trip_id', 'stop_sequence'])
    # For each trip, get first departure and last arrival
    times = pd.concat([
        grouped.groupby('trip_id', as_index=False).first(),
        grouped.groupby('trip_id', as_index=False).last()
    ]).sort_values(['trip_id', 'stop_sequence'])

    times_sy = times.groupby('trip_id', as_index=False).agg({
        'departure_time': 'first',
        'arrival_time': lambda x: x.iloc[1] if len(x) > 1 else x.iloc[0]
    })
    times_sy['duration'] = times_sy.apply(lambda row: trip_duration(row.departure_time, row.arrival_time), axis=1)
    trips = trips.merge(times_sy[['duration', 'trip_id']], on='trip_id')
    return trips

def _form_geometries_from_stops(trips, stop_times):
    """
    Construct route geometries for each trip by connecting stop coordinates in stop_times.

    Parameters
    ----------
    trips : pandas.DataFrame
        DataFrame with at least a 'trip_id' column.
    stop_times : pandas.DataFrame
        DataFrame with 'trip_id', 'stop_sequence', and 'geometry' (Point) columns.

    Returns
    -------
    trips : pandas.DataFrame
        The input DataFrame with an added 'geometry' column (LineString for each trip).
    """
   
    stop_times_shapes = stop_times[['trip_id', 'stop_sequence', 'geometry']].copy()
    stop_times_shapes = stop_times_shapes.sort_values(by = ['trip_id', 'stop_sequence'])
    grouped = stop_times_shapes.groupby('trip_id', as_index = False).agg({'geometry': list})
    grouped = grouped[grouped.geometry.str.len() > 1]
    grouped['geometry'] = [LineString(point) for point in grouped['geometry']]
    trips = trips.merge(grouped, on = 'trip_id')
    return trips
    
def _form_geometries_from_shapes(trips, shapes):   
    """
    Construct route geometries for each shape_id using points from shapes.txt.

    Parameters
    ----------
    trips : pandas.DataFrame
        DataFrame with at least a 'shape_id' column.
    shapes : pandas.DataFrame
        DataFrame with 'shape_id', 'shape_pt_lat', 'shape_pt_lon', and 'shape_pt_sequence' columns.

    Returns
    -------
    trips : pandas.DataFrame
        The input DataFrame with an added 'geometry' column (LineString for each shape_id).
    """
    shapes['geometry'] = gpd.points_from_xy(shapes['shape_pt_lon'], shapes['shape_pt_lat'])
    shapes = shapes.sort_values(by = ['shape_id', 'shape_pt_sequence'])
    grouped = shapes.groupby('shape_id', as_index = False).agg({'geometry': list})
    grouped['geometry'] = [LineString(point) for point in grouped['geometry']]
    trips = trips.merge(grouped, on = 'shape_id')
    return trips
       
def filter_week_days_trips(trips, calendar = pd.DataFrame(), stop_times = None, filter_strings = []):
    """
    Filter GTFS trips and stop_times based on calendar (weekday) information or service string filters.

    Parameters
    ----------
    trips : pandas.DataFrame
        DataFrame with GTFS trip information (must include 'service_id', 'trip_id', 'route_type').
    calendar : pandas.DataFrame, optional
        DataFrame with GTFS calendar.txt info; used for weekday filtering (default: empty DataFrame).
    stop_times : pandas.DataFrame or None, optional
        DataFrame with stop_times info, filtered to match selected trips (default: None).
    filter_strings : list of str or list of list of str, optional
        List of regex strings to filter trip_ids (e.g., to select only certain patterns/services).

    Returns
    -------
    filtered_trips : pandas.DataFrame
        Filtered trips DataFrame.
    filtered_stop_times : pandas.DataFrame or None
        Filtered stop_times DataFrame (or None if not provided).

    Notes
    -----
    - If calendar is provided and has data, filters to services running on Wednesday (weekday).
    - If filter_strings is provided, filters trips and stop_times using provided strings per route_type.
    - Otherwise, returns input trips and stop_times unchanged.
    """

    if len(calendar) > 0:   
        week_services = calendar[calendar.wednesday == 1].service_id.unique()
        return trips[trips.service_id.isin(week_services)], stop_times
    elif not filter_strings:  
        return trips, stop_times
    elif len(filter_strings)>0:
        trips = trips.sort_values(by = 'route_type', ascending = True)
        route_types = trips.route_type.unique()
        ids = []
        for n, route_type in enumerate(route_types):
            stop_times_filter = stop_times[stop_times.route_type == route_type].copy()
            mask = stop_times_filter['trip_id'].astype(str).str.contains('|'.join(filter_strings[n]), case=False)
            stop_times_filter = stop_times_filter[mask]
            ids.extend(list(stop_times_filter.trip_id.unique()))
        
        return trips[trips.trip_id.isin(ids)], stop_times[stop_times.trip_id.isin(ids)]
    
    return trips, stop_times

def frequencies_at_stops(stop_times):
    """
    Compute the frequency of trips serving each stop for every route and route type.

    Parameters
    ----------
    stop_times : pandas.DataFrame
        DataFrame containing at least 'stop_id', 'route_id', 'route_type', and 'trip_id' columns.

    Returns
    -------
    groups : pandas.DataFrame
        DataFrame with columns ['stop_id', 'route_id', 'route_type', 'freq'] where 'freq' is
        the number of trips (i.e., stop occurrences) for each stop/route/route_type combination.
    """
    groups = stop_times.groupby(['stop_id', 'route_id', 'route_type'], as_index=False)[['trip_id']].count()
    groups.rename(columns={'trip_id': "freq"}, inplace=True)
    return groups

def disregard_one_stop_trips(trips, stop_times):
    """
    Remove all trips that have only one stop within the area of interest.

    Parameters
    ----------
    trips : pd.DataFrame
        DataFrame of GTFS trips.
    stop_times : pd.DataFrame
        DataFrame of stop_times, already filtered to the relevant area.

    Returns
    -------
    trips : pd.DataFrame
        Only trips with at least two stops in the area.
    stop_times : pd.DataFrame
        Corresponding stop_times for those trips.
    """
    one_stop_trip_ids = (
        stop_times.groupby('trip_id').size().eq(1)
        .reset_index(name='count')
        .query('count')
        .trip_id.unique()
    )
    stop_times = stop_times[~stop_times.trip_id.isin(one_stop_trip_ids)]
    trips = trips[trips.trip_id.isin(stop_times.trip_id.unique())]
    return trips, stop_times

def filter_trips_by_area(trips, stops, stop_times, study_area_polygon, crs):
    """
    Restrict trips and stop_times to those stops that fall within a given polygon.

    Parameters
    ----------
    trips : pd.DataFrame
        GTFS trips DataFrame.
    stops : pd.DataFrame
        Stops DataFrame, with 'geometry' column.
    stop_times : pd.DataFrame
        stop_times DataFrame.
    study_area_polygon : shapely.geometry.Polygon
        Polygon defining the area of interest.
    crs : str or dict
        Target CRS for the spatial filter.

    Returns
    -------
    trips : pd.DataFrame
        Trips with at least one stop in the area.
    stop_times : pd.DataFrame
        stop_times referencing only those stops in the area.
    """
    stops_gdf = gpd.GeoDataFrame(stops, geometry=stops['geometry'], crs='EPSG:4326')
    stops_gdf = stops_gdf.to_crs(crs)
    stops_gdf = stops_gdf[stops_gdf.geometry.within(study_area_polygon)]
    stop_times = stop_times[stop_times.stop_id.isin(stops_gdf.stop_id.unique())]
    trips = trips[trips.trip_id.isin(stop_times.trip_id.unique())].copy()
    return trips, stop_times

def split_routes_at_stops(routes_gdf):
    """
    Split each route in a GeoDataFrame into its individual segments between consecutive stops.

    Parameters
    ----------
    routes_gdf : geopandas.GeoDataFrame
        GeoDataFrame where each row contains a LineString route geometry (typically created from ordered stops).

    Returns
    -------
    routes_gdf_split : geopandas.GeoDataFrame
        GeoDataFrame where each row is a segment (LineString) between two consecutive stops along the original routes.
        All original route attributes are retained for each segment.

    Notes
    -----
    - Useful for analysis of per-segment route characteristics (e.g., segment lengths, intersections, overlaps).
    - The returned GeoDataFrame has as many rows as there are pairs of consecutive coordinates in all routes.
    """
    
    routes_gdf['route_length'] = routes_gdf.geometry.length

    def split_route_at_stops(row):
        coords = list(row['geometry'].coords)
        segments = [LineString([coords[i], coords[i+1]]) for i in range(len(coords)-1)]
        to_populate = [row] * len(segments)
        df = pd.DataFrame(to_populate, columns=routes_gdf.columns)
        df['geometry'] = segments
        return df

    routes_gdfs = routes_gdf.apply(lambda row: split_route_at_stops(row), axis=1)
    routes_df_split = pd.concat(list(routes_gdfs), ignore_index=True)
    routes_gdf_split = gpd.GeoDataFrame(data=routes_df_split, geometry='geometry', crs=routes_gdf.crs)
    routes_gdf_split['length'] = routes_gdf_split['geometry'].length
    # time cost in minutes
    routes_gdf_split['time'] = routes_gdf_split['length']*routes_gdf_split['duration']/routes_gdf_split['route_length']
    
    return routes_gdf_split