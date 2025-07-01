import geopandas as gpd, networkx as nx, numpy as np
from tqdm import tqdm, tqdm_pandas
import cityImage as ci

from .routing import walking_time_to_stops, from_nx_to_igraph
from .multiLayer import multiGraph_fromGDF
tqdm.pandas()

def compute_ptal(nodes_gdf, edges_gdf, grid_gdf, stops_gdf, ptal_params = {'max_dist_bus': 500, 'max_dist_tram': 600, 'max_dist_metro' : 1000, 'max_dist_rail': 1500, 
                'walking_speed': 4000}, route_types_to_disregard = [], routeIDs_to_disregard = []):
    """
    Compute the Public Transport Accessibility Level (PTAL) for each cell of a grid.

    Parameters
    ----------
    nodes_gdf : GeoDataFrame
        Network nodes.
    edges_gdf : GeoDataFrame
        Network edges (with 'length' column).
    grid_gdf : GeoDataFrame
        Grid to aggregate accessibility (should have polygon geometries).
    stops_gdf : GeoDataFrame
        Public transport stops, with route information and frequency.
    ptal_params : dict, optional
        Parameters for distance and walking speed thresholds.
    route_types_to_disregard : list, optional
        List of route_type codes to exclude.
    routeIDs_to_disregard : list, optional
        List of route_id values to exclude.

    Returns
    -------
    grid_gdf : GeoDataFrame
        The input grid GeoDataFrame with an additional column 'ix', representing the computed PTAL index 
        (Public Transport Accessibility Level) for each grid cell. The index reflects the level of public 
        transport accessibility at each cell, based on walking time to stops, waiting times, and service frequencies.
    """
  
    grid_gdf = grid_gdf.copy()
    stops_gdf = stops_gdf.copy()
    
    ig_graph, stops_gdf, grid_gdf = _prepare_network_for_PTAL(nodes_gdf, edges_gdf, stops_gdf, grid_gdf)
    stops_gdf['wTime'] = 0.0
    
    walking_speed = ptal_params['walking_speed']
    threshold_bus = ptal_params['max_dist_bus']*60/walking_speed
    threshold_tram = ptal_params['max_dist_tram']*60/walking_speed
    threshold_metro = ptal_params['max_dist_metro']*60/walking_speed
    threshold_rail = ptal_params['max_dist_rail']*60/walking_speed
    cutoff = ptal_params['max_dist_rail']*2
    
    # Calculating waiting time parameters for PTAL
    # 'k' = penalty time based on route type:
    # 2 minutes for railway (route_type == 3), 0.7 minutes for bus and other modes
    stops_gdf['k'] = [2 if route_type == 3 else 0.7 for route_type in stops_gdf['route_type']]

    # 'swt' = Scheduled Waiting Time:
    # theoretical average waiting time at the stop, calculated as half of the service headway (in minutes)
    # 0.5 * (60 / frequency per hour). If frequency is 0, replace with NaN to avoid division by zero
    stops_gdf['swt'] = 0.5 * (60 / stops_gdf['freq'].replace(0, np.nan))

    # 'awt' = Average Waiting Time:
    # effective average waiting time, as the sum of scheduled waiting time ('swt') and penalty ('k')
    stops_gdf['awt'] = stops_gdf['swt'] + stops_gdf['k']


    if route_types_to_disregard:
        stops_gdf = stops_gdf[~stops_gdf.route_type.isin(route_types_to_disregard)]
    if routeIDs_to_disregard:
        stops_gdf = stops_gdf[~stops_gdf.route_id.isin(routeIDs_to_disregard)]
    
    pt_stops_sindex = stops_gdf.sindex  
    
    def _compute_ptal_at_cell(centroid, centroid_nodeID):
        buffer = centroid.buffer(cutoff)
        possible_pt_stops_index = list(pt_stops_sindex.intersection(buffer.bounds))
        matches = stops_gdf.iloc[possible_pt_stops_index].copy()    
        
        if len(matches) < 1:
            return np.nan
        
        matches = matches.drop_duplicates(subset=['route_id', 'stop_id'], keep='first').reset_index(drop=True)
        targets = matches['node'].unique()
        walking_times = walking_time_to_stops(ig_graph, source = centroid_nodeID, stop_nodes = targets)     
        matches['wTime'] = matches['node'].map(walking_times)
        matches['tat'] = matches['awt'] + matches['wTime']
        matches = matches.sort_values(by=['stop_id', 'route_id', 'wTime'])
        matches['edf'] = 30/matches['tat']   
        
        # considering trams as buses
        bus_condition = ((matches.route_type == 3) & (matches.wTime <= threshold_bus))
        tram_condition = ((matches.route_type == 0) & (matches.wTime <= threshold_tram))
        metro_condition = ((matches.route_type == 1) & (matches.wTime <= threshold_metro))
        train_condition = ((matches.route_type == 2) & (matches.wTime <= threshold_rail))
        
        matches = matches[bus_condition | tram_condition | metro_condition | train_condition]
        accessibility_index = 0.0
        groups = matches.groupby('route_type')
        
        for _, group in groups:
            group = group.sort_values(by='edf', ascending=False).reset_index(drop=True)
            if len(group) > 1:
                highest_edf = group.iloc[0]['edf']
                accessibility_index += highest_edf + 0.5 * group.iloc[1:]['edf'].sum()
            elif len(group) == 1:
                accessibility_index += group.iloc[0]['edf']
        
        return accessibility_index
        
    ptal_series = grid_gdf.progress_apply(lambda row: _compute_ptal_at_cell(row.centroid, row.node), axis = 1)
    ptal_series.index = grid_gdf.index    
    grid_gdf['ix'] = ptal_series
    return grid_gdf
    
def _prepare_network_for_PTAL(nodes_gdf, edges_gdf, stops_gdf, grid_gdf):
    """
    Prepare network data for PTAL (Public Transport Accessibility Level) computation.

    This function standardizes node/edge indices, computes edge lengths, assigns each transit stop and grid cell centroid to its nearest network node, 
    and builds an igraph network for shortest-path computations.

    Parameters
    ----------
    nodes_gdf : GeoDataFrame
        GeoDataFrame of network nodes (must have a unique 'nodeID' column).
    edges_gdf : GeoDataFrame
        GeoDataFrame of network edges, connecting nodes (must have 'geometry' as LineString and 'nodeID' references).
    stops_gdf : GeoDataFrame
        GeoDataFrame of transit stops (must have 'geometry' as Point).
    grid_gdf : GeoDataFrame
        GeoDataFrame of grid cells (must have 'geometry' as Polygon).

    Returns
    -------
    ig_graph : igraph.Graph
        igraph network object built from the input network, ready for shortest-path or isochrone analysis.
    stops_gdf : GeoDataFrame
        Transit stops with an added 'node' column, indicating the nearest network node ID for each stop.
    grid_gdf : GeoDataFrame
        Grid cells with added 'centroid' and 'node' columns: centroid as Point, and 'node' as the nearest network node ID.
    """
    
    nodes_gdf, edges_gdf = ci.reset_index_graph_gdfs(nodes_gdf, edges_gdf, nodeID = "nodeID", edgeID = "edgeID")
    edges_gdf['length'] = edges_gdf.geometry.length
    graph = multiGraph_fromGDF(nodes_gdf, edges_gdf, 'nodeID')
    stops_gdf['node'] = stops_gdf.geometry.apply(lambda row: ci.min_distance_geometry_gdf(row, nodes_gdf)[1])
    
    grid_gdf['centroid'] = grid_gdf['geometry'].centroid
    grid_gdf['node'] = grid_gdf.centroid.apply(lambda row: ci.min_distance_geometry_gdf(row, nodes_gdf)[1])
    ig_graph = from_nx_to_igraph(graph, weight = 'length')
    
    return ig_graph, stops_gdf, grid_gdf
    