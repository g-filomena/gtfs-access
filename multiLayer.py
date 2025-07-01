import pandas as pd
import geopandas as gpd
import numpy as np
import networkx as nx
import cityImage as ci
from shapely.geometry import Point, LineString
from shapely.errors import ShapelyDeprecationWarning

from .gtfs import split_routes_at_stops
import warnings
warnings.filterwarnings("ignore", category=ShapelyDeprecationWarning) 

def create_multiplex_gdfs(nodes_gdf_ped, edges_gdf_ped, routes_gdf, Zs, layer_labels, transfer_distances, study_area, walking_speed=4000, index_ped_network=0):
    """
    Build a multiplex network from pedestrian and public transport layers.

    Parameters
    ----------
    nodes_gdf_ped : GeoDataFrame
        GeoDataFrame of pedestrian nodes.
    edges_gdf_ped : GeoDataFrame
        GeoDataFrame of pedestrian edges.
    routes_gdf : GeoDataFrame
        GeoDataFrame containing all public transport route segments, with 'route_type'.
    study_area : shapely Polygon or MultiPolygon
        Study area for clipping non-main layers.
    Zs : list or array-like
        Z-coordinates for layers (height/elevation).
    layer_labels : list
        Labels identifying each network layer.
    transfer_distances : dict
        Dictionary specifying allowed transfer distances between layers.
    walking_speed : float, optional
        Walking Speed (m/h). Default is 4000.
    index_ped_network : int, optional
        Index of the pedestrian network layer (default is 0).

    Returns
    -------
    multiplex_nodes : GeoDataFrame
        All multiplex nodes with merged attributes and multiplex node IDs.
    multiplex_edges : GeoDataFrame
        All multiplex edges, including transfer links, with time attributes.
    """
   
    edges_gdf_ped['length'] = edges_gdf_ped.geometry.length
    #time cost in minutes
    edges_gdf_ped['time'] = edges_gdf_ped.geometry.length * 60/ walking_speed
    nodes_gdf_ped['layer'] = 'ped'
    edges_gdf_ped['layer'] = 'ped'
    
    split_routes_gdf = split_routes_at_stops(routes_gdf)
    nodes_gdfs, edges_gdfs = _prepare_network_layers(nodes_gdf_ped, edges_gdf_ped, split_routes_gdf, study_area, index_ped_network=index_ped_network)
    # Assign Z and multiplex node IDs  
    nodes_gdfs, edges_gdfs = _assign_z_coordinates(nodes_gdfs, edges_gdfs, layer_labels, Zs, False)
 
    for n, nodes_gdf in enumerate(nodes_gdfs):
        nodes_gdf.index = nodes_gdf['nodeID']
        if n == index_ped_network:
            nodes_gdf['m_nodeID'] = nodes_gdf.index
        else:
            nodes_gdf['m_nodeID'] = nodes_gdf.index + nodes_gdfs[n - 1]['m_nodeID'].max() + 1
        nodes_gdfs[n] = nodes_gdf


    # Prepare empty output frames
    multiplex_nodes = pd.DataFrame(columns=nodes_gdfs[0][['x', 'y', 'z', 'geometry', 'nodeID', 'm_nodeID', 'layer']].columns)
    multiplex_edges = pd.DataFrame(columns=edges_gdfs[0][['u', 'v', 'geometry', 'length', 'layer']].columns)

    # Create inter-layer links
    multiplex_edges = _create_inter_layer_links(nodes_gdfs, index_ped_network = index_ped_network, transfer_distances=transfer_distances)
    multiplex_edges['time'] = multiplex_edges['length'] * 60 / walking_speed
    
    # Remap node IDs on edges
    multiplex_nodes, multiplex_edges = _assign_multiplex_nodesID_to_edges(nodes_gdfs, edges_gdfs, multiplex_edges, index_ped_network)

    # Drop unneeded columns (if present)
    for col in ['nodeID', 'coordinates', 'height']:
        if col in multiplex_nodes.columns:
            multiplex_nodes.drop(col, axis=1, inplace=True)

    # Reset index
    multiplex_nodes, multiplex_edges = ci.reset_index_graph_gdfs(multiplex_nodes, multiplex_edges, nodeID="m_nodeID", edgeID = "edgeID")
    multiplex_edges = waiting_time(multiplex_nodes, multiplex_edges, one_direction = True)
    return multiplex_nodes, multiplex_edges

def _prepare_network_layers(nodes_gdf_ped, edges_gdf_ped, split_routes_gdf, polygon, index_ped_network=0):
    """
    Prepare lists of nodes and edges GeoDataFrames for each network layer, including clipping.

    Parameters
    ----------
    nodes_gdf_ped : GeoDataFrame
        Pedestrian nodes GeoDataFrame.
    edges_gdf_ped : GeoDataFrame
        Pedestrian edges GeoDataFrame.
    split_routes_gdf : GeoDataFrame
        All split route segments with 'route_type'.
    polygon : shapely Polygon or MultiPolygon
        Study area for clipping (applied to all but main network).
    index_ped_network : int, optional
        Index of the pedestrian network layer (default is 0).

    Returns
    -------
    nodes_gdfs : list of GeoDataFrame
        List of nodes GeoDataFrames, one per layer.
    edges_gdfs : list of GeoDataFrame
        List of edges GeoDataFrames, one per layer.
    """
    
    nodes_gdfs = [nodes_gdf_ped]
    edges_gdfs = [edges_gdf_ped]
    layers = split_routes_gdf.sort_values(by='route_type')['route_type'].unique()

    for layer in layers:
        edges_gdf = split_routes_gdf[split_routes_gdf.route_type == layer].copy()
        nodes_gdf = ci.obtain_nodes_gdf(edges_gdf, nodes_gdf_ped.crs)
        nodes_gdf, edges_gdf = ci.join_nodes_edges_by_coordinates(nodes_gdf, edges_gdf)
        nodes_gdfs.append(nodes_gdf)
        edges_gdfs.append(edges_gdf)

    nodes_gdfs, edges_gdfs = _clip_nodes_and_edges_to_polygon(nodes_gdfs, edges_gdfs, polygon, index_ped_network=index_ped_network)
    return nodes_gdfs, edges_gdfs

def _clip_nodes_and_edges_to_polygon(nodes_gdfs, edges_gdfs, polygon, index_ped_network=0):
    """
    Clip nodes and remove orphaned edges outside a polygon for each layer except the main network.

    Parameters
    ----------
    nodes_gdfs : list of GeoDataFrame
        Nodes for each layer.
    edges_gdfs : list of GeoDataFrame
        Edges for each layer.
    polygon : shapely Polygon or MultiPolygon
        Area to which non-main layers will be clipped.
    index_ped_network : int, optional
        Index of the pedestrian network layer (default is 0).
    Returns
    -------
    nodes_gdfs : list of GeoDataFrame
        Updated nodes GeoDataFrames (clipped).
    edges_gdfs : list of GeoDataFrame
        Updated edges GeoDataFrames (orphaned edges removed).
    """
    
    bbox = polygon.bounds
    for n, nodes_gdf in enumerate(nodes_gdfs):
        
        if n == index_ped_network:
            continue
            
        sindex = nodes_gdf.sindex
        possible_matches_index = list(sindex.intersection(bbox))
        possible_matches = nodes_gdf.iloc[possible_matches_index]
        nodes_gdf_clipped = nodes_gdf[nodes_gdf.within(polygon)]
        nodeIDs = nodes_gdf_clipped.nodeID.unique()
        edges_gdf = edges_gdfs[n]
        edges_gdf = edges_gdf[(edges_gdf.u.isin(nodeIDs)) & (edges_gdf.v.isin(nodeIDs))]
        nodes_gdfs[n] = nodes_gdf_clipped
        edges_gdfs[n] = edges_gdf
    
    return nodes_gdfs, edges_gdfs

def _assign_z_coordinates(nodes_gdfs, edges_gdfs, layer_labels, Zs, keep_same_vertexes_edges=False):
    """
    Assigns z-coordinates and layer labels to lists of node and edge GeoDataFrames.
    Optionally removes duplicate edges between the same node pairs unless keep_same_vertexes_edges=True.

    Parameters
    ----------
    nodes_gdfs : list of GeoDataFrame
        List of node GeoDataFrames (one per layer).
    edges_gdfs : list of GeoDataFrame
        List of edge GeoDataFrames (one per layer).
    layer_labels : list of str
        Labels to assign to each layer (e.g., ['pedestrian', 'bus', ...]).
    Zs : list of float
        Z-coordinate values to assign to each layer.
    keep_same_vertexes_edges : bool, optional
        If False (default), removes duplicate edges between same node pairs within each layer.
        If True, keeps all edges (including parallel edges).

    Returns
    -------
    nodes_gdfs : list of GeoDataFrame
        Updated list of node GeoDataFrames with 'z' and 'layer' columns.
    edges_gdfs : list of GeoDataFrame
        Updated list of edge GeoDataFrames with 'layer' column and deduplicated edges if requested.
    """
    
    for n, (nodes_gdf, edges_gdf) in enumerate(zip(nodes_gdfs, edges_gdfs)):
        nodes_gdf = nodes_gdf.copy()
        edges_gdf = edges_gdf.copy()

        # Assign Z and layer
        nodes_gdf['z'] = Zs[n]
        nodes_gdf['layer'] = layer_labels[n]
        edges_gdf['layer'] = layer_labels[n]

        # Update 3D geometries
        nodes_gdf['geometry'] = nodes_gdf.geometry.apply(lambda pt: Point(pt.x, pt.y, Zs[n]))
        edges_gdf['geometry'] = edges_gdf.geometry.apply(lambda line: LineString([(x, y, Zs[n]) for x, y, *_ in line.coords]))

        nodes_gdfs[n] = nodes_gdf
        edges_gdfs[n] = edges_gdf

    return nodes_gdfs, edges_gdfs

def _create_inter_layer_links(nodes_gdfs, index_ped_network, transfer_distances):
    """
    Create inter-layer edges connecting each node in non-main layers to its closest node in the main network.
    These edges represent possible transfers between layers in a multiplex network.

    Parameters
    ----------
    nodes_gdfs : list of GeoDataFrame
        List of node GeoDataFrames, one per layer.
    index_ped_network : int
        Index of the pedestrian network layer (to which other layers connect).
    transfer_distances : list of float
        List of transfer (penalty) distances for each layer (same length as nodes_gdfs).

    Returns
    -------
    pd.DataFrame
        DataFrame of inter-layer edges with columns: u, v, geometry, length, layer, key.
    """
    edges_list = []
    nodes_main_network = nodes_gdfs[index_ped_network].copy()

    for n, nodes_gdf in enumerate(nodes_gdfs):
        if n == index_ped_network:
            continue

        nodes_gdf = nodes_gdf.copy()
        # Find nearest node in the main network for each node in the current layer
        dist = [ci.min_distance_geometry_gdf(node_geometry, nodes_main_network) for node_geometry in nodes_gdf.geometry]
        # dist: list of tuples (distance, index of main network node)
        nodes_gdf[['dist', 'id_main']] = pd.DataFrame(dist, index=nodes_gdf.index)

        uID = nodes_main_network.loc[nodes_gdf['id_main'], 'm_nodeID'].values
        vID = nodes_gdf['m_nodeID'].values
        dists = nodes_gdf['dist'].values + transfer_distances[n]

        # Create inter-layer LineStrings
        fictitious_lines = [
            LineString([nodes_main_network.loc[id_main].geometry, geo])
            for id_main, geo in zip(nodes_gdf['id_main'], nodes_gdf.geometry)
        ]

        multiplex_data = {
            'u': uID,
            'v': vID,
            'geometry': fictitious_lines,
            'length': dists,
            'layer': ['inter_layer'] * len(fictitious_lines),
            'key': [0] * len(fictitious_lines),
        }
        edges_list.append(pd.DataFrame(multiplex_data))

    if edges_list:
        return pd.concat(edges_list, ignore_index=True)
    else:
        return pd.DataFrame(columns=['u', 'v', 'geometry', 'length', 'layer', 'key'])

def multiGraph_fromGDF(nodes_gdf, edges_gdf, nodeIDcolumn):
    """
    Build a NetworkX.MultiGraph from node and edge GeoDataFrames.

    Parameters
    ----------
    nodes_gdf : GeoDataFrame
        Point GeoDataFrame with node information.
    edges_gdf : GeoDataFrame
        LineString GeoDataFrame with edge information (must have 'u', 'v', and preferably 'key').
    nodeIDcolumn : str
        Column name for unique node identifiers.

    Returns
    -------
    Mg : networkx.MultiGraph
        The constructed multigraph.
    """
    nodes_gdf = nodes_gdf.set_index(nodeIDcolumn, drop=False, inplace=False)
    nodes_gdf.index.name = None
    
    Mg = nx.MultiGraph()   
    Mg.add_nodes_from(nodes_gdf.index)
    attributes = nodes_gdf.to_dict()
      
    for attribute_name in nodes_gdf.columns:
        if nodes_gdf[attribute_name].apply(lambda x: isinstance(x, list)).any(): 
            continue 
        attribute_values = {k: v for k, v in attributes[attribute_name].items() if pd.notnull(v)}
        nx.set_node_attributes(Mg, name=attribute_name, values=attribute_values)

    edge_columns = set(edges_gdf.columns)
    has_key = 'key' in edge_columns

    for row in edges_gdf.itertuples():
        attrs = {label: value for label, value in row._asdict().items() if (label not in ['u', 'v', 'key']) and (isinstance(value, list) or pd.notnull(value))}
        if has_key:
            Mg.add_edge(row.u, row.v, key=row.key, **attrs)
        else:
            Mg.add_edge(row.u, row.v, **attrs)
      
    return Mg

def _assign_multiplex_nodesID_to_edges(nodes_gdfs, edges_gdfs, multiplex_edges, index_main_network):
    """
    Recode edge node references to multiplex node IDs for each network layer, and concatenate all edge layers.

    Parameters
    ----------
    nodes_gdfs : list of GeoDataFrame
        List of node GeoDataFrames for each layer (with 'nodeID' and 'm_nodeID').
    edges_gdfs : list of GeoDataFrame
        List of edge GeoDataFrames for each layer (with columns 'u', 'v').
    multiplex_edges : pd.DataFrame or GeoDataFrame
        Inter-layer edges (already using 'm_nodeID').
    index_main_network : int
        Index of the main network layer (for which nodeIDs are already correct).

    Returns
    -------
    multiplex_nodes : GeoDataFrame
        All nodes (with 'm_nodeID' as index).
    multiplex_edges : GeoDataFrame
        All edges, with source and target using 'm_nodeID'.
    """
    edges_gdfs_recoded = []
    
    for n, edges_gdf in enumerate(edges_gdfs):
        if n == index_main_network:
            edges_gdfs_recoded.append(edges_gdf)
            continue

        edges_gdf = edges_gdf.copy()
        edges_gdf.rename(columns={'u': 'old_u', 'v': 'old_v'}, inplace=True)

        for col in ['u', 'v']:
            edges_gdf = edges_gdf.merge(
                nodes_gdfs[n][['nodeID', 'm_nodeID']].rename(columns={'nodeID': f'old_{col}', 'm_nodeID': col}),
                how='left', on=f'old_{col}'
            )
            edges_gdf.drop(f'old_{col}', axis=1, inplace=True)

        edges_gdfs_recoded.append(edges_gdf)
    
    # Combine all edge layers (intra- and inter-layer)
    multiplex_edges = pd.concat(edges_gdfs_recoded + [multiplex_edges], ignore_index=True)
    multiplex_edges['edgeID'] = multiplex_edges.index

    # Combine all node layers
    multiplex_nodes = pd.concat(nodes_gdfs, ignore_index=True)
    multiplex_nodes.index = multiplex_nodes['m_nodeID']
    multiplex_nodes.index.name = None

    multiplex_nodes = gpd.GeoDataFrame(multiplex_nodes, geometry='geometry', crs=nodes_gdfs[0].crs)
    multiplex_edges = gpd.GeoDataFrame(multiplex_edges, geometry='geometry', crs=nodes_gdfs[0].crs)

    return multiplex_nodes, multiplex_edges

def waiting_time(multiplex_nodes, multiplex_edges, one_direction=True):
    """
    Computes expected waiting time on each edge of a multiplex transport network
    based on service frequency, for all transport layers except 'ped' and 'inter_layer'.

    Parameters
    ----------
    multiplex_nodes : GeoDataFrame
        GeoDataFrame of multiplex network nodes, must include columns 'layer', 'm_nodeID', and 'freq' (will be overwritten).
    multiplex_edges : GeoDataFrame
        GeoDataFrame of multiplex network edges, must include columns 'layer', 'u', 'v', and 'freq'.
    one_direction : bool, default True
        If True, frequency is halved to represent one-directional services per edge.

    Returns
    -------
    multiplex_edges : GeoDataFrame
        Updated edges GeoDataFrame, with added/updated columns:
            - 'freq': Frequency assigned per edge (halved if one_direction is True)
            - 'waitTime': Expected wait time at the edge (in minutes)
            - 'time_wt': Total travel time on the edge (walk/drive + wait)
    
    Notes
    -----
    - Wait time is computed as 1/freq * 60 (in minutes). freq is halved for one-way services.
    - 'time' column in multiplex_edges is assumed to be in minutes.
    - Assumes 'freq' on nodes is the sum of incident edge frequencies.
    """
    
    condition_nodes = ~multiplex_nodes.layer.isin(['ped', 'inter_layer'])
    condition_edges = ~multiplex_edges.layer.isin(['ped', 'inter_layer'])
    transport_edges = multiplex_edges[condition_edges]
    
    multiplex_nodes.loc[condition_nodes,'freq'] = [transport_edges[(transport_edges.u == node)| (transport_edges.v == node)]['freq'].sum() for node in multiplex_nodes[condition_nodes].m_nodeID]
    if one_direction:
        multiplex_edges.loc[condition_edges,'freq'] = [multiplex_nodes.loc[u].freq/2 for u in multiplex_edges[condition_edges].u]

    multiplex_edges.loc[condition_edges,'waitTime'] = multiplex_edges[condition_edges]['freq']/60 
    multiplex_edges['waitTime'] = multiplex_edges['waitTime'].fillna(0.0)
    multiplex_edges['time_wt'] = multiplex_edges['time'] + multiplex_edges['waitTime']
    
    return multiplex_edges