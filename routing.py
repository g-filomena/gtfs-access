import igraph as ig
import networkx as nx
import cityImage as ci
import pandas as pd

def paths_sources_target(graph, crs = None, sources=[], targets=None, weight='length', mode='out'):
    """
    Compute shortest path costs from source nodes to target nodes in a (directed) graph,
    and join the results to the pedestrian nodes GeoDataFrame.

    Parameters
    ----------
    graph : networkx.Graph or networkx.DiGraph
        The input network graph. Must be convertible to igraph.
    crs : str or int
        Coordinate Reference System for the output GeoDataFrame, e.g. 'EPSG:32632' or 32632.
    sources : list, optional
        List of node IDs to use as sources. If None or empty, all pedestrian layer node m_nodeIDs will be used.
    targets : list, optional
        List of node IDs to use as targets. If None or empty, all pedestrian layer node m_nodeIDs will be used.
    weight : str, default 'length'
        Name of the edge attribute to use as weight for path computation.
    mode : str, default 'out'
        Directionality mode for igraph path search. Options: 'out', 'in', or 'all'.

    Returns
    -------
    nodes_gdf_ped_with_time : GeoDataFrame
        GeoDataFrame of pedestrian layer nodes (`layer == 'ped'`) with a 'time' column representing 
        the shortest path cost from each source to each target node.

    Notes
    -----
    - If `sources` or `targets` are not specified, all nodes with layer=='ped' in multiplex_nodes will be used.
    - The resulting DataFrame's index is the m_nodeID of pedestrian nodes, with NaN if no path exists.
    """
    
    multiplex_nodes = ci.from_nx_to_gdf(graph, crs)[0]
    nodes_gdf_ped = multiplex_nodes[multiplex_nodes.layer == 'ped']
    
    if sources == []:
        sources = list(nodes_gdf_ped.m_nodeID.values)
    
    ig_graph = from_nx_to_igraph(graph, weight)
    # Calculate the shortest paths using igraph
    shortest_paths = ig_graph.distances(source=sources, target=targets, weights='weight')
    zipped =  zip(sources, shortest_paths)
    
    paths_list = [[(source, target, cost) for target, cost in zip(targets, costs)] for source, costs in zipped]
    paths = [item for sublist in paths_list for item in sublist]
    paths_dict = {value[0]: value[2] for value in paths}
    isochrones = pd.DataFrame.from_dict(paths_dict, orient='index', columns=['time'])
    nodes_gdf_ped_with_time = nodes_gdf_ped.merge(isochrones, left_index = True, right_index = True, how = 'left')
    
    return nodes_gdf_ped_with_time
 
def from_nx_to_igraph(graph, weight):
    """
    Convert a NetworkX graph to an igraph.Graph, transferring edge weights.

    Parameters
    ----------
    graph : networkx.Graph or networkx.DiGraph
        The input graph to convert.
    weight : str
        Name of the edge attribute to use as weights.

    Returns
    -------
    ig_graph : igraph.Graph
        The resulting igraph object with weights set on edges.
    """
    
    graph_int = nx.convert_node_labels_to_integers(graph)
    ig_graph = ig.Graph()
    ig_graph.add_vertices(list(graph_int.nodes()))
    ig_graph.add_edges(list(graph_int.edges()))
    ig_graph.es['weight'] = list(nx.get_edge_attributes(graph_int, weight).values())
    
    return ig_graph
    
def walking_time_to_stops(ig_graph, source, stop_nodes, walking_speed = 4000):
    """
    Compute walking times from a single source node to multiple stop nodes.

    Parameters
    ----------
    ig_graph : igraph.Graph
        Graph object for path calculation.
    source : int or str
        Node ID to use as the starting point.
    stop_nodes : list
        List of node IDs to use as targets.
    walking_speed : float, default=4000
        Walking speed in meters/hour.

    Returns
    -------
    walking_time : dict
        Dictionary mapping stop_node to estimated walking time (minutes).
    """
    
    walking_distances = ig_graph.distances(source = [source], target = stop_nodes, weights = 'weight', mode = 'all')
    paths_list = [[(target_node, cost) for target_node, cost in zip(stop_nodes, costs)] for costs in walking_distances]
    paths = [item for sublist in paths_list for item in sublist]
    walking_time = {path[0]: path[1]*60/walking_speed for path in paths}
    return walking_time    
    