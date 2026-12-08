"""Public transport accessibility from GTFS: PTAL, service supply and multiplex networks."""

from .accessibility import (
    cumulative_opportunities,
    gravity_accessibility,
    nearest_opportunity,
    travel_time_matrix,
)
from .checks import validate_feed
from .cif import cif_to_gtfs, rail_stations_from_naptan
from .corridors import desire_lines, route_frequency_on, segment_transects
from .equity import gini, lorenz_curve, palma_ratio, zonal_summary
from .grid import (
    assign_values_to_grid_cells,
    create_hex_grid,
    create_square_grid,
    fill_grid_from_nearest,
)
from .gtfs import (
    busiest_service_date,
    common_service_date,
    drop_one_stop_trips,
    expand_frequencies,
    feed_to_gdfs,
    filter_stop_times_by_window,
    filter_trips_by_services,
    gtfs_time_to_minutes,
    interpolate_stop_times,
    load_feeds,
    minutes_to_gtfs_time,
    read_feed,
    services_for_weekday,
    services_on_date,
    split_routes_at_stops,
    stop_frequencies,
    window_hours,
)
from .isochrones import isochrone_grid, travel_times
from .metrics import (
    centrality_summary_by_layer,
    connectivity_summary,
    mode_resilience,
    multiplex_centrality,
    multiplex_to_graph,
    resilience_by_edge_group,
)
from .modes import ROUTE_TYPE_MODES, basic_route_type, route_type_to_mode
from .multiplex import add_waiting_times, build_multiplex
from .network import assign_nearest_node, gdfs_to_multigraph, network_distances
from .osm import osm_boundary, osm_features, osm_stations, walk_network
from .plot import (
    ISOCHRONE_LEVELS,
    PTAL_LEVELS,
    plot_isochrones,
    plot_multiplex_network,
    plot_ptal_surface,
    plot_surface,
)
from .ptal import PTAL_AM_PEAK, PTAL_BANDS, PTALParams, compute_ptal, ptal_band
from .sources import (
    BODS_REGIONS,
    OSM_ATTRIBUTION,
    SOURCES,
    DataSource,
    bods_source,
    data_dir,
    fetch,
    sources_table,
)
from .supply import TransitSupply, build_route_stop_graph, service_profile, service_span

__version__ = "0.7.0"

__all__ = [
    "BODS_REGIONS",
    "DataSource",
    "ISOCHRONE_LEVELS",
    "OSM_ATTRIBUTION",
    "PTAL_AM_PEAK",
    "PTAL_BANDS",
    "PTAL_LEVELS",
    "PTALParams",
    "ROUTE_TYPE_MODES",
    "SOURCES",
    "TransitSupply",
    "add_waiting_times",
    "assign_nearest_node",
    "assign_values_to_grid_cells",
    "basic_route_type",
    "bods_source",
    "build_multiplex",
    "build_route_stop_graph",
    "busiest_service_date",
    "centrality_summary_by_layer",
    "cif_to_gtfs",
    "common_service_date",
    "compute_ptal",
    "connectivity_summary",
    "create_hex_grid",
    "create_square_grid",
    "cumulative_opportunities",
    "data_dir",
    "desire_lines",
    "drop_one_stop_trips",
    "expand_frequencies",
    "feed_to_gdfs",
    "fetch",
    "fill_grid_from_nearest",
    "filter_stop_times_by_window",
    "filter_trips_by_services",
    "gdfs_to_multigraph",
    "gini",
    "gravity_accessibility",
    "gtfs_time_to_minutes",
    "interpolate_stop_times",
    "isochrone_grid",
    "load_feeds",
    "lorenz_curve",
    "minutes_to_gtfs_time",
    "mode_resilience",
    "multiplex_centrality",
    "multiplex_to_graph",
    "nearest_opportunity",
    "network_distances",
    "osm_boundary",
    "osm_features",
    "osm_stations",
    "palma_ratio",
    "plot_isochrones",
    "plot_multiplex_network",
    "plot_ptal_surface",
    "plot_surface",
    "ptal_band",
    "rail_stations_from_naptan",
    "read_feed",
    "resilience_by_edge_group",
    "route_frequency_on",
    "route_type_to_mode",
    "segment_transects",
    "service_profile",
    "service_span",
    "services_for_weekday",
    "services_on_date",
    "sources_table",
    "split_routes_at_stops",
    "stop_frequencies",
    "travel_time_matrix",
    "travel_times",
    "validate_feed",
    "walk_network",
    "window_hours",
    "zonal_summary",
]
