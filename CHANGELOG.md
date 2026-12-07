# Changelog

## Unreleased

### Multiplex

- Fixed: the expected wait was added to every segment of a route, so transit was hardly
  ever faster than walking. It now counts once per ride: half of it on each link between a
  stop and the street.
- Fixed: routes drawn from `shapes.txt` were split at every vertex of the shape, so riders
  could board anywhere along them. `build_multiplex(stops_gdf=...)` and
  `split_routes_at_stops(routes, stops)` split them at their stops.
- Fixed: ride times spread a trip's duration over the whole shape, rather than between the
  first and last stops it covers. A duration of 0 (GTFS times are in whole minutes) counts
  as half a minute.
- Fixed: `multiplex_centrality(backend="igraph")` failed on edges costing zero.
- Each route has its own stop nodes: changing route means walking to its stop and waiting.
- `add_waiting_times` drops `one_direction`.

### Packaging

- Flat layout: the package is in `gtfs_access/` at the top of the repository, as in
  cityImage.

## 0.5.0

The API was renamed for consistency. The old names are gone, with no aliases.

### PTAL

- `compute_ptal` follows TfL's method:
  - each route counts once, at the nearest stop in its most frequent direction;
  - bus routes count up to a 640 m walk, rail and Underground up to 960 m;
  - the default time window is the 08:15-09:15 AM peak (`PTAL_AM_PEAK`);
  - the band is in `ptal`.
- New: `ptal_band`, `PTAL_BANDS`, and `PTALParams` (frozen).
- Removed: `compute_ptal_by_mode` and `compute_ptal_decomposition`. `compute_ptal` returns:
  - `ai` and `ptal`;
  - `ai_<mode>`, `share_<mode>` and `dominant_mode`;
  - with `diagnostics=True`, `n_routes_<mode>` and `walk_<mode>`.
- Walk distances come from SciPy's Dijkstra, bounded by the longest walk, so a whole city
  takes minutes.

### Validation

- `validation/london_tfl_ptal.py` compares the results with TfL's 2015 PTAL grid.

### GTFS

- `read_feed(time_window=...)` filters `stop_times` while reading it, in chunks.
- `freq` is in services per hour, whatever the window.
- Stop frequencies are kept per direction.
- Renamed:
  - `GTFS_to_gpd` → `feed_to_gdfs`;
  - `read_gtfs_zips` → `load_feeds`;
  - `filter_week_days_trips` → `services_for_weekday` and `filter_trips_by_services`;
  - `parse_gtfs_time` and `gtfs_times_to_minutes` → `gtfs_time_to_minutes`;
  - `frequencies_at_stops` → `stop_frequencies`;
  - `disregard_one_stop_trips` → `drop_one_stop_trips`;
  - the `provider` argument → `feed_name`, and `target_crs` → `crs`.
- Removed: `GTFS_to_pd`.

### Networks

- New: `assign_nearest_node` and `network_distances`.
- Renamed: `multiGraph_fromGDF` → `gdfs_to_multigraph`.
- Removed: the `routing` and `multiLayer` modules, and `shortest_path_costs`,
  `walking_time_to_stops`, `nearest_index` and the igraph helpers.

### Multiplex

- Renamed:
  - `create_multiplex_gdfs` → `build_multiplex`; its parameters are now `nodes_gdf`,
    `edges_gdf`, `z_values`, ...;
  - `waiting_time` → `add_waiting_times`;
  - `build_weighted_graph` → `multiplex_to_graph`.
- The route-type labels come from `modes.ROUTE_TYPE_MODES`.

### Isochrones

- New: `travel_times` and `isochrone_grid` (hex or square cells), on the multiplex network.
  They replace the notebooks' `paths_sources_target` with SciPy's Dijkstra.

### Metrics

- `multiplex_centrality(backend=...)`: betweenness and closeness with igraph, when it is
  installed (`gtfs-access[igraph]`). It gives NetworkX's values, the same sample included,
  about 30 times faster.
- `connectivity_summary`, and so `resilience_by_edge_group` and `mode_resilience`, compute
  the sampled shortest paths with SciPy's Dijkstra, about 5 times faster.

### Grids

- Fixed: `assign_values_to_grid_cells` dropped points lying on a cell edge.

### Supply

- `TransitSupply.route_stops` and `TransitSupply.rides` are GeoDataFrames.

### Grid aliases

- Removed: `create_grid_squares` and `assign_values_to_grid_cells_fromGDF`.

### Packaging

- GPL-3.0-or-later licence.
- `tqdm` dropped; `scipy` added.
- Optional extra `igraph`, for centrality.

## 0.4.0

- Service dates from `calendar` and `calendar_dates`, and `busiest_service_date`.
- The route-stop graph (`build_route_stop_graph`), corridors and desire lines.
- Stops are linked to the walking network only within `max_link_distance`.
