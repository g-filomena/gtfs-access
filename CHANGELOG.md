# Changelog

## 0.7.0

### Accessibility and equity

- New: `travel_time_matrix` computes the travel times, in minutes, from each origin to each destination (e.g.
  grid cells, schools, workplaces), on a multiplex network or on foot.
  - Each place is located on its nearest street, and the travel time includes the walk to the street and along
    it, to either end. The small disconnected parts of the network (islands) are not considered.
  - Two places on the same street are connected along it, and the travel time between places that coincide is
    0 minutes.
  - When the edges do not have `u` and `v` (e.g. a file of street lines), they are connected to the nodes
    nearest to their ends.
  - The one-way streets for cars, which are kept as such by OSMnx, can be walked in both directions. Only the
    rides of a multiplex network keep their direction.
- New: `cumulative_opportunities`, `gravity_accessibility` (a negative exponential function, with a half-life in
  minutes) and `nearest_opportunity` (the nearest opportunity, or the `n`-th) compute accessibility measures
  from the travel time matrix.
- New: `floating_catchment` implements the two-step floating catchment area (2SFCA). It returns the opportunities
  per person, where the supply of each destination is divided among the people who can reach it, within a
  threshold or weighted by a half-life. When `balanced=True` (the default), the demand of each origin is divided
  among the destinations that it reaches, so that people are not counted more than once.
- Changed: `travel_times` and `isochrone_grid` place the origins given as points on their nearest street, as in
  `travel_time_matrix`, rather than at the nearest node (`walking_speed`). As a consequence, the mean travel time
  from the Duomo in central Milan becomes 20.1 minutes with public transport and 33.7 on foot (it was 19.4 and
  34.0 from the nearest node).
- New: `lorenz_curve`, `gini` and `palma_ratio` can be weighted by population. `zonal_summary` computes the mean
  of the grid values for each zone, weighted by area or population.
- New: `osm_features` downloads destinations from OpenStreetMap (e.g. schools, hospitals, shops) as points. When
  there is none in the area, the function asks a second server, since a server that runs out of time also returns
  no feature. If the result is still empty, a warning is raised and the result is not cached.
- The accessibility measures require a matrix with one departure. When the matrix includes several departures
  (i.e. a `departure` column), an error is raised, since each pair would be counted once per departure.
- New: `timetable_travel_time_matrix` computes the travel times on the timetable of a day, rather than on the
  basis of expected waiting times.
  - The journeys start from each origin every `step` minutes within a departure window, with walks and up to
    `max_rides` rides. The function returns the median travel time (and other percentiles) to each destination.
    When `window` is 0, only one departure is considered.
  - By default, the function uses an implementation of RAPTOR in NumPy, on the walking network. With
    `backend="r5py"`, it uses Conveyal's R5 and an OpenStreetMap extract (`pip install gtfs-access[r5]`).
  - The two backends were compared in central Liverpool, with a correlation of 0.99 and a median difference of
    0.8 minutes (`validation/liverpool_r5.py`), and in central Milan, with ATM and Trenord, with a correlation of
    0.99 and a median difference of 0.7 minutes (`validation/milano_r5.py`).
  - The trips of the day before are considered at their times past midnight (e.g. a night bus at `25:10:00`
    leaves at 01:10). When the window continues past midnight, the trips of the day after are included too.
  - R5 also accepts the feeds that were already read. These are written to an archive named on the basis of its
    content, since r5py keeps a copy of each file under its name.
- New: `prepare_timetable` reads the feeds and connects the stops to the streets only once, for a part of the
  day. The result can be used in `timetable_travel_time_matrix`, in `timetable_itinerary` (the fastest journey,
  leg by leg, with route, trip, stops, times and waits) and in `timetable_isochrone_grid` (the travel times from
  the origins to the cells of a grid).
- New: `timetable_travel_time_matrix` accepts a list of departures, to analyse how accessibility changes during
  the day (the result includes a `departure` column). The origins can be processed in parallel (`n_jobs`).
- New: `transfers.txt` is considered. The transfers of type 3 are not allowed, and the ones of type 2 last at least
  `min_transfer_time`.
  - The rows that refer to certain routes or trips only (`from_route_id`, `to_trip_id`...) are left out, since
    they would otherwise be applied to every journey.
  - The rows that refer to a station are applied to each of its stops, unless a stop has its own row.
  - When there is no walk between the two stops (because they are too far or on an island), the transfer is not
    possible.
- New: `wheelchair=True` leaves out the stops (`wheelchair_boarding`, or the value of their station) and the trips
  (`wheelchair_accessible`) that are marked as inaccessible. With `"strict"`, only the ones marked as accessible
  are kept. In both cases, the walks avoid steps: `step_free` leaves out the ways tagged as `highway=steps` or
  `wheelchair=no`. For this reason, `walk_network` now keeps the `wheelchair` tag.
- In the percentiles of `timetable_travel_time_matrix`, the travel times over `max_time` are considered as not
  reached, as when there is no route. Previously, a time slightly over the limit, due to a walk from the last
  stop, could bring a percentile below it.

### PTAL

- Changed: `compute_ptal` places points and stops on their nearest street and considers the walk along it
  (`snap="street"`), as in `travel_time_matrix`. With `snap="node"`, the nearest node is reached in a straight
  line, as before. In London, compared with TfL's grid, the correlation increases from 0.88 to 0.89, and the
  points with the same band from 54% to 56%. The mean Access Index increases from 6.65 to 7.01 (TfL's: 8.60).
- `network_distances` is faster. When the weight of the edges is their length, each group of nearby sources only
  considers the nodes within `cutoff` in a straight line. In addition, SciPy no longer adds the reverse edges for
  every batch. Computing PTAL for all of London takes 30 seconds rather than 40 (by nodes) or 460 (by streets),
  with the same results.
- Fixed: with pandas 3, `compute_ptal` failed when there was no stop within walking distance of any point.

### Population

- New: `areal_interpolation` transfers counts (e.g. residents, workers) from census areas to the cells of a grid,
  in proportion to their overlap.
- The census data is downloaded in the notebooks, not in the package. In fact, each country publishes it in a
  different way, and the services change over time. For the examples, `docs/notebooks/census.py` obtains:
  - the census sections of Italy (ISTAT: residents 2021, workers 2011);
  - the Output Areas of England and Wales (ONS, Census 2021: residents and workers);
  - the 200 m grid of France with residents and incomes (INSEE, Filosofi 2021), and the establishments with their
    employees (INSEE, Sirene).

### Feeds

- New: `find_feeds` returns the feeds that cover an area, a point or a bounding box, starting from the local
  ones. It uses the Mobility Database (MobilityData's catalog of about 2,600 GTFS feeds, CC0), which does not
  require an account, or Transitland (`catalog="transitland"`, with an API key), which is usually more complete
  and up to date.
- New: `fetch` can download these feeds by their id: `fetch("mdb-1055")` downloads MobilityData's copy of the
  latest version, and `fetch("f-u0h0-tag")` a Transitland feed, by its Onestop ID (with `TRANSITLAND_API_KEY`).
  `mobility_database_source` and `transitland_source` return them as sources. On the command line, use
  `gtfs-access feeds --place` and `fetch mdb-<id>`.
- New sources: `grenoble_m_reso` (the trams and the buses of Grenoble, with the accessibility of stops and
  vehicles) and `sncf_france` (all the TGV, Intercités and TER trains).
- New: `frequencies.txt` is considered. Its trips run every few minutes between two times, but they were only
  counted once. `read_feed` and `feed_to_gdfs` now convert each of them into one trip per departure
  (`expand_frequencies`), and a time window keeps the ones that fall within it.
- New: the times that are blank at stops that are not timepoints are interpolated between the stops of the trip
  that have a time, by `shape_dist_traveled` when available (`interpolate_stop_times`). Previously, these stops
  lost their services. When a trip with blank times crosses the time window, it is entirely read, so that the
  blank times near the limits of the window are filled too.
- New: `validate_feed` lists the data of a feed that the analyses would ignore or misinterpret.
- New: `write_feed` writes a feed to a GTFS archive. The same feed always generates the same bytes.
- New: `service_profile` returns the trips during the day, by mode or route, as departures or as vehicles in
  service. `service_span` returns the first and the last trip of each route.
- New: `minutes_to_gtfs_time`.
- Fixed: `common_service_date` failed when all the feeds had ended (e.g. in an archive), and when a feed ended
  before the next weekday requested. In these cases, it now considers the dates of the feeds, or the latest
  weekday that they share. When the feeds do not overlap, the error message says so.
- Fixed: `common_service_date` could return a holiday when only holidays were left in a feed. For example, in the
  feed of ATM of December 2026, the only remaining Wednesday was the 30th, with 5,815 trips rather than 25,463. The
  function now returns the most recent date with a full service.
- Fixed: a `stops.txt` without `stop_name` raised a `KeyError`.

### Multiplex networks

- Changed: the rides are one-way, from one stop to the next (`oneway`). Previously, routes could be taken in both
  directions, including the ones that only run in one direction or use different streets on the way back.
  - `network_distances`, `travel_times` and `isochrone_grid` consider the direction of the rides (use
    `to_origins=True` to obtain the travel times to the origins).
  - `multiplex_to_graph` creates a directed graph.
  - `multiplex_centrality` computes directed betweenness and, as in NetworkX, closeness based on the travel times
    to each node. igraph and NetworkX return the same values, also when betweenness is approximate, according to
    how each version of NetworkX scales it.
- Changed: the default walking speed of `build_multiplex` is 4.8 km/h, as in PTAL (it was 4 km/h). In the
  multiplex notebook, the mean travel time from the Duomo in central Milan is 19.4 minutes with public transport
  and 34.0 on foot (it was 20.6 and 40.8). Without the metro, travel costs still increase by 31%.
- `multiplex_centrality` computes the `degree` of a node as the number of its neighbours, regardless of the
  direction of the edges.
- Changed: `mode_resilience` and `resilience_by_edge_group` compute the path costs between walking nodes
  (`sample_layer="ped"`). These represent places rather than stops, whose costs included half of a waiting time.
  An error is raised when no node belongs to `sample_layer` (e.g. when the walking layer has a different name).
- Fixed: circular routes lost their last segment, back to the first stop. The routes divided into parts
  (MultiLineStrings) are left out of `split_routes_at_stops`, as before.
- Fixed: when a route serves a stop twice (e.g. a loop at the end of the line, or a return along the same street),
  it was split at one of its passages only, and the segments between them were lost. The routes returned by
  `load_feeds` now include their `pattern` (the IDs of their stops, in order), and `split_routes_at_stops` places
  the calls one by one along the line.
- Fixed: a route variant (e.g. a short working, an express) was also assigned the stops of the other variants
  located along its line, where it does not stop. In the feed of ATM, there were 9,578 segments for 7,831 calls in
  the morning peak. With `pattern`, each variant only has its own stops. When the trips with the same shape serve
  different stops (e.g. A B D and A C D), the variant does not have a single pattern and keeps all the stops of its
  trips.
- `split_routes_at_stops` no longer creates the segments row by row. For the routes of ATM in the morning peak, it
  takes 1.6 seconds instead of 26.
- Fixed: when a ride segment had no time (i.e. a route without duration), its length in metres was used as its
  minutes. It is now assigned the median speed of its layer.
- `multiplex_to_graph` and `gdfs_to_multigraph` no longer process the edges row by row. For the multiplex network
  of central Milan (32,000 nodes, 50,000 edges), the former takes 4 seconds instead of 19.

### Service supply

- Fixed: `build_route_stop_graph` ignored the windows across midnight and the trips after 24:00, and it counted
  the trips that end at a terminus as departures. A stop with an arrival but no departure time is now counted as a
  departure, at the time of the arrival. When a path is provided, only the window (and the hour before and after
  it) is read, so that the vehicles that arrive before the window and leave within it are included.

### Maps

- Fixed: `plot_isochrones` and `plot_surface` lost or misplaced some of the cells of hexagonal grids, which are the
  default in `isochrone_grid`. These grids are now sampled on a regular raster.

### Other

- New: the command line `gtfs-access` includes `sources`, `feeds`, `fetch`, `validate`, `profile`, `ptal` and, on the
  timetable, `access`, `isochrone` and `itinerary`. `access` computes the travel times up to the largest threshold,
  unless `--max-time` is provided.
- `fetch` tries again when a download fails because of the network or the server, and does not leave partial files.
  A web page sent in place of the file (e.g. by the Bus Open Data Service, when it is not available) is considered
  as a failure.
- `gtfs_time_to_minutes` converts each distinct time only once. Therefore, reading a feed with a time window takes
  half of the time (20 seconds instead of 42 for ATM and Trenord).
- The tests run on Linux, Windows and macOS through GitHub Actions. One of the jobs compares RAPTOR with R5 on a
  small feed. The notebooks are checked for functions that no longer exist, and they are run once a month, each in
  its own job (`notebooks.yml`).
- Notebooks: one analyses the jobs within reach in the entire Liverpool City Region, also by borough. A new one
  analyses Grenoble, for all the residents and for the households in poverty, on foot and by wheelchair.

## 0.6.0

### Data

- New: `fetch` downloads open feeds once and saves, next to each file, its URL, publisher, licence and attribution.
  The sources (`SOURCES`) are the Bus Open Data Service by region, ATM Milan, Trenord, National Rail through
  Transitland, NaPTAN, the ONS combined authorities and TfL's 2015 PTAL grid. `sources_table` lists them. When a
  source requires a free API key, this is read from an environment variable (`TRANSITLAND_API_KEY` for `uk_rail`)
  and never written to disk.
- New: `walk_network`, `osm_boundary` and `osm_stations` download walking networks, boundaries and stations from
  OpenStreetMap through OSMnx (`pip install gtfs-access[osm]`). When an Overpass server is busy, they use another
  one. The results can be saved in a GeoPackage. `osm_boundary` also accepts a list of places.
- `walk_network` keeps all the parts of the network (`retain_all=True`). By default, OSMnx only keeps the largest
  connected one. In this way, it would drop, for example, the Wirral, which is not connected to Liverpool on foot.
- New: `common_service_date` returns a weekday on which several feeds run a full service, on the basis of their
  calendars. In fact, feeds cover a few weeks or months, and a fixed date is sooner or later outside them. The
  function is used in the notebooks and in the LCR example.
- New: `read_feed(shapes=False)` does not read `shapes.txt`, which is often the largest table (9 million points in
  the national rail feed). `load_feeds(use_shapes=False)` uses this option.
- New: `cif_to_gtfs` converts the National Rail timetable (CIF) into GTFS for the given dates, including short-term
  cancellations and overlays. The location of the stations is obtained from NaPTAN (`rail_stations_from_naptan`).
  The function is experimental and was only tested on synthetic timetables.
- Fixed: in the feeds converted from the National Rail timetable, the trains with a short-term overlay were counted
  twice on the dates of the overlay, since their permanent schedule was included too (1,536 of 23,144 trains on 9
  December 2026 in the Transitland feed). When a `date` is provided, the permanent schedule is now dropped, if the
  trip IDs follow the CIF pattern (`CIF_TRIP_ID`).
- Fixed: when the shapes were far from the stops of the feed, their routes were lost in the multiplex network. In
  some feeds, such as the current one of ATM, the degrees were converted as if they were metres of a projected
  system (Monte Mario, EPSG:3003), so that Milan is located near 0°N 4°W. In this case, the conversion is now
  reversed. Otherwise, the shapes are ignored with a warning, and their trips are drawn from stop to stop.
- Fixed: the frequency of a route included all the trips with a stop in the time window, also the ones that started
  long before it or ended soon after. As a consequence, it was overestimated by (window + trip duration) / window.
  For example, ATM's circle lines 90 and 91, which run every 4 minutes, had 27 and 29 trips per hour. The frequency
  is now the median, over the stops of the route, of the trips that pass each of them in the window. This affects
  `route_frequency_on` and the expected waiting times of `build_multiplex`. It does not affect PTAL, which counts
  the trips at each stop.
- Fixed: when a trip was cut by the time window (i.e. it started before or ended after it) or by the study area, only
  the part inside them was considered. If the trip was drawn from its shape, it was too fast, since its duration was
  distributed along the entire shape. If it was drawn from stop to stop, it became a separate route variant, with a
  low frequency and a long expected waiting time. The trip is now assigned to the whole pattern that contains it,
  with the same route, direction and shape, and to the duration of the trips that run the whole pattern.

### Maps

- New: `plot_ptal_surface` and `plot_isochrones` plot the values of a grid as smoothed surfaces with filled contours,
  in the PTAL bands or in minutes. `plot_surface` can be used for any other value.

### Multiplex

- Fixed: the expected waiting time was added to every segment of a route. For this reason, public transport was hardly
  ever faster than walking. It is now counted once per ride: half of it is assigned to each link between a stop and
  the street.
- Fixed: the routes drawn from `shapes.txt` were split at every vertex of the shape, so that it was possible to board
  anywhere along them. `build_multiplex(stops_gdf=...)` and `split_routes_at_stops(routes, stops)` split them at their
  stops.
- Fixed: the duration of a trip was distributed along the entire shape, rather than between the first and the last stop
  that it serves. A duration of 0 (GTFS times are in whole minutes) is considered as half a minute.
- Fixed: `multiplex_centrality(backend="igraph")` failed when the cost of an edge was zero.
- Each route has its own stop nodes. Therefore, changing route requires walking to the stop and waiting.
- `add_waiting_times` no longer has the parameter `one_direction`.

### Packaging

- The package is now located in `gtfs_access/`, at the top of the repository, as in cityImage.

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
