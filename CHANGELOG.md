# Changelog

## 0.7.0

### Accessibility and equity

- New: `travel_time_matrix` gives the minutes from each origin to each destination (grid
  cells, schools, workplaces) on a multiplex network or on foot. Each place is put on its
  nearest street (not the network's islands) and walks to it, then along it to either
  end; two places on one street are joined along it, and places that coincide are 0
  minutes apart; edges without `u` and `v` (a file of street lines) join the nodes nearest
  their ends. Streets marked one way (for cars, as OSMnx keeps them) are walked both ways;
  only the rides of a multiplex keep their direction. `cumulative_opportunities`, `gravity_accessibility` (a negative exponential with a
  half-life in minutes) and `nearest_opportunity` (the nearest, or the `n`-th) turn it into
  accessibility measures.
- New: `floating_catchment`, the two-step floating catchment area (2SFCA): opportunities per
  person, each destination's supply shared among the people who reach it, within a threshold
  or weighted by a half-life; `balanced` (the default) splits each origin's demand among the
  destinations it reaches, so that people are not counted several times over.
- Changed: `travel_times` and `isochrone_grid` place origins given as points on their nearest
  street, as `travel_time_matrix` does, rather than at the nearest node (`walking_speed`).
  From the Duomo, the mean time over central Milan becomes 20.1 minutes with public
  transport and 33.7 on foot (19.4 and 34.0 from the nearest node).
- New: `lorenz_curve`, `gini` and `palma_ratio`, weighted by population if given, and
  `zonal_summary`, which averages grid values over zones by area or population.
- New: `osm_features` gets destinations from OpenStreetMap (schools, hospitals, shops) as
  points; with none in the area, an empty result (with a warning, and not cached) after
  asking a second server: one that runs out of time also answers with none.
- The measures take a matrix of one departure: given one of several (with a `departure`
  column), they raise an error rather than count each pair once per departure.
- New: `timetable_travel_time_matrix` routes on the day's timetable rather than with
  expected waits: from each origin at every `step` minutes of a departure window, with walks
  and up to `max_rides` rides, it gives the median travel time (and other percentiles) to
  each destination. Its RAPTOR runs in NumPy on the walking network; `backend="r5py"` runs
  Conveyal's R5 instead, from an OpenStreetMap extract (`pip install gtfs-access[r5]`). On
  central Liverpool the two agree with a correlation of 0.99 and a median difference of 0.8
  minutes (`validation/liverpool_r5.py`). The trips of the day before count at their times
  past midnight (a night bus at `25:10:00` leaves at 01:10), and when the window runs past
  midnight, those of the day after. A `window` of 0 routes the departure alone. R5 takes feeds already read
  too, written for it to an archive named by its contents (r5py keeps a copy of each file
  under its name). On central Milan, with ATM and Trenord, RAPTOR and R5 agree with a
  correlation of 0.99 and a median difference of 0.7 minutes (`validation/milano_r5.py`).
- New: `prepare_timetable` reads the feeds once for a span of the day and joins the stops to
  the streets; `timetable_travel_time_matrix` reuses it, as do `timetable_itinerary` (the
  fastest journey, leg by leg: route, trip, stops, times and waits) and
  `timetable_isochrone_grid` (travel times from origins on a grid, on the timetable).
- New: `timetable_travel_time_matrix` takes a list of departures (a profile through the
  day, with a `departure` column) and routes the origins in parallel (`n_jobs`).
- New: `transfers.txt` is followed: transfers of type 3 are not allowed, and those of type
  2 take at least their `min_transfer_time`. Rows for some routes or trips only
  (`from_route_id`, `to_trip_id`...) are left out, rather than applied to every journey;
  rows for a station apply to each of its stops, unless a row for the stop says otherwise.
  A transfer with no walk between its stops (too far, or to an island) is not made.
- New: `wheelchair=True` leaves out the stops (`wheelchair_boarding`, or their station's) and
  the trips (`wheelchair_accessible`) marked inaccessible; `"strict"` keeps only those marked
  accessible. Either walks without steps: `step_free` leaves out the ways tagged
  `highway=steps` or `wheelchair=no`, and `walk_network` now keeps the `wheelchair` tag.
- In the percentiles of `timetable_travel_time_matrix`, a time over `max_time` counts as not
  reached, as with no route: one just over it, by a walk from the last stop, could pull a
  percentile under it.

### PTAL

- Changed: `compute_ptal` places points and stops on their nearest street and walks along
  it (`snap="street"`), as `travel_time_matrix` does; `snap="node"` keeps the nearest node,
  reached in a straight line. Over London, against TfL's grid, the correlation rises from
  0.88 to 0.89 and the same band from 54% to 56% of the points; the mean Access Index from 6.65 to
  7.01 (TfL's: 8.60).
- `network_distances` searches, for each group of nearby sources, only the nodes within
  `cutoff` in a straight line when the edges weigh their length, and no longer has SciPy
  add the reverse edges at every batch: PTAL over all of London takes 30 seconds rather
  than 40 (by nodes) or 460 (by streets), with the same results.
- Fixed: with pandas 3, `compute_ptal` failed when no stop was within a walk of any point.

### Population

- New: `areal_interpolation` moves counts (residents, workers) from census areas to the
  cells of a grid, in proportion to their overlap.
- The census itself is read in the notebooks, not in the package: each country publishes it
  in its own way, and the services change. `docs/notebooks/census.py` reads Italy's census
  sections (ISTAT: residents 2021, workers 2011), the Output Areas of England and Wales
  (ONS, Census 2021: residents and workers), and France's 200 m grid of residents and
  incomes (INSEE, Filosofi 2021) and establishments with their employees (INSEE, Sirene)
  for the examples.

### Feeds

- New: `find_feeds` searches the Mobility Database (MobilityData's catalog of about 2,600
  GTFS feeds, CC0, no account needed) for the feeds that cover an area, a point or a box,
  local feeds first, or Transitland (`catalog="transitland"`, with an API key), usually more
  complete and up to date; `fetch` downloads one by its id (`fetch("mdb-1055")`, MobilityData's
  copy of the latest version), or a Transitland feed by its Onestop ID (`fetch("f-u0h0-tag")`,
  with `TRANSITLAND_API_KEY`). `mobility_database_source` and `transitland_source` give
  them as sources; on the command line, `gtfs-access feeds --place` and `fetch mdb-<id>`.
- New sources: `grenoble_m_reso` (the trams and buses of Grenoble, with the step-free
  access of stops and vehicles) and `sncf_france` (every TGV, Intercités and TER train).
- New: `frequencies.txt` is read. Its trips run every few minutes between two times and
  were counted once; `read_feed` and `feed_to_gdfs` now turn each into one trip per
  departure (`expand_frequencies`), and a time window keeps the copies that fall in it.
- New: times left blank at stops that are not timepoints are interpolated between the
  timed stops of the trip, by `shape_dist_traveled` when given
  (`interpolate_stop_times`). Those stops lost their services before. A time window keeps
  whole a trip with blank times whose timed stops span across it, so that the blanks near
  its edges are filled in too, and reads no more of the others than before.
- New: `validate_feed` lists what in a feed the analyses would miss or get wrong.
- New: `write_feed` writes a feed back as a GTFS archive; the same feed always gives the
  same bytes.
- New: `service_profile` (trips through the day, by mode or route, starting or in
  service) and `service_span` (first and last trip of each route).
- New: `minutes_to_gtfs_time`.
- Fixed: `common_service_date` failed with feeds that had all ended (an archive), and when
  a feed ended before the next such weekday; it now takes their own dates, or the latest
  weekday they share, and says when the feeds do not overlap.
- Fixed: a `stops.txt` without `stop_name` raised a `KeyError`.

### Multiplex networks

- Changed: rides run one way, from a stop to the next (`oneway`): a route was taken in both
  directions, and a one-way line, or one that takes other streets on the way back, could be
  ridden backwards. `network_distances`, `travel_times` and `isochrone_grid` follow the
  direction (`to_origins=True` gives the times to the origins); `multiplex_to_graph` builds a
  directed graph, and `multiplex_centrality` measures directed betweenness and, as NetworkX,
  closeness on the times to each node, with igraph and NetworkX in agreement (approximate
  betweenness too, as each version of NetworkX scales it).
- Changed: the default walking speed of `build_multiplex` is 4.8 km/h, as in PTAL (it was
  4 km/h). In the multiplex notebook, the mean time from the Duomo over central Milan is
  19.4 minutes with public transport and 34.0 on foot (20.6 and 40.8 before); without the
  metro, travel costs still rise by 31%.
- `multiplex_centrality` counts the `degree` of a node in neighbours, whichever way the
  edges run.
- Changed: `mode_resilience` and `resilience_by_edge_group` measure the path costs between
  walking nodes (`sample_layer="ped"`): places, not stops, whose costs carried half a wait.
  A `sample_layer` that no node has (a walking layer named otherwise) is an error.
- Fixed: a circular route lost its last segment, back to the stop where it starts. Routes
  in pieces (MultiLineStrings) are left out of `split_routes_at_stops`, as before.
- Fixed: a route that serves a stop twice (a loop at the end of the line, or a return along
  the same street) was split at one of its passages only, and lost the segments between
  them. Routes from `load_feeds` now carry their `pattern` (their stop IDs in order), and
  `split_routes_at_stops` places each call in turn along the line.
- Fixed: a route variant (a short working, an express) also stopped at the stops of the
  route's other variants that lie along its line, where it does not call: in the ATM feed,
  9,578 segments for 7,831 calls in the morning peak. With its `pattern`, a variant stops
  only at its own stops. When the trips of one shape call at different stops (A B D and
  A C D), the variant has no single pattern, and keeps every stop of its trips.
- `split_routes_at_stops` no longer builds the segments row by row: 1.6 seconds instead of 26
  for ATM's routes in the morning peak.
- Fixed: a ride segment without a time (a route without duration) took its length in metres
  as minutes; it now takes the median speed of its layer.
- `multiplex_to_graph` no longer goes row by row: 4 seconds instead of 19 on the multiplex of
  central Milan (32,000 nodes, 50,000 edges); `gdfs_to_multigraph` neither.

### Service supply

- Fixed: `build_route_stop_graph` ignored windows across midnight and trips after 24:00, and
  counted at a terminus the trips that end there as departures; a stop with an arrival and
  no departure time now counts as a departure at its arrival. Given a path, it reads only
  the window (and the hour before and after it) of the feed, so that a vehicle that arrives
  before the window and leaves in it counts.

### Maps

- Fixed: `plot_isochrones` and `plot_surface` drew hexagonal grids, the default of
  `isochrone_grid`, with cells lost or out of place; they are now sampled on a regular raster.

### Other

- New: a command line, `gtfs-access` (`sources`, `fetch`, `validate`, `profile`, `ptal`,
  and on the timetable `access`, `isochrone` and `itinerary`). `access` routes up to its
  widest threshold, unless `--max-time` says otherwise.
- `fetch` retries downloads that fail on the network or the server's side, and leaves no
  partial file behind.
- `gtfs_time_to_minutes` parses each distinct time once: reading a feed with a time window
  takes half as long (20 seconds instead of 42 for ATM and Trenord).
- Tests run on Linux, Windows and macOS on GitHub Actions; a job compares RAPTOR with R5 on
  a small feed and street, and the notebooks are checked for functions that no longer exist
  (and run once a month, each in its own job, `notebooks.yml`).
- Notebooks: jobs within reach over the whole Liverpool City Region, by borough too; and a
  new one on Grenoble, for all residents and for households in poverty, on foot and by
  wheelchair.

## 0.6.0

### Data

- New: `fetch` downloads open feeds once (`SOURCES`: the Bus Open Data Service by region,
  ATM Milan, Trenord, National Rail through Transitland, NaPTAN, the ONS combined
  authorities, TfL's 2015 PTAL grid) and
  records next to each file its URL, publisher, licence and attribution. `sources_table`
  lists them. A source that needs a free API key reads it from an environment variable
  (`TRANSITLAND_API_KEY` for `uk_rail`) and never writes it to disk.
- New: `walk_network`, `osm_boundary` and `osm_stations` get walking networks, boundaries and
  stations from OpenStreetMap through OSMnx (`pip install gtfs-access[osm]`), retrying on
  other Overpass servers when one is busy, with a GeoPackage cache. `osm_boundary` takes a
  list of places too. `walk_network` keeps every part of the network (`retain_all=True`):
  OSMnx's default keeps only the largest connected one, and drops, say, the Wirral, which
  walking does not join to Liverpool.
- New: `common_service_date` picks a weekday on which several feeds all run their full
  service, from their calendars: feeds cover a few weeks or months, and a fixed date falls
  outside them sooner or later. The notebooks and the LCR example use it.
- New: `read_feed(shapes=False)` leaves out `shapes.txt`, often the largest table (9 million
  points in the national rail feed); `load_feeds(use_shapes=False)` uses it.
- New: `cif_to_gtfs` turns the National Rail timetable (CIF) into GTFS for given dates,
  with short-term cancellations and overlays, and the stations placed by NaPTAN
  (`rail_stations_from_naptan`). Experimental: tested on synthetic timetables only.
- Fixed: in feeds converted from the National Rail timetable, a train with a short-term
  overlay ran twice on the overlay's dates, as its permanent schedule too (1,536 of 23,144
  trains on 9 December 2026 in the Transitland feed). With a `date`, the permanent schedule
  is dropped when trip IDs follow the CIF pattern (`CIF_TRIP_ID`).
- Fixed: shapes far from a feed's stops lost their routes from the multiplex network. When
  their degrees were converted as if they were metres of a projected system, as in the
  current ATM feed (Monte Mario, EPSG:3003, putting Milan near 0°N 4°W), the conversion is
  undone; otherwise they are ignored with a warning and their trips drawn from stop to stop.
- Fixed: the frequency of a route counted every trip with a stop in the time window,
  including those that started long before it or ended soon after, and overstated it by
  (window + trip duration) / window: ATM's circle lines 90 and 91, every 4 minutes, had 27
  and 29 trips per hour. It is now the median, over the route's stops, of the trips passing
  each in the window. This changes `route_frequency_on` and the expected waits of
  `build_multiplex`, not PTAL, which counts the trips at each stop.
- Fixed: a trip cut by the time window (starting before it or ending after it) or by the
  study area counted only the part of its run inside them. Drawn from its shape, it was
  too fast, its duration spread over the whole shape; drawn from stop to stop, it became a
  route variant of its own, with a low frequency and a long expected wait. It now joins
  the whole pattern of its route, direction and shape that contains it, whose trips give
  the duration.

### Maps

- New: `plot_ptal_surface` and `plot_isochrones` draw grid values as smoothed surfaces with
  filled contours, in the PTAL bands or in minutes; `plot_surface` is the general case.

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
