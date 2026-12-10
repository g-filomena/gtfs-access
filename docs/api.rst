.. _api_ref:

API reference
=============

The public API of ``gtfs_access``. GTFS reading, PTAL, service supply, corridors and
multiplex networks are gtfs-access's own; file reading and CRS handling are left to
GeoPandas, graph algorithms to SciPy, NetworkX and, optionally, igraph.

.. currentmodule:: gtfs_access

Data sources
------------

Open feeds, with their publisher and licence
(``SOURCES``, ``BODS_REGIONS``). ``fetch`` keeps each download with a ``.source.json``
recording where it came from and under which licence. The National Rail GTFS (``uk_rail``)
needs a free Transitland API key in the ``TRANSITLAND_API_KEY`` environment variable.

Feeds elsewhere: ``find_feeds`` searches the catalog of the Mobility Database
(``MOBILITY_DATABASE_CATALOG``, no account needed), or Transitland with an API key
(``catalog="transitland"``), for the feeds that cover an area, and
``fetch`` downloads one by its id (``fetch("mdb-1055")``), or a Transitland feed by its
Onestop ID (``fetch("f-u0h0-tag")``, with the API key).

.. autosummary::
   :toctree: api/

   fetch
   find_feeds
   mobility_database_source
   transitland_source
   sources_table
   data_dir
   bods_source
   DataSource

OpenStreetMap
-------------

Walking networks and boundaries through OSMnx (``pip install gtfs-access[osm]``). Results
made from OpenStreetMap must credit its contributors: ``OSM_ATTRIBUTION``.

.. autosummary::
   :toctree: api/

   walk_network
   osm_boundary
   osm_stations
   osm_features

National Rail timetables
------------------------

The National Rail timetable (CIF, from Network Rail Open Data or the National Rail Data Portal) as GTFS, with the stations
placed by NaPTAN.

.. autosummary::
   :toctree: api/

   cif_to_gtfs
   rail_stations_from_naptan

GTFS feeds
----------

Read feeds, choose the services of a day and the trips of a time window, and turn them into
routes and stops with their frequency. ``PTAL_AM_PEAK`` is TfL's AM peak window,
08:15–09:15. Reading a feed fills the times left blank at stops that are not timepoints, and
turns the trips of ``frequencies.txt`` into one trip per departure.

.. autosummary::
   :toctree: api/

   load_feeds
   read_feed
   write_feed
   validate_feed
   feed_to_gdfs
   interpolate_stop_times
   expand_frequencies
   services_for_weekday
   services_on_date
   busiest_service_date
   common_service_date
   filter_trips_by_services
   filter_stop_times_by_window
   drop_one_stop_trips
   stop_frequencies
   split_routes_at_stops
   gtfs_time_to_minutes
   minutes_to_gtfs_time
   window_hours

Modes
-----

GTFS route types, basic and extended, and their modes (``ROUTE_TYPE_MODES``).

.. autosummary::
   :toctree: api/

   basic_route_type
   route_type_to_mode

PTAL
----

TfL's Public Transport Accessibility Levels. ``PTAL_BANDS`` holds the upper bound of the
access index of each band.

.. autosummary::
   :toctree: api/

   compute_ptal
   PTALParams
   ptal_band

Grids
-----

.. autosummary::
   :toctree: api/

   create_square_grid
   create_hex_grid
   assign_values_to_grid_cells
   fill_grid_from_nearest

Maps
----

Grid values as smoothed surfaces with filled contours: the PTAL access index in its bands
(``PTAL_LEVELS``) and travel times as isochrones (``ISOCHRONE_LEVELS``).

.. autosummary::
   :toctree: api/

   plot_ptal_surface
   plot_isochrones
   plot_surface

Service supply and corridors
----------------------------

.. autosummary::
   :toctree: api/

   build_route_stop_graph
   TransitSupply
   service_profile
   service_span
   route_frequency_on
   segment_transects
   desire_lines

Walking networks
----------------

.. autosummary::
   :toctree: api/

   assign_nearest_node
   network_distances
   step_free
   gdfs_to_multigraph

Multiplex networks
------------------

.. autosummary::
   :toctree: api/

   build_multiplex
   add_waiting_times
   travel_times
   isochrone_grid
   plot_multiplex_network

Accessibility to opportunities
------------------------------

Jobs, schools or shops reachable from each place, on a multiplex network or on foot.

.. autosummary::
   :toctree: api/

   travel_time_matrix
   timetable_travel_time_matrix
   cumulative_opportunities
   gravity_accessibility
   nearest_opportunity
   floating_catchment

``travel_time_matrix`` routes on a multiplex network, with expected waits;
``timetable_travel_time_matrix`` follows the day's timetable with RAPTOR, or with R5 through
r5py (``pip install gtfs-access[r5]``), at every departure of a window.

On the timetable
----------------

``prepare_timetable`` reads the feeds and places the stops on the walking network once; the
matrices, itineraries and isochrones then route on it at any time of its span.

.. autosummary::
   :toctree: api/

   prepare_timetable
   Timetable
   timetable_itinerary
   timetable_isochrone_grid

Population and workplaces
-------------------------

``areal_interpolation`` moves counts of people (residents, workers) from census areas to
an analysis grid. Reading the census itself is left to the notebooks: each country
publishes it in its own way, and ``docs/notebooks/census.py`` reads those of Italy (ISTAT),
England and Wales (ONS) and France (INSEE) for the examples.

.. autosummary::
   :toctree: api/

   areal_interpolation

Equity
------

How evenly accessibility is shared among places or people.

.. autosummary::
   :toctree: api/

   lorenz_curve
   gini
   palma_ratio
   zonal_summary

Centrality and resilience
-------------------------

.. autosummary::
   :toctree: api/

   multiplex_to_graph
   multiplex_centrality
   centrality_summary_by_layer
   connectivity_summary
   resilience_by_edge_group
   mode_resilience
