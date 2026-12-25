.. _api_ref:

API reference
=============

This page describes the functions and the classes of ``gtfs_access``. The package includes its own
functions for reading GTFS feeds and for computing PTAL, service supply, corridors and multiplex
networks. It relies on GeoPandas for reading files and managing CRSs, and on SciPy, NetworkX and,
optionally, igraph for the graph algorithms.

.. currentmodule:: gtfs_access

Data sources
------------

The package includes a list of open feeds, with their publisher and licence (``SOURCES``,
``BODS_REGIONS``). The function ``fetch`` downloads them and saves, next to each file, a
``.source.json`` that describes its origin and its licence. The National Rail GTFS (``uk_rail``)
requires a free Transitland API key in the ``TRANSITLAND_API_KEY`` environment variable.

For other areas, the function ``find_feeds`` returns the feeds that cover the case-study area. Choose
between the following catalogs:

- the Mobility Database (``MOBILITY_DATABASE_CATALOG``), which does not require an account;
- Transitland (``catalog="transitland"``), which requires an API key.

The feeds can then be downloaded with ``fetch``, by using their id (``fetch("mdb-1055")``) or, for
Transitland, their Onestop ID (``fetch("f-u0h0-tag")``, with the API key).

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

These functions download walking networks, boundaries and other features through OSMnx
(``pip install gtfs-access[osm]``). Any result based on OpenStreetMap must credit its contributors;
the text of the attribution is available in ``OSM_ATTRIBUTION``.

.. autosummary::
   :toctree: api/

   walk_network
   osm_boundary
   osm_stations
   osm_features

National Rail timetables
------------------------

These functions convert the National Rail timetable (CIF) into GTFS. The timetable can be obtained from
Network Rail Open Data or from the National Rail Data Portal, while the location of the stations is
obtained from NaPTAN.

.. autosummary::
   :toctree: api/

   cif_to_gtfs
   rail_stations_from_naptan

GTFS feeds
----------

These functions read the feeds, select the services of a day and the trips of a time window, and
return routes and stops with their frequency. ``PTAL_AM_PEAK`` is the morning peak used by TfL
(08:15–09:15). When a feed is read, the times that are blank at stops that are not timepoints are
interpolated, and the trips of ``frequencies.txt`` are converted into one trip per departure.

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

These functions return the mode of the GTFS route types, basic and extended (``ROUTE_TYPE_MODES``).

.. autosummary::
   :toctree: api/

   basic_route_type
   route_type_to_mode

PTAL
----

These functions compute the Public Transport Accessibility Levels of TfL. ``PTAL_BANDS`` contains the
upper limit of the access index of each band.

.. autosummary::
   :toctree: api/

   compute_ptal
   PTALParams
   ptal_band

Grids
-----

These functions create the grids used in the analysis and assign values to their cells.

.. autosummary::
   :toctree: api/

   create_square_grid
   create_hex_grid
   assign_values_to_grid_cells
   fill_grid_from_nearest

Maps
----

These functions plot the values of a grid as smoothed surfaces with filled contours. The PTAL access
index is represented through its bands (``PTAL_LEVELS``) and the travel times through isochrones
(``ISOCHRONE_LEVELS``).

.. autosummary::
   :toctree: api/

   plot_ptal_surface
   plot_isochrones
   plot_surface

Service supply and corridors
----------------------------

These functions describe the service available at each stop, during the day and along the streets.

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

These functions connect points to the walking network and compute distances along it.

.. autosummary::
   :toctree: api/

   assign_nearest_node
   network_distances
   step_free
   gdfs_to_multigraph

Multiplex networks
------------------

These functions build networks that combine walking and public transport, and compute travel times on
them.

.. autosummary::
   :toctree: api/

   build_multiplex
   add_waiting_times
   travel_times
   isochrone_grid
   plot_multiplex_network

Accessibility to opportunities
------------------------------

These functions measure how many opportunities (e.g. jobs, schools, shops) can be reached from each
place, on a multiplex network or on foot. The travel times can be computed in two ways:

- ``travel_time_matrix`` uses a multiplex network and expected waiting times;
- ``timetable_travel_time_matrix`` uses the timetable of a day, for every departure in a time window. It
  is based on RAPTOR or on R5, through r5py (``pip install gtfs-access[r5]``).

.. autosummary::
   :toctree: api/

   travel_time_matrix
   timetable_travel_time_matrix
   cumulative_opportunities
   gravity_accessibility
   nearest_opportunity
   floating_catchment

Timetable
---------

The function ``prepare_timetable`` reads the feeds and places the stops on the walking network only
once. Travel times, itineraries and isochrones can then be computed for any time included in the
timetable.

.. autosummary::
   :toctree: api/

   prepare_timetable
   Timetable
   timetable_itinerary
   timetable_isochrone_grid

Population and workplaces
-------------------------

The function ``areal_interpolation`` transfers the number of people (e.g. residents, workers) from the
census areas to the cells of a grid. The package does not include functions for downloading census data,
since each country publishes them in a different way. For the examples,
``docs/notebooks/census.py`` obtains the data of Italy (ISTAT), England and Wales (ONS) and France
(INSEE).

.. autosummary::
   :toctree: api/

   areal_interpolation

Equity
------

These functions measure how accessibility is distributed across places or people.

.. autosummary::
   :toctree: api/

   lorenz_curve
   gini
   palma_ratio
   zonal_summary

Centrality and resilience
-------------------------

These functions compute the centrality of the nodes of a multiplex network, and the effects of removing
some of its edges, such as a mode or a route.

.. autosummary::
   :toctree: api/

   multiplex_to_graph
   multiplex_centrality
   centrality_summary_by_layer
   connectivity_summary
   resilience_by_edge_group
   mode_resilience
