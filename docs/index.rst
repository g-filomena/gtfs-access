gtfs-access
===========

**gtfs-access** is a Python package for measuring public transport accessibility from GTFS
feeds. It computes the Public Transport Accessibility Levels (PTAL) of Transport for London,
the supply of services, multiplex networks, and the accessibility to jobs, schools or other
opportunities.

The package works with GTFS feeds provided by the user or downloaded from open data portals,
and with walking networks obtained from OpenStreetMap through OSMnx. Layers are provided and
returned as GeoPandas GeoDataFrames.

From one or more GTFS feeds and a walking network, gtfs-access computes:

- **PTAL**: the access index, total and by mode, and the bands from 0 to 6b, following the
  method of Transport for London. The parameters can be changed for other cities.
- **Service supply**: stops and routes with their frequency in a given time window, and a
  route-stop graph with headways and ride times.
- **Corridors**: the frequency of public transport on each street segment, and desire lines
  between origins and destinations.
- **Multiplex networks**: the walking network plus one layer for each public transport mode.
  They are used for computing travel times, isochrones, centrality and resilience measures.
- **Accessibility to opportunities**: the jobs, schools or shops that can be reached from each
  place, either on the multiplex network or on the timetable of a given day.
- **Equity**: Lorenz curve, Gini index and Palma ratio, to measure how accessibility is
  distributed among places or people.

Installation
------------

.. code-block:: bash

   pip install gtfs-access

gtfs-access requires Python 3.10 or later. The core install includes pandas, GeoPandas,
Shapely, NetworkX, SciPy and Matplotlib. Use extras for the other dependencies:

.. code-block:: bash

   pip install "gtfs-access[osm]"     # walking networks, boundaries and stations from OpenStreetMap
   pip install "gtfs-access[igraph]"  # much faster betweenness and closeness centrality
   pip install "gtfs-access[r5]"      # routing with R5 (it also requires Java 21)

Typical use
-----------

.. code-block:: python

   import gtfs_access as ga

   # stops by route, with their frequency (services per hour) in TfL's AM peak
   routes, stops = ga.load_feeds(
       ["data/bus.zip", "data/rail.zip"],
       crs="EPSG:27700",
       time_window=ga.PTAL_AM_PEAK,
       weekday="wednesday",
   )

   # a walking network in a projected CRS: nodes with nodeID, edges with u and v
   grid = ga.create_square_grid(nodes, side_length=100, study_area=boundary)
   ptal = ga.compute_ptal(nodes, edges, grid, stops)  # ai, ptal, ai_<mode>, dominant_mode

   m_nodes, m_edges = ga.build_multiplex(nodes, edges, routes, stops_gdf=stops)
   times = ga.travel_times(m_nodes, m_edges, origin_point)  # minutes, with expected waits

The User Guide contains a set of notebooks that show how to compute PTAL, service supply and
multiplex networks for Milan, and the jobs that can be reached in the Liverpool City Region and in
Grenoble. In addition, ``compute_ptal`` is validated against the PTAL grid of TfL for London.

Documentation content
---------------------

.. toctree::
   :maxdepth: 1

   Home <self>
   User Guide <notebooks/userGuide.rst>
   API reference <api>
   Changelog <changelog>
