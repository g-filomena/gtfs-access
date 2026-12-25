gtfs-access
===========

Public transport accessibility from GTFS feeds, with GeoDataFrames in and out:

- **PTAL** as Transport for London computes it (access index by mode, bands 0–6b), with
  parameters you can change for other cities;
- **service supply**: stops and routes with their frequency in a time window, service dates
  from ``calendar`` and ``calendar_dates``, and a route-stop graph with headways and ride
  times;
- **corridors**: public transport frequency on street segments, and origin–destination
  desire lines;
- **multiplex networks**: the walking network plus one layer per mode, with travel times,
  isochrones, centrality and resilience measures.

Installation
------------

.. code-block:: bash

   pip install git+https://github.com/g-filomena/gtfs-access

It needs Python 3.10+, with pandas, GeoPandas, Shapely, NetworkX, SciPy and Matplotlib.
Once it is installed, the ``igraph`` extra makes ``multiplex_centrality`` much faster:

.. code-block:: bash

   pip install "gtfs-access[igraph]"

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

The User Guide goes through both on Milan, from open data, and validates ``compute_ptal``
against TfL's PTAL grid for London.

Documentation content
---------------------

.. toctree::
   :maxdepth: 1

   Home <self>
   User Guide <notebooks/userGuide.rst>
   API reference <api>
   Changelog <changelog>
