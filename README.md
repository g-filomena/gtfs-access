[![tests](https://github.com/g-filomena/gtfs-access/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/g-filomena/gtfs-access/actions/workflows/tests.yml)
[![Documentation Status](https://img.shields.io/readthedocs/gtfs-access/latest?label=docs)](https://gtfs-access.readthedocs.io/en/latest/?badge=latest)
[![codecov](https://codecov.io/gh/g-filomena/gtfs-access/branch/main/graph/badge.svg)](https://codecov.io/gh/g-filomena/gtfs-access)

# gtfs-access

Public transport accessibility from GTFS feeds, with GeoDataFrames in and out:

- **PTAL** as Transport for London computes it (access index by mode, bands 0–6b), with
  parameters you can change for other cities;
- **service supply**: stops and routes with their frequency in a time window, service dates
  from `calendar` and `calendar_dates`, and a route-stop graph with headways and ride times;
- **corridors**: public transport frequency on street segments, and origin–destination desire
  lines;
- **multiplex networks**: the walking network plus one layer per mode, with travel times,
  isochrones, centrality and resilience measures;
- **accessibility to opportunities**: jobs, schools or shops within reach of each place,
  on the multiplex network or on the day's timetable (RAPTOR, or R5), cumulative, weighted
  by time, the nearest, or shared among those who reach them (two-step floating catchment),
  and how evenly they are shared among the people who live there (Lorenz, Gini, Palma);
- **open data**: timetables, boundaries and walking networks downloaded with their licences,
  and maps of the results as smoothed surfaces.

## Install

```bash
pip install git+https://github.com/g-filomena/gtfs-access
```

It needs Python 3.10+, with pandas, GeoPandas, Shapely, NetworkX, SciPy and Matplotlib.
Extras, once it is installed:

- `pip install gtfs-access[osm]` adds OSMnx, for walking networks, boundaries and stations
  from OpenStreetMap;
- `pip install gtfs-access[igraph]` adds igraph, which `multiplex_centrality` uses to compute
  betweenness and closeness much faster;
- `pip install gtfs-access[r5]` adds r5py, to route on the timetable with R5 (it needs Java
  21) as well as with gtfs-access's own RAPTOR.

## Data

`fetch` downloads an open dataset once into a data folder and writes next to it a
`.source.json` with the URL, the publisher, the licence, the attribution and the download
time. `sources_table()` lists them all:

| Key | Data | Licence |
| --- | --- | --- |
| `bods_<region>` | Bus timetables of England by region (London: also the Underground, the DLR and Tramlink) | OGL v3 |
| `uk_rail` | National Rail, the Overground and the Elizabeth line | NRE Open Data Licence |
| `milano_atm`, `lombardia_trenord` | Milan's metro, trams and buses; Lombardy's trains | CC BY |
| `grenoble_m_reso`, `sncf_france` | Grenoble's trams and buses; France's trains (TGV, Intercités, TER) | ODbL |
| `naptan` | Stops and stations of Great Britain | OGL v3 |
| `ons_combined_authorities` | Boundaries of England's combined authorities | OGL v3 |
| `tfl_ptal_2015` | TfL's PTAL, every 100 m over London | OGL v2 |

`uk_rail` needs a free API key from [Transitland](https://www.transit.land), in the
`TRANSITLAND_API_KEY` environment variable; the others need no account.

For other places, `find_feeds` searches the catalog of the
[Mobility Database](https://mobilitydatabase.org) (about 2,600 GTFS feeds, no account
needed) for the feeds that cover an area, and `fetch` downloads one by its id. With a
Transitland API key, `catalog="transitland"` searches Transitland instead, which is usually
more complete and up to date. Each feed keeps its own licence (`licence_url`): check it
before publishing results.

```python
feeds = ga.find_feeds(point=(45.19, 5.72), country="FR")  # Grenoble
path = ga.fetch(feeds.loc[0, "feed"])                     # mdb-1055: M réso's trams and buses

feeds = ga.find_feeds(point=(45.19, 5.72), catalog="transitland")
path = ga.fetch("f-sncf~fr")                              # SNCF's trains, through Transitland
```

The Mobility Database is only as good as its entries: some feeds have no bounding box and
are not found by area (Milan's ATM, for instance), and some are out of date. `walk_network`,
`osm_boundary` and `osm_stations` get the rest from OpenStreetMap (ODbL).

Feeds cover a few weeks or months at a time, so a fixed date falls outside them sooner or
later. `common_service_date` picks a weekday on which all of them run their full service.

`validate_feed` lists what in a feed the analyses would miss or get wrong: stops without
coordinates, trips of services that never run, times going back, shapes far from the stops.
Reading a feed fills the times left blank at stops that are not timepoints, and turns the
trips of `frequencies.txt` (run every few minutes) into one trip per departure.

## PTAL

```python
import gtfs_access as ga

CRS = "EPSG:32632"
comune = ga.osm_boundary("Milano, Lombardia, Italia", CRS)
nodes, edges = ga.walk_network(comune, CRS, buffer=1000)  # nodes with nodeID, edges with u, v

feeds = [ga.fetch("milano_atm"), ga.fetch("lombardia_trenord")]
date = ga.common_service_date(feeds, "wednesday")
# stops by route, with their frequency (services per hour) in TfL's AM peak, 08:15-09:15
routes, stops = ga.load_feeds(feeds, crs=CRS, time_window=ga.PTAL_AM_PEAK, date=date)

grid = ga.create_square_grid(nodes, side_length=100, study_area=comune.union_all())
ptal = ga.compute_ptal(nodes, edges, grid, stops)
ptal[["ai", "ptal", "ai_bus", "ai_metro", "dominant_mode"]]

fig, ax = ga.plot_ptal_surface(ptal, boundary=comune)
```

`compute_ptal` follows *Assessing transport connectivity in London* (TfL, 2015):

1. it measures the walk from each point to the stops along the network at 4.8 km/h, up to
   640 m for buses and trams and 960 m for rail and Underground;
2. it counts each route once, at the nearest stop in its most frequent direction;
3. the average waiting time is half the headway plus a reliability factor: 2 minutes for
   buses, 0.75 for the other modes;
4. the equivalent doorstep frequency is `30 / (walk + wait)`;
5. the access index of a mode is its best route plus half the others; the Access Index of a point is
   the sum over the modes.

The result keeps the input columns and adds:

- `ai` and `ptal`;
- `ai_<mode>` and `share_<mode>` for each mode;
- `dominant_mode`;
- with `diagnostics=True`, `n_routes_<mode>` and `walk_<mode>`.

To change the walking speed, the walk limits, the reliability factors or the mode of each
GTFS route type, pass `PTALParams(...)`.

Walk distances come from SciPy's Dijkstra, bounded by the longest walk. Points and stops
are placed on their nearest street and walk along it (`snap="street"`; `snap="node"` takes
the nearest node, as before 0.7). All of Greater London (160,000 points, 540,000 street
nodes) takes under a minute.

`validation/` compares the results with TfL's published PTAL grid, from the BODS and National
Rail timetables. Over London, the access index has a correlation of 0.89 with TfL's. 56% of
the points get the same band, and 88% are within one band. See
[`validation/README.md`](https://github.com/g-filomena/gtfs-access/blob/main/validation/README.md).

## Maps

`plot_ptal_surface` draws the access index as a smoothed surface in the PTAL bands,
`plot_isochrones` travel times in minutes, and `plot_surface` any value on a grid. They take
a boundary, the streets and other layers to draw over the surface, and a dark or light
background.

## Service supply

```python
feed = ga.read_feed(ga.fetch("milano_atm"), time_window=("07:00:00", "10:00:00"))
supply = ga.build_route_stop_graph(feed, CRS, date=date, window=("07:00:00", "10:00:00"))
supply.stops        # GeoDataFrame: stops served, their main mode and departures per hour
supply.route_stops  # GeoDataFrame: one node per route, direction and stop, with its headway
supply.rides        # GeoDataFrame: ride edges between consecutive stops, median minutes
```

`service_profile` counts the trips through the day by mode or route, and `service_span`
gives the first and last trip of each route.

`read_feed` with a `time_window` reads only the stop times in it, so large feeds fit in
memory. `feed_to_gdfs` and `load_feeds` select a service day by `weekday`, `date` or
`service_ids`. They return:

- **routes**: one line per route, with `trips`, `freq` (per hour) and `duration`;
- **stops**: one point per stop, route and direction, with `trips` and `freq`.

`route_type_to_mode` and `basic_route_type` read extended route types as well, e.g. 700 is a
bus and 900 a tram.

## Corridors

```python
freq = ga.route_frequency_on(streets, routes, direction_column="direction_id", transect=12)
```

`route_frequency_on` gives the services per hour along each street segment; `desire_lines`
draws origin–destination flows between stops.

## Multiplex networks

```python
m_nodes, m_edges = ga.build_multiplex(nodes, edges, routes, stops_gdf=stops, study_area=area)
centrality = ga.multiplex_centrality(m_nodes, m_edges, approximate_k=500)
removal = ga.mode_resilience(m_nodes, m_edges)

times = ga.travel_times(m_nodes, m_edges, origin)  # minutes, with expected waits
grid = ga.isochrone_grid(m_nodes, m_edges, origin, side_length=100, study_area=area)
fig, ax = ga.plot_isochrones(grid)
```

`build_multiplex` splits the routes at their stops and links each stop on foot to the nearest
street node within `max_link_distance` (50 m by default). Stops farther away stay unlinked,
with a warning. Each route has its own stop nodes, its rides run one way, in the route's
direction, and the expected wait (half the headway) is counted once per ride.

These measures describe the structure of the network, with expected waits in place of a
timetable; `timetable_travel_time_matrix` follows the timetable itself (below).

## Accessibility to opportunities

```python
schools = ga.osm_features(area, {"amenity": "school"}, CRS)  # or jobs, with their counts
cells = ga.create_square_grid(nodes, side_length=250, study_area=area)
matrix = ga.travel_time_matrix(m_nodes, m_edges, cells, schools, cutoff=45)  # minutes

ga.cumulative_opportunities(matrix, thresholds=(15, 30, 45), origins=cells)
ga.gravity_accessibility(matrix, half_life=15, origins=cells)  # 0.5 ** (minutes / 15)
ga.nearest_opportunity(matrix, origins=cells, n=3)  # minutes to the third nearest
ga.floating_catchment(matrix, schools, cells, supply="places", demand="population", threshold=20)
```

With a column of counts (jobs at each workplace), pass `destinations` and `opportunities`.
`floating_catchment` divides each destination's supply among the people who reach it
(2SFCA, step or half-life weights, balanced against demand inflation by default).

`timetable_travel_time_matrix` routes on the day's timetable instead, as journey planners
do: leaving every few minutes of a window, with walks and up to `max_rides` rides, it gives
the median travel time (and other percentiles) to each destination. It runs RAPTOR on the
walking network, or R5 through r5py with `backend="r5py"` and an OpenStreetMap extract. On
central Liverpool and central Milan, the two agree with a correlation of 0.99 and a median
difference under a minute ([`validation/README.md`](https://github.com/g-filomena/gtfs-access/blob/main/validation/README.md)):

```python
matrix = ga.timetable_travel_time_matrix(
    feeds, nodes, edges, cells, schools, departure="08:00:00", window=60, step=5
)
```

`prepare_timetable` reads the feeds once, for a span of the day, and joins the stops to the
streets; the matrix, journeys leg by leg (`timetable_itinerary`) and isochrones
(`timetable_isochrone_grid`) then reuse it. It follows `transfers.txt`, and with
`wheelchair=True` leaves out the stops and trips marked inaccessible, and the steps
(`step_free`).

```python
timetable = ga.prepare_timetable(feeds, nodes, edges, start="07:00:00", end="20:00:00")
by_hour = ga.timetable_travel_time_matrix(
    timetable, None, None, cells, schools, departure=["07:30:00", "12:00:00", "18:00:00"],
    n_jobs=8,
)
ga.timetable_itinerary(timetable, origin, destination, "08:15:00")
```

People live and work where the census counts them, by census area: `areal_interpolation`
moves the counts to the grid. Reading the census is left to the notebooks, since each
country publishes it in its own way: `docs/notebooks/census.py` reads Italy's (ISTAT),
England and Wales's (ONS) and France's (INSEE), residents and workers, for the examples; copy it next to your
own notebook to use it. `lorenz_curve`, `gini` and `palma_ratio` measure how evenly
accessibility is shared, weighted by population; `zonal_summary` averages a grid over
wards or census areas.

```python
import census  # docs/notebooks/census.py

sections = census.istat_sections(area, "Lombardia", crs=CRS)
cells["population"] = ga.areal_interpolation(sections, cells)["population"]
ga.gini(access["within_20"], weights=cells["population"])
```

## Command line

```bash
gtfs-access sources                       # the open data sources and their licences
gtfs-access feeds --place "Grenoble, France" --country FR  # GTFS feeds that cover a place
gtfs-access feeds --point 45.19 5.72 --catalog transitland  # the same on Transitland (API key)
gtfs-access fetch mdb-1055                 # a feed of the Mobility Database, by its id
gtfs-access validate milano_atm           # a source key, or a GTFS zip or folder
gtfs-access profile feed.zip --span       # first and last trip of each route
gtfs-access ptal --place "Milano, Lombardia, Italia" --feeds milano_atm lombardia_trenord     --out ptal.gpkg --map ptal.png        # needs the [osm] extra
gtfs-access access --place "Liverpool, UK" --feeds bods_north_west --osm amenity=school     --out schools.gpkg --map schools.png  # opportunities within reach, on the timetable
gtfs-access isochrone --from 53.4075 -2.9776 --feeds bods_north_west --out lime_street.gpkg
gtfs-access itinerary --from 53.3947 -3.0137 --to 53.4076 -2.9774 --feeds bods_north_west
```

`access` takes destinations from a file (`--destinations`: GeoPackage, GeoJSON, or CSV with
`lat` and `lon`, and `--opportunities` for a column of counts) or from OpenStreetMap
(`--osm`); `--wheelchair` makes the journeys step-free.

## Documentation

The [documentation](https://gtfs-access.readthedocs.io/en/latest/) has the API reference
and a User Guide of notebooks that download their own data: PTAL, service supply and a
multiplex network for Milan, the jobs within reach in the Liverpool City Region and in
Grenoble (on foot and by wheelchair), and the validation against TfL's PTAL grid for London.
To build the documentation locally, `pip install -e ".[docs]"` and `make html` in `docs/`.

`examples/` builds the PTAL of the Liverpool City Region and its maps from open data:
the ONS boundary, OpenStreetMap, BODS and National Rail.

## Licence

GPL-3.0-or-later: see [LICENSE](https://github.com/g-filomena/gtfs-access/blob/main/LICENSE).
