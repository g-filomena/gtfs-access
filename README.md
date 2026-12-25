[![PyPI](https://img.shields.io/pypi/v/gtfs-access)](https://pypi.org/project/gtfs-access/)
[![tests](https://github.com/g-filomena/gtfs-access/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/g-filomena/gtfs-access/actions/workflows/tests.yml)
[![Documentation Status](https://img.shields.io/readthedocs/gtfs-access/latest?label=docs)](https://gtfs-access.readthedocs.io/en/latest/?badge=latest)
[![codecov](https://codecov.io/gh/g-filomena/gtfs-access/branch/main/graph/badge.svg)](https://codecov.io/gh/g-filomena/gtfs-access)

# gtfs-access

**gtfs-access** is a Python package for measuring public transport accessibility from GTFS
feeds. It computes the Public Transport Accessibility Levels (PTAL) of Transport for London,
the supply of services, multiplex networks, and the accessibility to jobs, schools or other
opportunities.

The package works with GTFS feeds provided by the user or downloaded from open data portals,
and with walking networks obtained from OpenStreetMap through OSMnx. Layers are provided and
returned as GeoPandas GeoDataFrames.

For full documentation and examples, see the
[gtfs-access documentation](https://gtfs-access.readthedocs.io/en/latest/).

## What gtfs-access does

From one or more GTFS feeds and a walking network, gtfs-access computes:

- **PTAL**: the access index, total and by mode, and the bands from 0 to 6b, following the
  method of Transport for London. The parameters can be changed for other cities.
- **Service supply**: stops and routes with their frequency in a given time window, and a
  route-stop graph with headways and ride times. The services of a day are identified from
  `calendar` and `calendar_dates`.
- **Corridors**: the frequency of public transport on each street segment, and desire lines
  between origins and destinations.
- **Multiplex networks**: the walking network plus one layer for each public transport mode.
  They are used for computing travel times, isochrones, centrality and resilience measures.
- **Accessibility to opportunities**: the jobs, schools or shops that can be reached from each
  place, either on the multiplex network or on the timetable of a given day.
- **Equity**: Lorenz curve, Gini index and Palma ratio, to measure how accessibility is
  distributed among places or people.

The package also provides functions for downloading open data, together with their licences,
and for mapping the results.

## What it leaves to other libraries

- GeoPandas and Shapely: geometries, CRS, spatial joins and file IO;
- OSMnx: OpenStreetMap downloads (extra `osm`);
- SciPy, NetworkX and igraph: graph algorithms (igraph: extra `igraph`);
- r5py: routing with Conveyal's R5 (extra `r5`);
- Matplotlib: maps.

## Installation

```bash
pip install gtfs-access
```

gtfs-access requires Python 3.10 or later. The core install includes pandas, GeoPandas,
Shapely, NetworkX, SciPy and Matplotlib. Use extras for the other dependencies:

```bash
pip install "gtfs-access[osm]"     # walking networks, boundaries and stations from OpenStreetMap
pip install "gtfs-access[igraph]"  # much faster betweenness and closeness centrality
pip install "gtfs-access[r5]"      # routing with R5 (it also requires Java 21)
```

## Data

The function `fetch` downloads an open dataset into a data folder. The file is downloaded only
once. A `.source.json` file is saved next to it, with the URL, the publisher, the licence, the
attribution and the download time. The following sources are available (see also
`sources_table()`):

| Key | Data | Licence |
| --- | --- | --- |
| `bods_<region>` | Bus timetables of England by region (London: also the Underground, the DLR and Tramlink) | OGL v3 |
| `uk_rail` | National Rail, the Overground and the Elizabeth line | NRE Open Data Licence |
| `milano_atm`, `lombardia_trenord` | Metro, trams and buses in Milan; trains in Lombardy | CC BY |
| `grenoble_m_reso`, `sncf_france` | Trams and buses in Grenoble; trains in France (TGV, Intercités, TER) | ODbL |
| `naptan` | Stops and stations of Great Britain | OGL v3 |
| `ons_combined_authorities` | Boundaries of the combined authorities of England | OGL v3 |
| `tfl_ptal_2015` | PTAL computed by TfL, every 100 m over London | OGL v2 |

`uk_rail` requires a free API key from [Transitland](https://www.transit.land), to be set in the
`TRANSITLAND_API_KEY` environment variable. The other sources do not require an account.

### Feeds for other cities

The function `find_feeds` returns the GTFS feeds that cover a given area. Choose between the
following catalogs:

- `mobility_database` (default), the [Mobility Database](https://mobilitydatabase.org), which
  lists about 2,600 GTFS feeds and does not require an account. Some feeds have no bounding box
  and cannot be found by area (e.g. ATM in Milan), while others are out of date.
- `transitland`, which requires an API key. It is usually more complete and up to date.

```python
feeds = ga.find_feeds(point=(45.19, 5.72), country="FR")  # Grenoble
path = ga.fetch(feeds.loc[0, "feed"])                     # mdb-1055: trams and buses of M réso

feeds = ga.find_feeds(point=(45.19, 5.72), catalog="transitland")
path = ga.fetch("f-sncf~fr")                              # SNCF trains, through Transitland
```

Each feed has its own licence (`licence_url`), which should be checked before publishing any
result. Walking networks, boundaries and stations can be obtained from OpenStreetMap (ODbL) with
`walk_network`, `osm_boundary` and `osm_stations`.

### Before using a feed

Feeds usually cover a few weeks or months. As a consequence, a fixed date will sooner or later
fall outside them. `common_service_date` identifies a weekday on which all the feeds provided run
their full service.

`validate_feed` lists the issues that would affect the analysis, for example stops without
coordinates, trips of services that never run, times that go backwards, or shapes that are far
from the stops. When a feed is read:

- The times missing at stops that are not timepoints are interpolated.
- The trips in `frequencies.txt`, which run every few minutes, are converted into one trip per
  departure.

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

The function `compute_ptal` follows the method described in *Assessing transport connectivity in
London* (TfL, 2015):

1. The walking distance from each point to the stops is computed along the network, at a speed
   of 4.8 km/h, up to 640 m for buses and trams and 960 m for rail and Underground.
2. Each route is counted once, at the nearest stop and in its most frequent direction.
3. The average waiting time is computed as half the headway plus a reliability factor (2 minutes
   for buses, 0.75 for the other modes).
4. The equivalent doorstep frequency is computed as `30 / (walk + wait)`.
5. The access index of a mode is the value of its best route plus half the values of the others.
   The Access Index of a point is the sum of the access indexes of the modes.

The function returns a copy of the input GeoDataFrame with the following columns:

- `ai` and `ptal`: Access Index and PTAL band.
- `ai_<mode>` and `share_<mode>`: access index of each mode, and its share of the total.
- `dominant_mode`: the mode with the highest access index.
- `n_routes_<mode>` and `walk_<mode>`, only when `diagnostics=True`.

The walking speed, the walking limits, the reliability factors and the mode assigned to each GTFS
route type can be changed through `PTALParams`.

Points and stops are placed on their nearest street and the walk is computed along it
(`snap="street"`). With `snap="node"` the nearest node is used instead, as in the versions before
0.7. Computing the PTAL of Greater London (160,000 points and 540,000 street nodes) takes less
than a minute.

The results were compared with the PTAL grid published by TfL for London, using the timetables of
BODS and National Rail. The correlation between the two access indexes is 0.89; 56% of the points
are assigned to the same band, and 88% to the same or an adjacent band. See
[`validation/README.md`](https://github.com/g-filomena/gtfs-access/blob/main/validation/README.md)
for details.

## Service supply

```python
feed = ga.read_feed(ga.fetch("milano_atm"), time_window=("07:00:00", "10:00:00"))
supply = ga.build_route_stop_graph(feed, CRS, date=date, window=("07:00:00", "10:00:00"))
supply.stops        # GeoDataFrame: stops served, their main mode and departures per hour
supply.route_stops  # GeoDataFrame: one node per route, direction and stop, with its headway
supply.rides        # GeoDataFrame: ride edges between consecutive stops, median minutes
```

When a `time_window` is provided, `read_feed` only reads the stop times that fall within it. This
makes it possible to load large feeds in memory.

The functions `feed_to_gdfs` and `load_feeds` select the services of a day on the basis of
`weekday`, `date` or `service_ids`. They return two GeoDataFrames:

- `routes`: one line per route, with the number of trips (`trips`), the frequency per hour (`freq`)
  and the `duration`.
- `stops`: one point per stop, route and direction, with `trips` and `freq`.

`service_profile` counts the trips throughout the day, by mode or by route, while `service_span`
returns the first and the last trip of each route. Extended GTFS route types are also supported
(e.g. 700 is a bus, 900 a tram); see `route_type_to_mode` and `basic_route_type`.

## Corridors

```python
freq = ga.route_frequency_on(streets, routes, direction_column="direction_id", transect=12)
```

`route_frequency_on` computes the number of services per hour along each street segment.
`desire_lines` draws the flows between origin and destination stops.

## Multiplex networks

```python
m_nodes, m_edges = ga.build_multiplex(nodes, edges, routes, stops_gdf=stops, study_area=area)
centrality = ga.multiplex_centrality(m_nodes, m_edges, approximate_k=500)
removal = ga.mode_resilience(m_nodes, m_edges)

times = ga.travel_times(m_nodes, m_edges, origin)  # minutes, with expected waits
grid = ga.isochrone_grid(m_nodes, m_edges, origin, side_length=100, study_area=area)
fig, ax = ga.plot_isochrones(grid)
```

The function `build_multiplex` splits the routes at their stops and links each stop to the nearest
street node, within `max_link_distance` (50 m by default). Stops that are farther away are not
linked, and a warning is raised. Each route has its own stop nodes, and its rides only run in the
direction of the route. The expected waiting time (half the headway) is counted once per ride.

These measures describe the structure of the network and are based on expected waiting times, not
on the actual timetable. To account for the timetable, see `timetable_travel_time_matrix` below.

## Accessibility to opportunities

### On the multiplex network

```python
schools = ga.osm_features(area, {"amenity": "school"}, CRS)  # or jobs, with their counts
cells = ga.create_square_grid(nodes, side_length=250, study_area=area)
matrix = ga.travel_time_matrix(m_nodes, m_edges, cells, schools, cutoff=45)  # minutes

ga.cumulative_opportunities(matrix, thresholds=(15, 30, 45), origins=cells)
ga.gravity_accessibility(matrix, half_life=15, origins=cells)  # 0.5 ** (minutes / 15)
ga.nearest_opportunity(matrix, origins=cells, n=3)  # minutes to the third nearest
ga.floating_catchment(matrix, schools, cells, supply="places", demand="population", threshold=20)
```

First, the travel times between origins and destinations are computed. Different measures can then
be derived from the matrix:

- `cumulative_opportunities`: the number of opportunities within one or more time thresholds.
- `gravity_accessibility`: the opportunities weighted by travel time, on the basis of `half_life`.
- `nearest_opportunity`: the travel time to the nearest opportunity, or to the `n`-th nearest.
- `floating_catchment`: the two-step floating catchment area (2SFCA). The supply of each destination
  is divided among the people who can reach it. By default, the demand is balanced to avoid
  counting people more than once.

When each destination has a number of opportunities (e.g. the jobs at each workplace), use the
parameters `destinations` and `opportunities`.

### On the timetable

```python
matrix = ga.timetable_travel_time_matrix(
    feeds, nodes, edges, cells, schools, departure="08:00:00", window=60, step=5
)
```

The function `timetable_travel_time_matrix` computes travel times on the timetable of a given day.
The journeys start every `step` minutes within the departure window, and include walking and up to
`max_rides` rides. The function returns the median travel time to each destination and, optionally,
other percentiles.

Choose between the following routing methods:

- RAPTOR (default), implemented in gtfs-access on the walking network.
- R5, through r5py (`backend="r5py"`). In this case, an OpenStreetMap extract is needed.

In central Liverpool and in central Milan, the travel times obtained with the two methods have a
correlation of 0.99 and a median difference of less than a minute (see
[`validation/README.md`](https://github.com/g-filomena/gtfs-access/blob/main/validation/README.md)).

When several analyses are carried out on the same feeds, `prepare_timetable` reads them only once,
for a given span of the day:

```python
timetable = ga.prepare_timetable(feeds, nodes, edges, start="07:00:00", end="20:00:00")
by_hour = ga.timetable_travel_time_matrix(
    timetable, None, None, cells, schools, departure=["07:30:00", "12:00:00", "18:00:00"],
    n_jobs=8,
)
ga.timetable_itinerary(timetable, origin, destination, "08:15:00")
```

`timetable_itinerary` returns the fastest journey, leg by leg, and `timetable_isochrone_grid` the
travel times from one or more origins on a grid. The transfer rules in `transfers.txt` are taken into account. With `wheelchair=True`,
the stops and the trips that are marked as inaccessible are left out, as well as the steps along
the walking network (see `step_free`).

### Population and equity

```python
import census  # docs/notebooks/census.py

sections = census.istat_sections(area, "Lombardia", crs=CRS)
cells["population"] = ga.areal_interpolation(sections, cells)["population"]
ga.gini(access["within_20"], weights=cells["population"])
```

The function `areal_interpolation` transfers the counts of residents or workers from census areas to
the grid. `lorenz_curve`, `gini` and `palma_ratio` measure how accessibility is distributed, weighted
by the population. `zonal_summary` computes the average of the grid values for each ward or census
area.

Each country publishes its census in a different way. For this reason, the functions that read census
data are not part of the package. The file `docs/notebooks/census.py`, used in the examples, reads
residents and workers for Italy (ISTAT), England and Wales (ONS) and France (INSEE). To use it, copy
it next to your own notebook.

## Maps

- `plot_ptal_surface` maps the Access Index as a smoothed surface, in the PTAL bands.
- `plot_isochrones` maps travel times, in minutes.
- `plot_surface` maps any other value on a grid.

The boundary of the case-study area, the streets and other layers can be drawn over the surface. The
background can be either dark or light.

## Command line

```bash
gtfs-access sources                                         # the open data sources and their licences
gtfs-access feeds --place "Grenoble, France" --country FR   # GTFS feeds that cover a place
gtfs-access feeds --point 45.19 5.72 --catalog transitland  # the same on Transitland (API key)
gtfs-access fetch mdb-1055                                  # a feed of the Mobility Database, by its id
gtfs-access validate milano_atm                             # a source key, or a GTFS zip or folder
gtfs-access profile feed.zip --span                         # first and last trip of each route

# PTAL of a place (extra: osm)
gtfs-access ptal --place "Milano, Lombardia, Italia" --feeds milano_atm lombardia_trenord \
    --out ptal.gpkg --map ptal.png

# opportunities that can be reached, on the timetable (extra: osm)
gtfs-access access --place "Liverpool, UK" --feeds bods_north_west --osm amenity=school \
    --out schools.gpkg --map schools.png
gtfs-access isochrone --from 53.4075 -2.9776 --feeds bods_north_west --out lime_street.gpkg
gtfs-access itinerary --from 53.3947 -3.0137 --to 53.4076 -2.9774 --feeds bods_north_west
```

The command `access` obtains the destinations either from a file or from OpenStreetMap:

- `--destinations`: a GeoPackage, a GeoJSON, or a CSV with `lat` and `lon`. Use `--opportunities` to
  indicate the column with the number of opportunities.
- `--osm`: one or more OpenStreetMap tags.

Use `--wheelchair` for step-free journeys.

## Examples

The [User Guide](https://gtfs-access.readthedocs.io/en/latest/notebooks/userGuide.html) contains a
set of notebooks that download the data they need: PTAL, service supply and a multiplex network for
Milan; the jobs that can be reached in the Liverpool City Region and in Grenoble (on foot and by
wheelchair); and the validation against the PTAL grid of TfL for London.

The folder `examples/` contains the scripts for computing and mapping the PTAL of the Liverpool City
Region from open data (ONS, OpenStreetMap, BODS and National Rail).

## Development checks

```bash
pip install -e ".[dev,igraph]"
ruff check .
ruff format --check gtfs_access tests
pytest -q --cov=gtfs_access
```

To build the documentation locally, run `pip install -e ".[docs]"` and then `make html` in `docs/`.

## Changelog

See [CHANGELOG.md](https://github.com/g-filomena/gtfs-access/blob/main/CHANGELOG.md).

## Licence

gtfs-access is distributed under the GNU General Public License v3.0 or later. See
[LICENSE](https://github.com/g-filomena/gtfs-access/blob/main/LICENSE).
