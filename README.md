[![Documentation Status](https://img.shields.io/readthedocs/gtfs-access/latest?label=docs)](https://gtfs-access.readthedocs.io/en/latest/?badge=latest)

# gtfs-access

Public transport accessibility from GTFS feeds, with GeoDataFrames in and out:

- **PTAL** as Transport for London computes it (access index by mode, bands 0–6b), with
  parameters you can change for other cities;
- **service supply**: stops and routes with their frequency in a time window, service dates
  from `calendar` and `calendar_dates`, and a route-stop graph with headways and ride times;
- **corridors**: public transport frequency on street segments, and origin–destination desire
  lines;
- **multiplex networks**: the walking network plus one layer per mode, with travel times,
  isochrones, centrality and resilience measures.

## Install

```bash
pip install gtfs-access
```

It needs Python 3.10+, with pandas, GeoPandas, Shapely, NetworkX, SciPy and Matplotlib.
`pip install gtfs-access[igraph]` adds igraph, which `multiplex_centrality` uses to compute
betweenness and closeness much faster.

## PTAL

```python
import geopandas as gpd
from gtfs_access import PTAL_AM_PEAK, compute_ptal, create_square_grid, load_feeds

# stops by route, with their frequency (services per hour) in TfL's AM peak, 08:15-09:15
routes, stops = load_feeds(
    ["data/bus.zip", "data/rail.zip"],
    crs="EPSG:27700",
    time_window=PTAL_AM_PEAK,
    weekday="wednesday",
)

# a walking network in a projected CRS: nodes with nodeID, edges with u and v
nodes = gpd.read_file("data/walk.gpkg", layer="nodes")
edges = gpd.read_file("data/walk.gpkg", layer="edges")

grid = create_square_grid(nodes, side_length=100, study_area=boundary)
ptal = compute_ptal(nodes, edges, grid, stops)
ptal[["ai", "ptal", "ai_bus", "ai_rail", "dominant_mode"]]
```

`compute_ptal` follows *Assessing transport connectivity in London* (TfL, 2015):

1. it measures the walk from each point to the stops along the network at 4.8 km/h, up to
   640 m for buses and trams and 960 m for rail and Underground;
2. it counts each route once, at the nearest stop in its most frequent direction;
3. the average waiting time is half the headway plus a reliability factor: 2 minutes for
   buses, 0.75 for the other modes;
4. the equivalent doorstep frequency is `30 / (walk + wait)`;
5. the access index of a mode is its best route plus half the others; the AI of a point is
   the sum over the modes.

The result keeps the input columns and adds:

- `ai` and `ptal`;
- `ai_<mode>` and `share_<mode>` for each mode;
- `dominant_mode`;
- with `diagnostics=True`, `n_routes_<mode>` and `walk_<mode>`.

To change the walking speed, the walk limits, the reliability factors or the mode of each
GTFS route type, pass `PTALParams(...)`.

Walk distances come from SciPy's Dijkstra, bounded by the longest walk. All of Greater
London (160,000 points, 540,000 street nodes) takes under two minutes on a laptop.

`validation/` compares the results with TfL's published PTAL grid, from the BODS and National
Rail timetables. Over London, the access index has a correlation of 0.88 with TfL's. 54% of
the points get the same band, and 87% are within one band. See
[`validation/README.md`](validation/README.md).

## Service supply

```python
from gtfs_access import busiest_service_date, build_route_stop_graph, read_feed

feed = read_feed("data/gtt.zip", time_window=("07:00:00", "10:00:00"))  # filters stop_times while reading
date = busiest_service_date(feed, "wednesday")
supply = build_route_stop_graph(feed, "EPSG:3003", date=date, window=("08:00:00", "10:00:00"))
supply.stops        # GeoDataFrame: stops served, their main mode and departures per hour
supply.route_stops  # GeoDataFrame: one node per route, direction and stop, with its headway
supply.rides        # GeoDataFrame: ride edges between consecutive stops, median minutes
```

`feed_to_gdfs` and `load_feeds` select a service day by `weekday`, `date` or `service_ids`. They return:

- **routes**: one line per route, with `trips`, `freq` (per hour) and `duration`;
- **stops**: one point per stop, route and direction, with `trips` and `freq`.

`route_type_to_mode` and `basic_route_type` read extended route types as well, e.g. 700 is a
bus and 900 a tram.

## Corridors

```python
from gtfs_access import desire_lines, route_frequency_on

freq = route_frequency_on(edges, routes, direction_column="direction_id", group_column="route_type")
```

## Multiplex networks

```python
from gtfs_access import build_multiplex, mode_resilience, multiplex_centrality

m_nodes, m_edges = build_multiplex(nodes, edges, routes, stops_gdf=stops, study_area=boundary)
centrality = multiplex_centrality(m_nodes, m_edges, approximate_k=500)
removal = mode_resilience(m_nodes, m_edges)
```

Travel times and isochrones on the multiplex network, from points or node IDs:

```python
from gtfs_access import isochrone_grid, travel_times

times = travel_times(m_nodes, m_edges, duomo_point)  # minutes, with expected waits
grid = isochrone_grid(m_nodes, m_edges, duomo_point, side_length=100, study_area=boundary)
```

`build_multiplex` splits the routes at their stops and links each stop on foot to the nearest
street node within `max_link_distance` (50 m by default). Stops farther away stay unlinked,
with a warning. Each route has its own stop nodes, and the expected wait (half the headway) is
counted once per ride.

These measures describe the structure of the network. For timetable routing, use R5 or
OpenTripPlanner.

## Documentation

The [documentation](https://gtfs-access.readthedocs.io/en/latest/) has the API reference
and a User Guide: PTAL and a multiplex network for Milan, and the validation against TfL's
PTAL grid for London. The notebooks download their data, with its licences, through
`fetch`, `walk_network` and `osm_boundary`. To build the documentation locally,
`pip install -e ".[docs]"` and `make html` in `docs/`.

`examples/` has the scripts behind the PTAL map of the Liverpool City Region.

## Licence

GPL-3.0-or-later: see [LICENSE](LICENSE).
