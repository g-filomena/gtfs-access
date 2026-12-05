# gtfs-access

`gtfs-access` is a lightweight Python library for GTFS ingestion, public transport network preparation, mode-specific PTAL-style accessibility decomposition, multiplex transport-network analysis, routing utilities, and simple spatial grids.

The package has been refactored into a standard `src/gtfs_access` layout and no longer depends on the external `cityImage` package. The previous notebook-heavy archive has been reduced to library code plus tests.

## Install locally

```bash
pip install -e .
```

## Core workflow

```python
from gtfs_access import load_feeds, create_square_grid, compute_ptal_decomposition

routes, stops = load_feeds(
    ["data/merseytravel_gtfs.zip"],
    provider_names=["merseytravel"],
    target_crs="EPSG:27700",
    time_window=("08:00:00", "09:00:00"),
    weekday="wednesday",
)

# nodes_gdf and edges_gdf are your walk network GeoDataFrames.
# grid = create_square_grid(nodes_gdf, side_length=200, study_area=study_area_polygon)
# ptal_grid = compute_ptal_decomposition(nodes_gdf, edges_gdf, grid, stops)
```

## Main modules

- `gtfs_access.gtfs`: read GTFS ZIPs/folders, build stop and route GeoDataFrames, compute frequencies and durations.
- `gtfs_access.grid`: square/hex grids and spatial aggregation helpers.
- `gtfs_access.network`: nearest-node, graph conversion, shortest-path helpers.
- `gtfs_access.routing`: compatibility routing API.
- `gtfs_access.ptal`: PTAL-style accessibility index and mode-specific decomposition.
- `gtfs_access.multiplex`: optional multi-layer public transport + pedestrian network construction.
- `gtfs_access.metrics`: multiplex centrality, layer summaries and resilience/removal diagnostics.
- `gtfs_access.plot`: simple 3D multiplex plotting.
- `gtfs_access.supply`: route-stop graph of a feed for one service date and time window (`build_route_stop_graph`, `TransitSupply`): headways, median ride times; the basis for frequency-based routing.
- `gtfs_access.corridors`: public transport frequency on street segments, stops or areas (`route_frequency_on`, `segment_transects`) and OD desire lines (`desire_lines`).

## Backward-compatible aliases

The old names `GTFS_to_gpd`, `GTFS_to_pd`, `read_gtfs_zips`, `create_grid_squares`, `assign_values_to_grid_cells_fromGDF`, `multiLayer`, and related routing helpers are still exposed where practical.

## Notes

GTFS route type conventions follow the standard numeric codes: `0=tram`, `1=subway/metro`, `2=rail`, `3=bus`. PTAL parameters are configurable via `PTALParams` or a dictionary.


## Mode-specific PTAL decomposition

```python
from gtfs_access import compute_ptal_decomposition

ptal = compute_ptal_decomposition(
    nodes_gdf,
    edges_gdf,
    grid,
    stops,
    include_diagnostics=True,
)

# Typical output columns:
# ix, ix_bus, ix_rail, ix_tram, ix_metro,
# share_bus, share_rail, dominant_mode,
# n_stops_bus, n_routes_bus, min_walk_time_bus, mean_awt_bus
```

The decomposition keeps the same PTAL-style scoring logic as `compute_ptal`, but exposes how much each GTFS mode contributes to the final accessibility index.

## Multiplex centrality and resilience

```python
from gtfs_access import (
    create_multiplex_gdfs,
    multiplex_centrality,
    centrality_summary_by_layer,
    mode_resilience,
    resilience_by_edge_group,
)

m_nodes, m_edges = create_multiplex_gdfs(nodes_gdf, edges_gdf, routes)
centrality_nodes = multiplex_centrality(m_nodes, m_edges, approximate_k=500)
layer_summary = centrality_summary_by_layer(centrality_nodes)
mode_removal = mode_resilience(m_nodes, m_edges)
route_removal = resilience_by_edge_group(m_nodes, m_edges, group_column="route_id")
```

Each stop is linked on foot to the nearest pedestrian node within `max_link_distance` (default 50 m); stops farther than that stay unlinked, with a warning. Pass `max_link_distance=None` to link every stop.

These functions are intended for exploratory transport-network morphology and vulnerability analysis, not as a replacement for full timetable-based routing engines such as R5 or OpenTripPlanner.

## Reproducible Liverpool/Merseyside case study notebooks

Example notebooks live in `examples/`:

- `01_liverpool_mode_specific_ptal.ipynb`: load one or more GTFS feeds, build a grid, compute total and mode-specific PTAL-style scores, and export GeoPackage/CSV outputs.
- `02_liverpool_multiplex_centrality_resilience.ipynb`: build a pedestrian + GTFS multiplex network, compute centrality by layer, and run layer/route removal diagnostics.

The notebooks are data-path driven: they expect local GTFS ZIP files and local walking-network node/edge GeoPackages. No large raw datasets are bundled in the package.


## Service dates, route-stop graph and corridors (0.4)

```python
import datetime as dt
from gtfs_access import (
    read_feed, services_on_date, busiest_service_date,
    build_route_stop_graph, load_feeds, route_frequency_on, desire_lines,
)

feed = read_feed("data/gtt.zip")
date = busiest_service_date(feed, "wednesday")       # calendar + calendar_dates exceptions
supply = build_route_stop_graph(feed, "EPSG:3003", date=date, window=("08:00:00", "10:00:00"))
supply.route_stops   # one node per route, direction and stop, with headway (minutes)
supply.rides         # directed ride edges, median in-vehicle time (minutes)

# frequency per direction along each street segment, by mode
routes, stops = load_feeds(["data/gtt.zip"], target_crs="EPSG:3003", time_window=("08:00:00", "09:00:00"))
freq = route_frequency_on(edges_gdf, routes, direction_column="direction_id",
                          group_column="route_type", transect=30)
```

`route_type_to_mode` and `basic_route_type` understand extended route types (e.g. 700 bus, 900 tram).
