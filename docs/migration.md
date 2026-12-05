# Migration notes

## What changed

- The importable package is now `gtfs_access`, not a top-level folder called `gtfs-access`.
- Source code is in `src/gtfs_access` and can be installed with `pip install -e .`.
- The old missing `utilities.py` import has been removed.
- The external `cityImage` dependency has been replaced by internal nearest-neighbour and graph helpers.
- Notebook duplicates and the `.git` folder are not included in the fixed archive.

## Old names retained

The following old-style names remain available:

```python
from gtfs_access import GTFS_to_gpd, GTFS_to_pd, read_gtfs_zips
from gtfs_access.multiLayer import create_multiplex_gdfs
```

## Preferred new names

```python
from gtfs_access import read_feed, load_feeds, create_square_grid, compute_ptal
```

## Version 0.3 additions

Version 0.3 adds the research-facing API that should be used in the Liverpool/Merseyside notebooks:

```python
from gtfs_access import compute_ptal_decomposition
from gtfs_access import multiplex_centrality, mode_resilience, resilience_by_edge_group
```

New outputs include mode-specific PTAL columns such as `ix_bus`, `ix_rail`, `share_bus`, `dominant_mode`, and per-mode diagnostics such as `n_stops_bus`, `n_routes_bus`, `min_walk_time_bus`, and `mean_awt_bus`.

Multiplex metrics are now in `gtfs_access.metrics`. They are intentionally lightweight NetworkX-based diagnostics for exploratory analysis and software-note style reproducibility, not a replacement for full timetable routing engines.
