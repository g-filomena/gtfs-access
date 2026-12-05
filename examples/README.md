# Reproducible case-study notebooks

These notebooks are thin, reproducible workflows around the public `gtfs_access` API.
They intentionally do not bundle large raw data.

Expected local data layout:

```text
data/
  raw/
    gtfs/
      merseytravel_gtfs.zip      # or multiple GTFS zip files
    walk_network/
      liverpool_nodes.gpkg       # point nodes with nodeID, geometry
      liverpool_edges.gpkg       # LineString edges with u, v, geometry
  processed/
  outputs/
```

Recommended CRS for Liverpool/Merseyside analysis: `EPSG:27700`.
