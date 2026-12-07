# Liverpool City Region PTAL

`run_lcr_ptal.py` computes PTAL on a 250 m grid over the Liverpool City Region, from local
GTFS zips and a pre-built walking network, into `ptal/` of the data folder;
`plot_lcr_ptal.py` maps the result into `ptal/maps/`. `run_lcr_ptal.py` takes the data
folder as its argument (default `../../gtfs-outputs`), with:

```text
input/
  <feed>.zip               # the GTFS feeds listed in run_lcr_ptal.py
  LCR-Boundary.gpkg        # the study area
output/
  nodes.gkpg               # walking network nodes, with nodeID
  edges_ped.gpkg           # walking network edges, with u and v
```

The worked examples, with their outputs, are the notebooks of the documentation, in
`docs/notebooks/`.
