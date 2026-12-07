# Liverpool City Region PTAL

`run_lcr_ptal.py` computes PTAL on a 250 m grid over the Liverpool City Region, from local
GTFS zips and a pre-built walking network; `plot_lcr_ptal.py` maps the result with
`plot_ptal_surface`. Both take the data folder as their argument (default `../data/lcr`),
with:

```text
LCR-Boundary.gpkg          # the study area
feeds_2025/<feed>.zip      # the GTFS feeds listed in run_lcr_ptal.py
network/nodes.gpkg         # walking network nodes, with nodeID
network/edges_ped.gpkg     # walking network edges, with u and v
outputs/ptal/              # written by the scripts, maps in maps/
```

The worked examples, with their outputs, are the notebooks of the documentation, in
`docs/notebooks/`.
