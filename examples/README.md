# Liverpool City Region PTAL

`run_lcr_ptal.py` computes PTAL on a 250 m grid over the Liverpool City Region, and
`plot_lcr_ptal.py` maps it with `plot_ptal_surface`, in the four styles of the LCRCA maps.
Everything comes from open data, downloaded on the first run:

| Data | Source |
| --- | --- |
| Boundary of the Combined Authority | ONS Open Geography Portal (`ons_combined_authorities`) |
| Walking network | OpenStreetMap (`walk_network`) |
| Bus timetables | Bus Open Data Service, north west (`bods_north_west`) |
| Rail timetables (Merseyrail, Northern, ...) | National Rail through Transitland (`uk_rail`) |

The rail timetables need a free Transitland API key in the `TRANSITLAND_API_KEY`
environment variable (see `data/README.md`).

```bash
python run_lcr_ptal.py    # the Wednesday the feeds cover, or give a date: 2026-12-09
python plot_lcr_ptal.py   # maps the latest output, or the date given
```

Both take the data folder as a second argument (default `../data/lcr`; give `-` as the date
to keep the default one). The outputs go in
`outputs/ptal_<date>/`: `lcr_ptal.gpkg` (the grid, with `ai`, `ptal` and the values by
mode), `stops.gpkg` and the maps in `maps/`.

The worked examples, with their outputs, are the notebooks of the documentation, in
`docs/notebooks/`.
