# Liverpool City Region PTAL

This folder contains two scripts:

- `run_lcr_ptal.py` computes PTAL on a 250 m grid that covers the Liverpool City Region.
- `plot_lcr_ptal.py` maps the results with `plot_ptal_surface`, in the four styles of the LCRCA maps.

The scripts are entirely based on open data, which is downloaded on the first run:

| Data | Source |
| --- | --- |
| Boundary of the Combined Authority | ONS Open Geography Portal (`ons_combined_authorities`) |
| Walking network | OpenStreetMap (`walk_network`) |
| Bus timetables | Bus Open Data Service, north west (`bods_north_west`) |
| Rail timetables (Merseyrail, Northern, ...) | National Rail through Transitland (`uk_rail`) |

The rail timetables require a free Transitland API key. The user has to provide it in the
`TRANSITLAND_API_KEY` environment variable (see `data/README.md`).

```bash
python run_lcr_ptal.py    # the Wednesday covered by the feeds, or a given date: 2026-12-09
python plot_lcr_ptal.py   # maps the latest output, or the one of a given date
```

Both scripts accept the data folder as a second argument (by default, `../data/lcr`). In this case, use `-`
as the first argument to keep the default date. The outputs are saved in `outputs/ptal_<date>/`:

- `lcr_ptal.gpkg` is the grid, with `ai`, `ptal` and the values by mode;
- `stops.gpkg` contains the stops;
- `maps/` contains the maps.

See the notebooks in `docs/notebooks/` for other examples, with their outputs.
