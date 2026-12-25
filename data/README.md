# data

This folder contains the downloads and the outputs, which are not tracked in git (except for this README).

By default, `gtfs_access.fetch` downloads the open feeds to this folder. The user can provide another folder, also
through `$GTFS_ACCESS_DATA`. Next to each file, the function writes `<file>.source.json` with the URL, the publisher,
the licence, the attribution and the time of the download. `walk_network` saves the HTTP cache of OpenStreetMap in
`osm_cache/`.

## Sources

| Key | Data | Publisher | Licence |
| --- | --- | --- | --- |
| `bods_<region>` | Bus timetables, GTFS, by region (London also has Underground, DLR and Tramlink) | Department for Transport, [Bus Open Data Service](https://data.bus-data.dft.gov.uk/) | [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) |
| `milano_atm` | ATM metro, tram and bus, GTFS | AMAT, [Comune di Milano open data](https://dati.comune.milano.it/dataset/ds929-orari-del-trasporto-pubblico-locale-nel-comune-di-milano-in-formato-gtfs) | [CC BY](https://opendefinition.org/licenses/cc-by/) |
| `lombardia_trenord` | Trenord regional and suburban trains, GTFS | Trenord, [Regione Lombardia open data](https://www.dati.lombardia.it/d/3z4k-mxz9) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `tfl_ptal_2015` | PTAL 2015, one point every 100 m | Transport for London, [London Datastore](https://data.london.gov.uk/dataset/public-transport-accessibility-levels) | [Open Government Licence v2.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/2/) |
| `uk_rail` | National Rail, Overground and Elizabeth line, GTFS; needs a free API key in `TRANSITLAND_API_KEY` | National Rail Enquiries timetable, converted by Interline, [Transitland](https://www.transit.land/feeds/f-uk~rail) | [NRE Open Data Licence v3.0](https://opendata.nationalrail.co.uk/terms) for the timetables, TfL open data, OGL v3.0 for NaPTAN stops, ODbL 1.0 for the shapes (map-matched on OpenStreetMap); "Powered by National Rail Enquiries" |
| `ons_combined_authorities` | Boundaries of England's combined authorities, clipped to the coastline | Office for National Statistics, [Open Geography Portal](https://geoportal.statistics.gov.uk/) | [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) |
| `naptan` | Stops and stations of Great Britain, with coordinates | Department for Transport, [NaPTAN](https://beta-naptan.dft.gov.uk/) | [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/) |
| (OSMnx) | Walking networks, boundaries, stations | [OpenStreetMap](https://www.openstreetmap.org/copyright) | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/), "© OpenStreetMap contributors" |

The function `gtfs_access.sources_table()` returns the same list, with the attribution of each source.

`uk_rail` requires a Transitland API key. To obtain it, sign in at [transit.land](https://www.transit.land) and create a
key (the free plan is sufficient). The key has to be provided in the `TRANSITLAND_API_KEY` environment variable. `fetch`
sends it with the request and never writes it to disk. If a key is not available, the National Rail timetable in CIF
(from Network Rail Open Data or the National Rail Data Portal) can be converted into GTFS with `cif_to_gtfs`.

## Folders

- `milano/` contains the data used in the notebooks: the ATM and Trenord feeds (`fetch`), the boundary of the Comune and
  the walking networks from OpenStreetMap (`walk.gpkg`, `walk_centre.gpkg`). It also contains the 2025 feeds and the
  previous multiplex and isochrone outputs (`feeds_2025/`, `outputs/`).
- `london/` contains the data used in the validation: the BODS London feed, TfL's 2015 PTAL grid, and the walking
  network and the stations from OpenStreetMap.
- `lcr/` refers to the Liverpool City Region. It contains the BODS North West feed and the walking network (`walk.gpkg`)
  used in `examples/run_lcr_ptal.py`, whose outputs are saved in `outputs/ptal_<date>/`. It also contains some data from
  previous work: the census layers (`LCR-*.gpkg`), the 2025 GTFS zips (`feeds_2025/`, with the expired 2021 rail feed),
  the previous walking network (`network/`) and its outputs (`outputs/ptal/`).
- `uk_rail.zip`, `naptan_stops.csv` and `ons_combined_authorities.geojson` are national files, used for more than one
  area.
- `osm_cache/` is the HTTP cache of OSMnx.
