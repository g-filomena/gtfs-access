# Validation against Transport for London's PTAL

The scripts in this folder compare the results of `compute_ptal` with the PTAL published by TfL for all of Greater
London. TfL provides one point every 100 m, that is, about 160,000 points.

## Data

| File | Source |
| --- | --- |
| `tfl_ptal_2015_grid.zip` | London Datastore, *Public Transport Accessibility Levels* (TfL, 2015, OGL v2): Access Index and PTAL of each 100 m grid point; `fetch("tfl_ptal_2015")` |
| `bods_london.zip` | Bus Open Data Service (DfT, OGL v3), GTFS timetables for the London region. It covers London buses, the Underground, the DLR and Tramlink; `fetch("bods_london")` |
| `london_walk.gpkg`, `london_stations.gpkg` | OpenStreetMap (ODbL), through `walk_network` and `osm_stations` (`london_osm.py`) |

The BODS feed does not include the National Rail, Overground and Elizabeth line services. These are included in the
National Rail timetable, which can be converted into GTFS with `cif_to_gtfs`.

For this reason, the main comparison leaves out the points of the grid that may have access to services that are not
included in the feed, namely:

- the points within 960 m, in a straight line, of a station with mainline trains (OSM `railway=station` with
  `train=yes`, or a mainline network or operator);
- the points within 960 m of an Underground station opened after 2015.

As in TfL's method, coaches, river buses and the cable car are not considered, and the DLR is considered as
Underground.

## Run

The notebook `docs/notebooks/london_validation.ipynb` includes the entire comparison and downloads the data to
`data/london/`. It can also consider National Rail, the Overground and the Elizabeth line, and therefore compare all the
points. In this case, the user has to provide one of the following:

- a Transitland API key in `TRANSITLAND_API_KEY` (for the `uk_rail` GTFS);
- the National Rail timetable in CIF, in `data/london/national_rail_cif.zip`.

The same comparison can be run through the scripts, step by step:

```bash
python validation/london_osm.py DATA            # walk network and stations (OSMnx)
python validation/london_stops.py DATA 2026-12-09  # stops and AM-peak frequencies, a term-time Wednesday
python validation/london_tfl_ptal.py DATA OUT
```

The last script writes three files:

- `OUT/metrics.json` contains the measures reported below;
- `OUT/confusion_comparable.csv` compares the bands of TfL with the ones computed here;
- `OUT/ptal_london_cells.csv` contains all the points, with both the AIs.

## Results

The results refer to the timetables of Wednesday 9 December 2026, in the morning peak (08:15-09:15). BODS was used for
buses, the Underground, the DLR and Tramlink, and the National Rail GTFS for the trains, including the Overground and the
Elizabeth line. The 1,619 points near the stations opened since 2015 are not included in the comparison.

| | Compared points | All points |
| --- | ---: | ---: |
| Points | 157,832 | 159,451 |
| Pearson r, Access Index | 0.89 | 0.89 |
| Spearman ρ, Access Index | 0.88 | 0.88 |
| Mean Access Index, TfL / ours | 8.60 / 7.01 | 8.65 / 7.07 |
| Median absolute Access Index difference | 1.26 | 1.27 |
| Same PTAL band | 56% | 56% |
| Band within one | 88% | 88% |
| Our band lower / higher | 28% / 16% | 28% / 16% |

The difference between the two varies with the level of accessibility:

| TfL Access Index | Points | Ours / TfL |
| --- | ---: | ---: |
| 0-2.5 | 15,930 | 1.20 |
| 2.5-5 | 30,342 | 1.08 |
| 5-10 | 36,163 | 0.94 |
| 10-15 | 18,859 | 0.84 |
| 15-25 | 15,613 | 0.76 |
| 25-40 | 6,067 | 0.70 |
| over 40 | 3,657 | 0.57 |

In most of London, where accessibility is low or moderate, the two are similar. In central London and around the main
stations, where accessibility is high, the values computed here are lower.

These results were obtained with `snap="street"`, the default since version 0.7. In this case, each point and stop is
placed on its nearest street, and the walk along the street is considered. With `snap="node"`, as in the previous
versions, the nearest node is reached in a straight line. The correlation is then 0.88, the band is the same at 54% of the
points and the mean Access Index is 6.65. In fact, when the nearest node is at the end of a long street, the walk distance
is overestimated.

## Why the two differ

- **Dates.** TfL's grid is based on the 2015 timetable, while the feed covers the period from December 2026 to 2027. In the
  meantime, the bus network of London changed: some routes were removed, while others were modified or added.
- **Walk network.** TfL uses its own walk network (ITN with pedestrian links). Here, the network is obtained from
  OpenStreetMap, which includes footpaths, cut-throughs and estate paths that may be missing in the ITN.
- **Underground routes.** Here, a route corresponds to a GTFS `route_id`; therefore, each Underground line is one route.
  The previous notes on TfL's method suggest that each branch or service pattern of a line is counted as a separate
  route. If this is the case, the Access Index of TfL near the Underground is higher. The 2015 guide does not specify it.
- **Buses in central London.** The frequency of the buses in central London has decreased since 2015. This is consistent
  with a difference that increases with the Access Index.
- **Service access points.** TfL merges the stops that are close to each other into one access point, and considers the
  frequency at that access point. Here, each GTFS stop is an access point.
- **Elizabeth line.** The central section of the line opened in 2022. Therefore, it is not considered in the 2015 grid.

# Timetable routing: RAPTOR against R5

The script `liverpool_r5.py` compares the two backends of `timetable_travel_time_matrix`: RAPTOR and Conveyal's R5,
through r5py (`backend="r5py"`). The timetable and the places are the same:

- The origins and the destinations are the 112 cells of 500 m within 3 km of the city centre of Liverpool, on both sides
  of the Mersey.
- The timetable is the Bus Open Data Service feed for the North West (`fetch("bods_north_west")`), on Wednesday 16
  December 2026.
- The journeys start every minute from 08:00 to 09:00, with up to four rides and a maximum of 60 minutes. The walking
  speed is 4.8 km/h, and boarding takes one minute.
- RAPTOR uses the OpenStreetMap walking network within 7 km (OSMnx), while R5 builds its own network from BBBike's
  OpenStreetMap extract of Liverpool.

```bash
pip install -e ".[osm,r5]"   # and Java 21
python validation/liverpool_r5.py DATA Liverpool.osm.pbf OUTPUT
```

## Results

| Percentile over the departures | Pairs | RAPTOR − R5, mean | Median absolute difference | 90th percentile | r |
| --- | --- | --- | --- | --- | --- |
| 25th | 11,268 | +1.20 min | 0.88 min | 3.69 min | 0.989 |
| 50th (`time`) | 10,878 | +1.07 min | 0.80 min | 3.42 min | 0.990 |
| 75th | 10,468 | +0.96 min | 0.76 min | 3.17 min | 0.991 |

There are 395 pairs that are only within 60 minutes according to R5, and 226 according to RAPTOR; all of them are close to
the limit. On a server with 72 cores, RAPTOR took 68 seconds and R5 41 (after building its network).

## Why the two differ

- **Whole minutes.** R5 returns whole minutes, rounded down, while the travel times of RAPTOR are exact. This explains
  about half a minute of the mean difference.
- **Walk network.** R5 uses the network built from the extract, while RAPTOR uses the walking network of OSMnx. The
  difference increases with the length of the walks.
- **Location of the points.** Both place each point on its nearest street. This comparison made it possible to identify and
  fix two issues in the previous versions of RAPTOR. In one of them, the nearest node was used, so that short trips were
  1-2 minutes slower. In the other one, points could be placed on small disconnected parts of the network (e.g. a footpath
  cut at the edge of the download), and six cells could not reach any destination.

## Milan

The script `milano_r5.py` repeats the comparison in central Milan, where the metro network is dense and two feeds are
needed. The places are the 112 cells of 500 m within 3 km of the Duomo. The timetables are the ones of ATM (bus, tram,
metro) and Trenord (suburban and regional rail), on a Wednesday (9 December 2026), and the settings are the same. R5
builds its network from Geofabrik's extract of north-west Italy, cut to the city with `osmium extract -b
9.04,45.38,9.34,45.55`. Since R5 does not accept the empty `calendar.txt` of ATM, the feeds are first read and written
again without it.

```bash
python validation/milano_r5.py DATA Milano.osm.pbf OUTPUT
```

| Percentile over the departures | Pairs | RAPTOR − R5, mean | Median absolute difference | 90th percentile | r |
| --- | --- | --- | --- | --- | --- |
| 25th | 12,544 | +0.70 min | 0.71 min | 1.95 min | 0.988 |
| 50th (`time`) | 12,544 | +0.70 min | 0.69 min | 1.93 min | 0.989 |
| 75th | 12,544 | +0.71 min | 0.70 min | 1.94 min | 0.989 |

All the pairs are within 60 minutes for both backends. RAPTOR took 39 seconds and R5 62. The difference is smaller than in
Liverpool and is mostly explained by the whole minutes of R5. In fact, in a dense city, the walks at the two ends of a
journey are short.
