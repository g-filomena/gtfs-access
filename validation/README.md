# Validation against Transport for London's PTAL

This folder compares `compute_ptal` with the PTAL that TfL publishes for all of Greater
London. TfL publishes one point every 100 m, about 160,000 points.

## Data

| File | Source |
| --- | --- |
| `tfl_ptal_2015_grid.zip` | London Datastore, *Public Transport Accessibility Levels* (TfL, 2015, OGL v2): Access Index and PTAL of each 100 m grid point; `fetch("tfl_ptal_2015")` |
| `bods_london.zip` | Bus Open Data Service (DfT, OGL v3), GTFS timetables for the London region. It covers London buses, the Underground, the DLR and Tramlink; `fetch("bods_london")` |
| `london_walk.gpkg`, `london_stations.gpkg` | OpenStreetMap (ODbL), through `walk_network` and `osm_stations` (`london_osm.py`) |

The BODS feed has no National Rail, Overground or Elizabeth line services; they are in the
National Rail timetable, which `cif_to_gtfs` converts to GTFS.

To compare like with like, the main comparison leaves out the grid points that might have
access to services the feed does not carry:

- points within 960 m in a straight line of a station with mainline trains (OSM
  `railway=station` with `train=yes`, or a mainline network or operator);
- points within 960 m of an Underground station opened after 2015.

TfL leaves out coaches, river buses and the cable car, so the comparison does too. The DLR
counts as Underground, as in TfL's method.

## Run

The notebook `docs/notebooks/london_validation.ipynb` runs the whole comparison, downloading
what it needs into `data/london/`; with a Transitland API key in `TRANSITLAND_API_KEY` (for
the `uk_rail` GTFS), or the National Rail timetable in CIF in
`data/london/national_rail_cif.zip`, it also counts National Rail, the
Overground and the Elizabeth line, and compares every point. The scripts do the same in
steps:

```bash
python validation/london_osm.py DATA            # walk network and stations (OSMnx)
python validation/london_stops.py DATA 2026-12-09  # stops and AM-peak frequencies, a term-time Wednesday
python validation/london_tfl_ptal.py DATA OUT
```

The last step writes three files:

- `OUT/metrics.json`;
- `OUT/confusion_comparable.csv`: TfL bands against ours;
- `OUT/ptal_london_cells.csv`: every point, with both AIs.

## Results

Timetables of Wednesday 9 December 2026, AM peak 08:15-09:15: BODS for buses, the
Underground, the DLR and Tramlink, and the National Rail GTFS (with the Overground and the
Elizabeth line). The comparison leaves out the 1,619 points near stations opened since 2015.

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

The gap depends on how much access a point has:

| TfL Access Index | Points | Ours / TfL |
| --- | ---: | ---: |
| 0-2.5 | 15,930 | 1.20 |
| 2.5-5 | 30,342 | 1.08 |
| 5-10 | 36,163 | 0.94 |
| 10-15 | 18,859 | 0.84 |
| 15-25 | 15,613 | 0.76 |
| 25-40 | 6,067 | 0.70 |
| over 40 | 3,657 | 0.57 |

Where access is low or middling, most of London, the two agree; where it is high, in
central London and around the big stations, ours is lower.

These are with `snap="street"`, the default since 0.7: each point and stop is placed on its
nearest street and walks along it. With `snap="node"`, the nearest street node reached in a
straight line, as before, the correlation is 0.88, the same band 54% and the mean Access Index 6.65:
walks to a node at the far end of a long street overstated the distance.

## Why the two differ

- **Dates.** TfL's grid uses the 2015 timetable; the feed runs from December 2026 to 2027.
  London's bus network changed in between: some routes were cut, others changed or added.
- **Walk network.** TfL uses its own walk network (ITN with pedestrian links). Here it is
  OpenStreetMap, with footpaths, cut-throughs and estate paths that the ITN may lack.
- **Underground routes.** Here a route is a GTFS `route_id`, so one route per
  Underground line. If TfL counts each branch or service pattern of a line as its own route,
  as its earlier method notes suggest, its Access Index near the Tube is higher. Its 2015 guide does
  not say.
- **Central London buses.** Bus frequencies in central London have been cut since 2015.
  This fits the gap growing with the Access Index.
- **Service access points.** TfL merges nearby stops into one access point and takes the
  frequency at that access point. Here each GTFS stop is an access point.
- **The Elizabeth line.** Its core, through central London, opened in 2022; the 2015 grid
  cannot count it.

# Timetable routing: RAPTOR against R5

`liverpool_r5.py` compares the RAPTOR of `timetable_travel_time_matrix` with Conveyal's R5,
through r5py (`backend="r5py"`), on the same timetable and the same places:

- the 112 cells of 500 m within 3 km of Liverpool's city centre, on both sides of the
  Mersey, as origins and destinations;
- the Bus Open Data Service feed for the North West (`fetch("bods_north_west")`), on
  Wednesday 16 December 2026;
- departures every minute from 08:00 to 09:00, up to four rides, 60 minutes at most,
  walking at 4.8 km/h, a minute to board;
- for RAPTOR, the OpenStreetMap walking network within 7 km (OSMnx); for R5, its own
  network, built from BBBike's OpenStreetMap extract of Liverpool.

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

395 pairs are within 60 minutes for R5 only, and 226 for RAPTOR only, all near the limit.
RAPTOR took 68 seconds, R5 41 (once its network was built), on a 72-core server.

## Why the two differ

- **Whole minutes.** R5 reports whole minutes, rounded down; RAPTOR's times are exact,
  which accounts for about half a minute of the mean difference.
- **Walk network.** R5 walks on the network it builds from the extract, RAPTOR on OSMnx's
  walking network; the difference grows with the walks of a trip.
- **Placing points.** Both place a point on its nearest street and walk the rest. An
  earlier version of RAPTOR took the nearest street node instead, and was 1-2 minutes
  slower on short trips; one that placed points on the network's islands (a footpath cut
  off at the edge of the download) left six cells unable to reach anything. Both were
  fixed by this comparison.

## Milan: a dense metro, two feeds

`milano_r5.py` repeats the comparison on central Milan: the 112 cells of 500 m within 3 km of
the Duomo, the timetables of ATM (bus, tram, metro) and Trenord (suburban and regional rail)
together, on a Wednesday (9 December 2026), with the same settings. R5 builds its network
from Geofabrik's extract of north-west Italy, cut to the city with `osmium extract -b
9.04,45.38,9.34,45.55`; it rejects ATM's empty `calendar.txt`, so it gets the feeds read,
written again without it.

```bash
python validation/milano_r5.py DATA Milano.osm.pbf OUTPUT
```

| Percentile over the departures | Pairs | RAPTOR − R5, mean | Median absolute difference | 90th percentile | r |
| --- | --- | --- | --- | --- | --- |
| 25th | 12,544 | +0.70 min | 0.71 min | 1.95 min | 0.988 |
| 50th (`time`) | 12,544 | +0.70 min | 0.69 min | 1.93 min | 0.989 |
| 75th | 12,544 | +0.71 min | 0.70 min | 1.94 min | 0.989 |

Every pair is within 60 minutes for both. RAPTOR took 39 seconds, R5 62. The difference is
smaller than in Liverpool, and about what R5's rounding down to whole minutes accounts for:
in a dense city, the walks at either end are short.
