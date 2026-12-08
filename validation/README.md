# Validation against Transport for London's PTAL

This folder compares `compute_ptal` with the PTAL that TfL publishes for all of Greater
London. TfL publishes one point every 100 m, about 160,000 points.

## Data

| File | Source |
| --- | --- |
| `tfl_ptal_2015_grid.zip` | London Datastore, *Public Transport Accessibility Levels* (TfL, 2015, OGL v2): AI and PTAL of each 100 m grid point; `fetch("tfl_ptal_2015")` |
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

Feed date: Wednesday 9 December 2026, AM peak 08:15-09:15. The full grid runs in about
100 s on a laptop.

| | Comparable points | All points |
| --- | ---: | ---: |
| Points | 90,184 | 159,451 |
| Pearson r, AI | 0.85 | 0.82 |
| Spearman ρ, AI | 0.84 | 0.83 |
| Mean AI, TfL / ours | 4.77 / 4.20 | 8.65 / 5.86 |
| Median absolute AI difference | 0.71 | 1.64 |
| Same PTAL band | 62% | 49% |
| Band within one | 90% | 82% |
| Our band lower / higher | 23% / 15% | 38% / 13% |

Taking all points understates the agreement, since the feed has no mainline rail.

On the comparable points, the gap depends on how much access a point has:

| TfL AI | Points | Ours / TfL |
| --- | ---: | ---: |
| 0-2.5 | 12,116 | 1.08 |
| 2.5-5 | 21,211 | 1.01 |
| 5-10 | 18,725 | 0.90 |
| 10-15 | 6,848 | 0.78 |
| 15-25 | 3,988 | 0.73 |
| 25-40 | 1,094 | 0.64 |
| over 40 | 152 | 0.53 |

Points served only by bus (52,279) match closely. Ours over TfL is 0.90 on these points,
and the median difference is 0. With the Underground, the DLR or trams in reach, ours is
lower: 10.7 against 13.7 on average. The confusion matrix is in
`confusion_comparable.csv`.

## Why the two differ

- **Dates.** TfL's grid uses the 2015 timetable; the feed runs from December 2026 to 2027.
  London's bus network changed in between: some routes were cut, others changed or added.
- **Walk network.** TfL uses its own walk network (ITN with pedestrian links). Here it is
  OpenStreetMap, with footpaths, cut-throughs and estate paths that the ITN may lack.
- **Underground routes.** Here a route is a GTFS `route_id`, so one route per
  Underground line. If TfL counts each branch or service pattern of a line as its own route,
  as its earlier method notes suggest, its AI near the Tube is higher. Its 2015 guide does
  not say.
- **Central London buses.** Bus frequencies in central London have been cut since 2015.
  This fits the gap growing with the AI.
- **Service access points.** TfL merges nearby stops into one access point and takes the
  frequency at that access point. Here each GTFS stop is an access point.
