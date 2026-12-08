"""Validate ``gtfs_access.compute_ptal`` against Transport for London's published PTAL grid.

Inputs, in ``DATA`` (see ``validation/README.md`` for where each comes from):

* TfL's 2015 PTAL grid, downloaded by ``fetch("tfl_ptal_2015")`` and cached as ``ptal2015_grid.csv``,
  one point every 100 m with its access index (``AI2015``) and band (``PTAL2015``);
* ``london_walk.gpkg``: the OpenStreetMap walk network of Greater London (layers ``nodes``,
  ``edges``, EPSG:27700);
* ``london_stations.gpkg``: OpenStreetMap railway stations, to locate National Rail,
  Overground and Elizabeth line services, which the bus feed does not include;
* ``bods_stops_ampeak.gpkg``: stops by route with their frequency in the 08:15-09:15 peak of
  a term-time Wednesday, from the Bus Open Data Service GTFS for London (buses, Underground,
  DLR, Tramlink), made with ``feed_to_gdfs(..., time_window=PTAL_AM_PEAK, date=...)``.

Run::

    python validation/london_tfl_ptal.py DATA OUTPUT
"""

from __future__ import annotations

import json
import sys
import time
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd

from gtfs_access import compute_ptal, fetch

BANDS = ["0", "1a", "1b", "2", "3", "4", "5", "6a", "6b"]
# Stations opened after 2015: TfL's 2015 grid cannot count them.
OPENED_AFTER_2015 = ("Battersea Power Station", "Nine Elms", "Barking Riverside")
NEW_ELIZABETH_LINE = ("Canary Wharf", "Custom House", "Woolwich")


def load_tfl_grid(data: Path) -> gpd.GeoDataFrame:
    csv = data / "ptal2015_grid.csv"
    if csv.exists():
        grid = pd.read_csv(csv, dtype={"PTAL2015": str})
    else:
        with zipfile.ZipFile(fetch("tfl_ptal_2015", data)) as archive:
            (xlsx,) = [name for name in archive.namelist() if name.endswith(".xlsx")]
            grid = pd.read_excel(archive.open(xlsx), dtype={"PTAL2015": str})
        grid.to_csv(csv, index=False)
    return gpd.GeoDataFrame(grid, geometry=gpd.points_from_xy(grid["X"], grid["Y"]), crs=27700)


def load_stops(data: Path) -> gpd.GeoDataFrame:
    stops = gpd.read_file(data / "bods_stops_ampeak.gpkg")
    stops["route_type"] = pd.to_numeric(stops["route_type"])
    # TfL counts the DLR with the Underground; the feed codes it as rail.
    dlr = stops["agency"].fillna("").str.contains("Docklands Light Railway")
    stops.loc[dlr, "route_type"] = 1
    # Coaches (National Express, FlixBus, airport and tour coaches) are not in TfL's BusNet.
    coaches = stops["route_type"].between(200, 299)
    return stops.loc[~coaches].copy()


def rail_stations(data: Path) -> gpd.GeoDataFrame:
    """Stations with National Rail, Overground, Elizabeth line or Heathrow trains."""
    stations = gpd.read_file(data / "london_stations.gpkg")
    network = stations["network"].fillna("")
    mainline = network.str.contains("National Rail|Overground|Elizabeth|Heathrow")
    # Some termini are tagged by operator only; ``train=yes`` alone also marks Tube stations.
    untagged = network.eq("") & stations["train"].eq("yes") & stations["subway"].ne("yes")
    return stations.loc[mainline | untagged]


def band_index(bands: pd.Series) -> pd.Series:
    return bands.astype(str).map({band: i for i, band in enumerate(BANDS)})


def pearson(a: pd.Series, b: pd.Series) -> float:
    # elementwise, without BLAS (np.corrcoef crashes on some Windows numpy builds)
    da, db = a - a.mean(), b - b.mean()
    return float((da * db).sum() / ((da * da).sum() * (db * db).sum()) ** 0.5)


def compare(cells: pd.DataFrame) -> dict:
    ours, tfl = cells["ai"], cells["AI2015"]
    ours_band, tfl_band = band_index(cells["ptal"]), band_index(cells["PTAL2015"])
    return {
        "cells": int(len(cells)),
        "pearson_ai": round(pearson(ours, tfl), 3),
        "spearman_ai": round(pearson(ours.rank(), tfl.rank()), 3),
        "mean_ai_tfl": round(float(tfl.mean()), 2),
        "mean_ai_ours": round(float(ours.mean()), 2),
        "median_abs_diff_ai": round(float((ours - tfl).abs().median()), 2),
        "band_exact": round(float((ours_band == tfl_band).mean()), 3),
        "band_within_one": round(float(((ours_band - tfl_band).abs() <= 1).mean()), 3),
        "band_ours_lower": round(float((ours_band < tfl_band).mean()), 3),
        "band_ours_higher": round(float((ours_band > tfl_band).mean()), 3),
    }


def main(data: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    start = time.time()
    grid = load_tfl_grid(data)
    nodes = gpd.read_file(data / "london_walk.gpkg", layer="nodes")
    edges = gpd.read_file(data / "london_walk.gpkg", layer="edges")
    stops = load_stops(data)
    print(f"inputs: {len(grid)} cells, {len(nodes)} nodes, {len(stops)} stop-routes", flush=True)

    scored = compute_ptal(nodes, edges, grid, stops, diagnostics=True)
    print(f"PTAL computed in {time.time() - start:.0f} s", flush=True)

    # Cells whose TfL PTAL may differ in what it counts: stations opened after 2015 within
    # 960 m (straight line, so at least as far on foot), and, without the National Rail
    # timetable, mainline stations.
    stations = gpd.read_file(data / "london_stations.gpkg")
    network = stations["network"].fillna("")
    new = stations.loc[
        stations["name"].isin(OPENED_AFTER_2015)
        | (network.str.contains("Elizabeth") & stations["name"].isin(NEW_ELIZABETH_LINE))
    ]
    with_rail = pd.to_numeric(stops["route_type"]).eq(2).any()
    if with_rail:
        near_rail = pd.Series(False, index=scored.index)
    else:
        rail = rail_stations(data)
        near_rail = scored.geometry.distance(rail.geometry.union_all()) <= 960
    near_new = scored.geometry.distance(new.geometry.union_all()) <= 960 if len(new) else False
    scored["comparable"] = ~(near_rail | near_new)

    columns = [c for c in scored.columns if c != "geometry"]
    scored[columns].to_csv(output / "ptal_london_cells.csv", index=False)

    comparable = scored.loc[scored["comparable"]]
    results = {
        "comparable_cells": compare(comparable),
        "all_cells": compare(scored),
        "excluded_near_rail": int(near_rail.sum()),
        "seconds": round(time.time() - start),
    }
    confusion = pd.crosstab(
        comparable["PTAL2015"].astype(str), comparable["ptal"].astype(str)
    ).reindex(index=BANDS, columns=BANDS, fill_value=0)
    confusion.index.name, confusion.columns.name = "TfL 2015", "gtfs_access"
    confusion.to_csv(output / "confusion_comparable.csv")
    (output / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(confusion)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
