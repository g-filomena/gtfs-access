"""Compare ``timetable_travel_time_matrix``'s RAPTOR with R5 (through r5py) on central Liverpool.

Origins and destinations are the 500 m cells within 3 km of the city centre, on both sides
of the Mersey; departures every minute from 08:00 to 09:00 on a weekday of the Bus Open
Data Service feed for the North West (``fetch("bods_north_west")``), with up to four rides
and 60 minutes. RAPTOR walks on the OpenStreetMap walking network within 7 km (OSMnx);
R5 on its own network, built from an OpenStreetMap extract of the area (``PBF``, for
example BBBike's ``Liverpool.osm.pbf``).

It needs the ``osm`` and ``r5`` extras and Java 21. Run::

    python validation/liverpool_r5.py DATA PBF OUTPUT

and it writes both matrices to ``OUTPUT`` and prints how they compare.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

import gtfs_access as ga

CRS = "EPSG:27700"
CENTRE = (53.405, -2.98)  # lat, lon: Liverpool's city centre, by the Mersey


def compare(raptor: pd.DataFrame, r5: pd.DataFrame) -> None:
    both = raptor.merge(r5, on=["origin", "destination"], suffixes=("_raptor", "_r5"))
    for column in ("time_p25", "time", "time_p75"):
        difference = both[f"{column}_raptor"] - both[f"{column}_r5"]
        correlation = both[f"{column}_raptor"].corr(both[f"{column}_r5"])
        print(
            f"{column}: {difference.notna().sum()} pairs, mean difference "
            f"{difference.mean():+.2f} min, median absolute {difference.abs().median():.2f}, "
            f"90th percentile {difference.abs().quantile(0.9):.2f}, r {correlation:.3f}"
        )
    print(f"only RAPTOR {len(raptor) - len(both)} pairs, only R5 {len(r5) - len(both)}")
    difference = both["time_raptor"] - both["time_r5"]
    bands = pd.cut(both["time_r5"], [-1, 10, 20, 30, 40, 50, 60])
    print(difference.groupby(bands, observed=True).agg(["count", "mean", "median"]).round(2))


def main(data: Path, pbf: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    feed = ga.fetch("bods_north_west", data)
    centre = gpd.GeoSeries([Point(CENTRE[1], CENTRE[0])], crs=4326).to_crs(CRS).iloc[0]
    nodes, edges = ga.walk_network(
        point=CENTRE, dist=7000, crs=CRS, cache=data / "liverpool_walk_7km.gpkg"
    )
    area = gpd.GeoDataFrame(geometry=[centre.buffer(3000)], crs=CRS)
    cells = ga.create_square_grid(area, 500)
    cells = cells.loc[cells.centroid.within(centre.buffer(3000))].reset_index(drop=True)
    date = ga.common_service_date([feed])
    print(f"{len(cells)} cells, {date}")
    options = dict(
        date=date,
        departure="08:00:00",
        window=60,
        max_time=60,
        max_rides=4,
        percentiles=(25, 50, 75),
    )

    start = time.perf_counter()
    raptor = ga.timetable_travel_time_matrix([feed], nodes, edges, cells, cells, step=1, **options)
    print(f"RAPTOR: {time.perf_counter() - start:.0f} s, {len(raptor)} pairs")
    raptor.to_csv(output / "raptor.csv", index=False)

    start = time.perf_counter()
    r5 = ga.timetable_travel_time_matrix(
        [feed], None, None, cells, cells, backend="r5py", osm_pbf=pbf, **options
    )
    print(f"R5: {time.perf_counter() - start:.0f} s, {len(r5)} pairs")
    r5.to_csv(output / "r5.csv", index=False)
    compare(raptor, r5)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
