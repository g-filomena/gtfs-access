"""Compare ``timetable_travel_time_matrix``'s RAPTOR with R5 (through r5py) on central Milan.

As ``liverpool_r5.py``, on the 500 m cells within 3 km of the Duomo, with the timetables of
ATM (bus, tram, metro) and Trenord (suburban and regional rail) on a Wednesday: a dense
metro, and two feeds at once. RAPTOR walks on the OpenStreetMap walking network within
7 km (OSMnx); R5 on its own, from an extract of the area (``PBF``: Geofabrik's
``nord-ovest`` cut with ``osmium extract -b 9.04,45.38,9.34,45.55``). R5 rejects ATM's
empty ``calendar.txt``, so it gets the feeds read, written again without it.

It needs the ``osm`` and ``r5`` extras and Java 21. Run::

    python validation/milano_r5.py DATA PBF OUTPUT

and it writes both matrices to ``OUTPUT`` and prints how they compare.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Point

import gtfs_access as ga

sys.path.insert(0, str(Path(__file__).parent))
from liverpool_r5 import compare  # noqa: E402

CRS = "EPSG:32632"
DUOMO = (45.4642, 9.1900)  # lat, lon


def main(data: Path, pbf: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    feeds = [ga.fetch(key, data) for key in ("milano_atm", "lombardia_trenord")]
    centre = gpd.GeoSeries([Point(DUOMO[1], DUOMO[0])], crs=4326).to_crs(CRS).iloc[0]
    nodes, edges = ga.walk_network(
        point=DUOMO, dist=7000, crs=CRS, cache=data / "milano_walk_7km.gpkg"
    )
    area = gpd.GeoDataFrame(geometry=[centre.buffer(3000)], crs=CRS)
    cells = ga.create_square_grid(area, 500)
    cells = cells.loc[cells.centroid.within(centre.buffer(3000))].reset_index(drop=True)
    date = ga.common_service_date(feeds, "wednesday")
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
    raptor = ga.timetable_travel_time_matrix(feeds, nodes, edges, cells, cells, step=1, **options)
    print(f"RAPTOR: {time.perf_counter() - start:.0f} s, {len(raptor)} pairs")
    raptor.to_csv(output / "raptor.csv", index=False)

    start = time.perf_counter()
    # R5 rejects ATM's empty calendar.txt: the feeds read are written again without it
    read = [
        ga.read_feed(feed, time_window=("05:00:00", "13:00:00"), shapes=False) for feed in feeds
    ]
    r5 = ga.timetable_travel_time_matrix(
        read, None, None, cells, cells, backend="r5py", osm_pbf=pbf, **options
    )
    print(f"R5: {time.perf_counter() - start:.0f} s, {len(r5)} pairs")
    r5.to_csv(output / "r5.csv", index=False)
    compare(raptor, r5)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
