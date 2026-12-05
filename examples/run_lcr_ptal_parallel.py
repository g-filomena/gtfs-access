"""Parallel PTAL for the Liverpool City Region (run on a many-core server).

Expects ROOT/{nodes.gkpg,edges_ped.gpkg,LCR-Boundary.gpkg,stops_route_level.gpkg}; the stops file is the one
written by run_lcr_ptal.py. Usage: python run_lcr_ptal_parallel.py ROOT [n_workers]
"""
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / "src" / "gtfs_access"
spec = importlib.util.spec_from_file_location("gtfs_access", PKG / "__init__.py", submodule_search_locations=[str(PKG)])
mod = importlib.util.module_from_spec(spec)
sys.modules["gtfs_access"] = mod
spec.loader.exec_module(mod)
from gtfs_access import compute_ptal_by_mode, create_square_grid  # noqa: E402

CRS = "EPSG:27700"
GRID = 250


def _chunk(args):
    root, grid_chunk = args
    nodes = gpd.read_file(root / "nodes.gkpg")
    edges = gpd.read_file(root / "edges_ped.gpkg")
    stops = gpd.read_file(root / "stops_route_level.gpkg")
    return compute_ptal_by_mode(nodes, edges, grid_chunk, stops)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    area = gpd.read_file(root / "LCR-Boundary.gpkg").to_crs(CRS).unary_union
    nodes = gpd.read_file(root / "nodes.gkpg")
    grid = create_square_grid(nodes, side_length=GRID, study_area=area)
    print("grid cells", len(grid), flush=True)
    chunks = [(root, grid.iloc[idx]) for idx in np.array_split(np.arange(len(grid)), workers * 2)]
    with ProcessPoolExecutor(workers) as pool:
        parts = []
        for i, part in enumerate(pool.map(_chunk, chunks), 1):
            parts.append(part)
            print(f"chunk {i}/{len(chunks)}", flush=True)
    ptal = gpd.GeoDataFrame(pd.concat(parts).sort_values("cell_id").drop(columns="centroid"), geometry="geometry", crs=CRS)
    ptal.to_file(root / "lcr_ptal_by_mode.gpkg", layer="ptal", driver="GPKG")
    print(ptal["ix"].describe())
    print(ptal.groupby("dominant_mode")["ix"].agg(["count", "mean", "median"]))
