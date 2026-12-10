import io
import json
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, box

import gtfs_access as ga
import gtfs_access.population as gp

CRS = "EPSG:32632"


def _cells(xs, ys, size, crs=CRS):
    return gpd.GeoDataFrame(
        geometry=[box(x, y, x + size, y + size) for y in ys for x in xs], crs=crs
    )


def test_areal_interpolation_keeps_the_counts():
    # two areas of 100 people each, a grid that covers the first whole and half the second
    areas = gpd.GeoDataFrame(
        {"population": [100, 100]},
        geometry=[box(0, 0, 200, 200), box(200, 0, 400, 200)],
        crs=CRS,
    )
    grid = _cells([0, 100, 200], [0, 100], 100)
    out = ga.areal_interpolation(areas, grid)
    assert out["population"].sum() == pytest.approx(150)
    assert out["population"].tolist() == pytest.approx([25, 25, 25, 25, 25, 25])
    assert out.index.equals(grid.index)


def test_areal_interpolation_needs_metres():
    areas = gpd.GeoDataFrame({"population": [1]}, geometry=[box(9, 45, 9.1, 45.1)], crs=4326)
    with pytest.raises(ValueError, match="projected"):
        ga.areal_interpolation(areas, areas)


def test_ghsl_tiles_of_milan_and_liverpool():
    assert ga.ghsl_tiles(Point(9.19, 45.46).buffer(0.01)) == [(4, 19)]
    assert ga.ghsl_tiles(Point(-2.98, 53.41).buffer(0.01)) == [(3, 18)]
    # the tiles meet at x = -41 km, about 0.6 degrees west of Greenwich in London
    assert ga.ghsl_tiles(box(-0.5, 51.3, 0.3, 51.7)) == [(3, 19)]
    assert ga.ghsl_tiles(box(-1.0, 51.3, 0.3, 51.7)) == [(3, 18), (3, 19)]


def test_istat_sections_from_the_region_file(tmp_path):
    x, y = 500_000, 5_000_000
    sections = gpd.GeoDataFrame(
        {
            "SEZ21": [1, 2, 3, 8888888],
            "SEZ21_ID": [1, 2, 3, 151468888888],
            "PRO_COM": 15146,
            "POP21": [10, 20, 30, 8545],
            "FAM21": [4, 8, 12, 8000],
        },
        geometry=[
            box(x, y, x + 100, y + 100),
            box(x + 100, y, x + 200, y + 100),
            box(x + 5000, y, x + 5100, y + 100),
            box(x + 150, y + 40, x + 160, y + 50),  # the residents of no fixed abode
        ],
        crs=CRS,
    )
    shp = tmp_path / "shp"
    shp.mkdir()
    sections.to_file(shp / "R03_21_WGS84.shp")
    with zipfile.ZipFile(tmp_path / "istat_R03_21.zip", "w") as archive:
        for file in shp.iterdir():
            archive.write(file, f"SHP/{file.name}")
    area = gpd.GeoSeries([box(500_000, 5_000_000, 500_300, 5_000_100)], crs=CRS)
    out = ga.istat_sections(area, "Lombardia", folder=tmp_path)
    assert out["SEZ21_ID"].tolist() == [1, 2]
    assert out["population"].tolist() == [10, 20]
    assert "ISTAT" in out.attrs["attribution"]


def test_ons_output_areas_join_the_census_counts(tmp_path, monkeypatch):
    boundaries = gpd.GeoDataFrame(
        {"OA21CD": ["E1", "E2"], "LSOA21CD": "L", "LSOA21NM": "Liverpool 001A"},
        geometry=[box(-3.0, 53.40, -2.99, 53.41), box(-2.99, 53.40, -2.98, 53.41)],
        crs=4326,
    )
    monkeypatch.setattr(gp, "_output_area_boundaries", lambda area, folder: boundaries)
    counts = pd.DataFrame(
        {
            "date": 2021,
            "geography": ["E1", "E2"],
            "geography code": ["E1", "E2"],
            "Residence type: Total; measures: Value": [250, 300],
        }
    )
    with zipfile.ZipFile(tmp_path / "census2021-ts001.zip", "w") as archive:
        archive.writestr("census2021-ts001-oa.csv", counts.to_csv(index=False))
    out = ga.ons_output_areas(box(-3.0, 53.40, -2.98, 53.41), crs=27700, folder=tmp_path)
    assert out["population"].tolist() == [250, 300]
    assert out.crs.to_epsg() == 27700


def test_eurostat_population_reads_the_cells_of_the_area(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    values = np.array([[0, 5, 10], [20, -1, 40]], dtype="float32")
    with rasterio.open(
        tmp_path / "eurostat_census_grid_2021_1km.tif",
        "w",
        driver="GTiff",
        width=3,
        height=2,
        count=1,
        dtype="float32",
        crs="EPSG:3035",
        transform=from_origin(4_000_000, 2_502_000, 1000, 1000),
        nodata=-1,
    ) as raster:
        raster.write(values, 1)
    area = gpd.GeoSeries([box(4_000_000, 2_500_000, 4_003_000, 2_502_000)], crs=3035)
    out = ga.eurostat_population(area.buffer(-10), folder=tmp_path)
    # the empty cell and the one without data are left out
    assert sorted(out["population"]) == [5, 10, 20, 40]
    assert out.geometry.area.tolist() == pytest.approx([1e6] * 4)
    # an area over part of the first and last columns: their cells too
    part = gpd.GeoSeries([box(4_000_400, 2_500_100, 4_002_600, 2_501_900)], crs=3035)
    assert sorted(ga.eurostat_population(part, folder=tmp_path)["population"]) == [5, 10, 20, 40]


def test_istat_workplaces_join_the_2011_census_of_industry(tmp_path):
    x, y = 500_000, 5_000_000
    sections = gpd.GeoDataFrame(
        {"SEZ2011": [151460000001, 151460000002, 151460000003], "PRO_COM": 15146},
        geometry=[
            box(x, y, x + 100, y + 100),
            box(x + 100, y, x + 200, y + 100),
            box(x + 5000, y, x + 5100, y + 100),
        ],
        crs=CRS,
    )
    folder = tmp_path / "R03_11_WGS84"
    folder.mkdir()
    sections.to_file(folder / "R03_11_WGS84.shp")
    with zipfile.ZipFile(tmp_path / "istat_R03_11_WGS84.zip", "w") as archive:
        for file in folder.iterdir():
            archive.write(file, f"R03_11_WGS84/{file.name}")
    units = (
        "TIPO_SOGGETTO;CODREG;PROCOM;NSEZ;ATECO3;NUM_UNITA;ADDETTI;ALTRI_RETRIB;VOLONTARI\n"
        "IM;3;15146;1;829;2;7;;\n"
        "IM;3;15146;1;478;1;3;;\n"
        "IP;3;15146;1;841;1;40;;\n"
        "NP;3;15146;3;949;1;2;;\n"
    )
    with zipfile.ZipFile(tmp_path / "istat_dati-sce_2011.zip", "w") as archive:
        archive.writestr("Dati_SCE_2011\\Sez_AttivitaEconomica\\03_AttEcon_SCE_2011.txt", units)
    area = gpd.GeoSeries([box(x, y, x + 300, y + 100)], crs=CRS)
    out = ga.istat_workplaces(area, "Lombardia", folder=tmp_path)
    assert out["SEZ2011"].tolist() == [151460000001, 151460000002]
    assert out["workers"].tolist() == [50, 0]
    assert out[["firm_workers", "public_workers", "nonprofit_workers", "units"]].iloc[
        0
    ].tolist() == [10, 40, 0, 4]
    assert "industria" in out.attrs["attribution"]


def test_ons_workplace_population(tmp_path, monkeypatch):
    boundaries = gpd.GeoDataFrame(
        {"OA21CD": ["E1", "E2"], "LSOA21CD": "L", "LSOA21NM": "Liverpool 001A"},
        geometry=[box(-3.0, 53.40, -2.99, 53.41), box(-2.99, 53.40, -2.98, 53.41)],
        crs=4326,
    )
    monkeypatch.setattr(gp, "_output_area_boundaries", lambda area, folder: boundaries)
    with zipfile.ZipFile(tmp_path / "census2021-wp001.zip", "w") as archive:
        archive.writestr("WP001_oa.csv", "Output Areas Code,Count\nE1,5134\n")
    out = ga.ons_workplace_population(box(-3.0, 53.40, -2.98, 53.41), folder=tmp_path)
    assert out["workers"].tolist() == [5134, 0]


def test_output_area_pages_are_checked_and_retried(tmp_path, monkeypatch):
    def feature(code, x):
        return {
            "type": "Feature",
            "properties": {"OA21CD": code, "LSOA21CD": "L", "LSOA21NM": "N"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[x, 53.4], [x + 0.001, 53.4], [x + 0.001, 53.401], [x, 53.4]]],
            },
        }

    pages = [
        {"error": {"code": 500, "message": "busy"}},  # an error, with HTTP 200
        {"features": [feature("E1", -2.98)], "properties": {"exceededTransferLimit": True}},
        {"features": [feature("E2", -2.97)]},
    ]
    calls = []

    def urlopen(request, timeout):
        calls.append(request.full_url)
        return io.BytesIO(json.dumps(pages.pop(0)).encode())

    monkeypatch.setattr(gp.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(gp.time, "sleep", lambda seconds: None)
    area = gpd.GeoSeries([box(-2.99, 53.39, -2.96, 53.41)], crs=4326)
    found = gp._output_area_boundaries(area, tmp_path)
    assert found["OA21CD"].tolist() == ["E1", "E2"] and len(calls) == 3
    assert len(list(tmp_path.glob("ons_output_areas_2021_*.gpkg"))) == 1
    # an answer that stops short is an error, and nothing is kept
    other = gpd.GeoSeries([box(-1.99, 53.39, -1.96, 53.41)], crs=4326)
    pages[:] = [{"features": [], "exceededTransferLimit": True}]
    with pytest.raises(RuntimeError, match="gave none"):
        gp._output_area_boundaries(other, tmp_path)
    assert len(list(tmp_path.glob("ons_output_areas_2021_*.gpkg"))) == 1
