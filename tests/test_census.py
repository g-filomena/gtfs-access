import io
import json
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

import gtfs_access as ga

# the census readers live next to the notebooks that use them
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "notebooks"))
import census  # noqa: E402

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
    out = census.istat_sections(area, "Lombardia", folder=tmp_path)
    assert out["SEZ21_ID"].tolist() == [1, 2]
    assert out["population"].tolist() == [10, 20]
    assert "ISTAT" in out.attrs["attribution"]


def test_ons_output_areas_join_the_census_counts(tmp_path, monkeypatch):
    boundaries = gpd.GeoDataFrame(
        {"OA21CD": ["E1", "E2"], "LSOA21CD": "L", "LSOA21NM": "Liverpool 001A"},
        geometry=[box(-3.0, 53.40, -2.99, 53.41), box(-2.99, 53.40, -2.98, 53.41)],
        crs=4326,
    )
    monkeypatch.setattr(census, "_output_area_boundaries", lambda area, folder: boundaries)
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
    out = census.ons_output_areas(box(-3.0, 53.40, -2.98, 53.41), crs=27700, folder=tmp_path)
    assert out["population"].tolist() == [250, 300]
    assert out.crs.to_epsg() == 27700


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
    out = census.istat_workplaces(area, "Lombardia", folder=tmp_path)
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
    monkeypatch.setattr(census, "_output_area_boundaries", lambda area, folder: boundaries)
    with zipfile.ZipFile(tmp_path / "census2021-wp001.zip", "w") as archive:
        archive.writestr("WP001_oa.csv", "Output Areas Code,Count\nE1,5134\n")
    out = census.ons_workplace_population(box(-3.0, 53.40, -2.98, 53.41), folder=tmp_path)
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

    monkeypatch.setattr(census.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(census.time, "sleep", lambda seconds: None)
    area = gpd.GeoSeries([box(-2.99, 53.39, -2.96, 53.41)], crs=4326)
    found = census._output_area_boundaries(area, tmp_path)
    assert found["OA21CD"].tolist() == ["E1", "E2"] and len(calls) == 3
    assert len(list(tmp_path.glob("ons_output_areas_2021_*.gpkg"))) == 1
    # an answer that stops short is an error, and nothing is kept
    other = gpd.GeoSeries([box(-1.99, 53.39, -1.96, 53.41)], crs=4326)
    pages[:] = [{"features": [], "exceededTransferLimit": True}]
    with pytest.raises(RuntimeError, match="gave none"):
        census._output_area_boundaries(other, tmp_path)
    assert len(list(tmp_path.glob("ons_output_areas_2021_*.gpkg"))) == 1


def test_insee_grid_reads_the_cells_of_the_area(tmp_path):
    # two cells by Grenoble (ETRS89-LAEA), one far away; their lower-left corners in the id
    rows = pd.DataFrame(
        {
            "idcar_200m": [
                "CRS3035RES200mN2470000E3990000",
                "CRS3035RES200mN2470000E3990200",
                "CRS3035RES200mN2029400E4259000",
            ],
            "i_est_200": [0, 1, 0],
            "ind": [100.0, 0.0, 5.0],
            "men": [40.0, 0.0, 2.0],
            "men_pauv": [10.0, 0.0, 1.0],
            "ind_snv": [2_000_000.0, 0.0, 100_000.0],
        }
    )
    path = tmp_path / census.SOURCES["insee_filosofi_2021"].filename
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("carreaux_200m_met.csv", rows.to_csv(index=False))
    area = gpd.GeoSeries([box(3990050, 2470050, 3990300, 2470150)], crs=3035)
    grid = census.insee_grid(area, folder=tmp_path)
    assert grid["idcar_200m"].tolist() == rows["idcar_200m"].tolist()[:2]
    assert grid["population"].tolist() == [100.0, 0.0]
    assert grid["poor_households"].tolist() == [10.0, 0.0]
    assert grid["living_standard"].iloc[0] == pytest.approx(20_000)
    assert pd.isna(grid["living_standard"].iloc[1])
    assert grid.geometry.iloc[0].bounds == (3990000, 2470000, 3990200, 2470200)
    assert "Filosofi 2021" in grid.attrs["attribution"]


def test_sirene_workplaces_count_the_middle_of_each_band(tmp_path, monkeypatch):
    answer = (
        "﻿trancheeffectifsetablissementtriable;sectionetablissement;geolocetablissement\n"
        "1;Commerce;45.19, 5.72\n"
        "32;Industrie manufacturière;45.20, 5.70\n"
        "11;Enseignement;\n"
        "53;Santé humaine;46.50, 5.70\n"
    ).encode()
    asked = []

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def urlopen(request, timeout):
        asked.append(request.full_url)
        return Response(answer)

    monkeypatch.setattr(census.urllib.request, "urlopen", urlopen)
    area = gpd.GeoSeries([box(5.6, 45.1, 5.8, 45.3)], crs=4326)
    places = census.sirene_workplaces(area, folder=tmp_path)
    assert places["workers"].tolist() == [1.5, 374.5]  # no position, out of the area: left out
    assert places["band"].tolist() == [1, 32]
    assert "in_bbox" in asked[0] and "Actif" in json.dumps(asked[0])
    # cached, with its record
    again = census.sirene_workplaces(area, folder=tmp_path)
    assert len(asked) == 1 and len(again) == 2
    assert list(tmp_path.glob("insee_sirene_*.csv.source.json"))


class _Answer(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_sirene_workplaces_with_no_employer(tmp_path, monkeypatch):
    header = "trancheeffectifsetablissementtriable;sectionetablissement;geolocetablissement\n"
    monkeypatch.setattr(
        census.urllib.request, "urlopen", lambda request, timeout: _Answer(header.encode())
    )
    area = gpd.GeoSeries([box(6.0, 45.0, 6.01, 45.01)], crs=4326)
    places = census.sirene_workplaces(area, folder=tmp_path)
    assert places.empty and {"workers", "band", "section"} <= set(places.columns)
    assert places["workers"].sum() == 0


def test_sirene_refused_query_is_not_retried(tmp_path, monkeypatch):
    import http.client
    import urllib.error

    calls = []

    def refused(request, timeout):
        calls.append(1)
        raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {}, None)

    monkeypatch.setattr(census.urllib.request, "urlopen", refused)
    monkeypatch.setattr(census.time, "sleep", lambda seconds: None)
    area = gpd.GeoSeries([box(6.0, 45.0, 6.01, 45.01)], crs=4326)
    with pytest.raises(RuntimeError, match="could not read Sirene"):
        census.sirene_workplaces(area, folder=tmp_path)
    assert len(calls) == 1

    answer = (
        b"trancheeffectifsetablissementtriable;sectionetablissement;geolocetablissement\n"
        b"1;Commerce;45.005, 6.005\n"
    )
    calls.clear()

    def cut_once(request, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise http.client.IncompleteRead(b"1;Com")
        return _Answer(answer)

    monkeypatch.setattr(census.urllib.request, "urlopen", cut_once)
    places = census.sirene_workplaces(area, folder=tmp_path)
    assert len(calls) == 2 and places["workers"].tolist() == [1.5]


def test_insee_grid_reads_metropolitan_france_only(tmp_path):
    reunion = gpd.GeoSeries([box(55.4, -21.0, 55.5, -20.9)], crs=4326)
    with pytest.raises(ValueError, match="metropolitan France"):
        census.insee_grid(reunion, folder=tmp_path)


def test_networkx_pre_release_versions_import(monkeypatch):
    import importlib

    import networkx as nx

    import gtfs_access.metrics as metrics

    for version, expected in (("3.5rc0", (3, 5)), ("3.6rc0.dev0", (3, 6)), ("3.4.2", (3, 4))):
        monkeypatch.setattr(nx, "__version__", version)
        assert importlib.reload(metrics)._NETWORKX_VERSION == expected
    monkeypatch.undo()
    importlib.reload(metrics)
