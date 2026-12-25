import os
import time

import pandas as pd
import pytest
from shapely.geometry import box

import gtfs_access as ga
import gtfs_access.sources as gs
from gtfs_access.cli import main

CATALOG = pd.DataFrame(
    {
        "mdb_source_id": ["1", "2", "3", "4", "5", "6"],
        "data_type": ["gtfs", "gtfs", "gtfs", "gtfs", "gbfs", "gtfs"],
        "location.country_code": ["FR", "FR", "FR", "FR", "FR", "IT"],
        "location.subdivision_name": ["Auvergne-Rhône-Alpes"] * 5 + ["Lombardia"],
        "location.municipality": ["Grenoble", None, "Grenoble", "Grenoble", "Grenoble", "Milan"],
        "provider": ["Mobilités M", "SNCF", "Old TAG", "Unofficial", "Bikes", "ATM"],
        "is_official": ["True", "True", "True", None, "True", "True"],
        "name": [None, "TER", None, None, None, None],
        "urls.direct_download": ["https://example.org/sem.zip"] * 6,
        "urls.authentication_type": ["0", "0", "0", "2", "0", "0"],
        "urls.latest": [f"https://mirror.example.org/{i}.zip" for i in range(1, 7)],
        "urls.license": ["https://example.org/licence", None, None, None, None, None],
        "location.bounding_box.minimum_latitude": [45.0, 42.0, 45.0, 45.1, 45.1, 45.3],
        "location.bounding_box.maximum_latitude": [45.4, 51.0, 45.4, 45.2, 45.2, 45.6],
        "location.bounding_box.minimum_longitude": [5.5, -4.0, 5.5, 5.6, 5.6, 9.0],
        "location.bounding_box.maximum_longitude": [6.0, 8.0, 6.0, 5.8, 5.8, 9.4],
        "status": [None, "active", "deprecated", None, None, None],
        "redirect.id": [None, None, "1", None, None, None],
    }
)


@pytest.fixture
def catalog(tmp_path):
    CATALOG.to_csv(tmp_path / gs.MOBILITY_DATABASE_CATALOG.filename, index=False)
    return tmp_path


def test_find_feeds_by_point_bbox_and_area(catalog):
    grenoble = (45.19, 5.72)
    found = ga.find_feeds(point=grenoble, folder=catalog)
    # local first, then national; deprecated and GBFS left out
    assert found["feed"].tolist() == ["mdb-4", "mdb-1", "mdb-2"]
    assert found.loc[1, "licence_url"] == "https://example.org/licence"
    assert found.loc[1, "latest"] == "https://mirror.example.org/1.zip"
    assert ga.find_feeds(bbox=(9.1, 45.4, 9.2, 45.5), folder=catalog)["feed"].tolist() == ["mdb-6"]
    area = box(5.7, 45.15, 5.75, 45.25)
    assert ga.find_feeds(area, folder=catalog)["feed"].tolist() == ["mdb-4", "mdb-1", "mdb-2"]
    assert ga.find_feeds(point=grenoble, country="it", folder=catalog).empty
    every = ga.find_feeds(point=grenoble, include_inactive=True, folder=catalog)
    old = every.loc[every["feed"].eq("mdb-3")].iloc[0]
    assert old["status"] == "deprecated" and old["replaced_by"] == "mdb-1"
    with pytest.raises(ValueError, match="one of"):
        ga.find_feeds(area, point=grenoble, folder=catalog)


def test_fetch_a_mobility_database_feed(catalog, monkeypatch):
    asked = []

    def download(url, path, attempts=3):
        asked.append(url)
        path.write_bytes(b"PK")

    monkeypatch.setattr(gs, "_download", download)
    path = ga.fetch("mdb-1", catalog)
    assert path.name == "mdb-1.zip" and asked == ["https://mirror.example.org/1.zip"]
    record = (catalog / "mdb-1.zip.source.json").read_text(encoding="utf-8")
    assert "Mobilités M" in record and "https://example.org/licence" in record
    source = ga.mobility_database_source(2, mirror=False, folder=catalog)
    assert source.download_url() == "https://example.org/sem.zip"
    assert "not in the catalog" in source.licence
    with pytest.raises(ValueError, match="needs a key"):
        ga.mobility_database_source("mdb-4", mirror=False, folder=catalog)
    with pytest.raises(KeyError, match="mdb-99"):
        ga.mobility_database_source("mdb-99", folder=catalog)


def test_replaced_by_is_the_id_of_a_feed(tmp_path):
    # as the catalog writes them: 1, mdb-1, several, and ids of other catalogs
    given = ["1", "mdb-1", "2|1", "4, 1", None, "tld-688"]
    table = CATALOG.assign(data_type="gtfs", **{"redirect.id": given})
    table.to_csv(tmp_path / gs.MOBILITY_DATABASE_CATALOG.filename, index=False)
    found = ga.find_feeds(include_inactive=True, folder=tmp_path).set_index("feed")["replaced_by"]
    ids = [found[f"mdb-{i}"] for i in range(1, 7)]
    assert ids[:4] == ["mdb-1", "mdb-1", "mdb-2", "mdb-4"]
    assert pd.isna(ids[4]) and ids[5] == "tld-688"


def test_a_feed_on_disk_does_not_need_the_catalog(tmp_path, monkeypatch):
    def download(url, path, attempts=3):
        raise OSError("no network")

    monkeypatch.setattr(gs, "_download", download)
    (tmp_path / "mdb-1.zip").write_bytes(b"PK")
    assert ga.fetch("mdb-1", tmp_path) == tmp_path / "mdb-1.zip"
    with pytest.raises(OSError, match="no network"):
        ga.fetch("mdb-1", tmp_path, refresh=True)
    with pytest.raises(OSError, match="no network"):
        ga.fetch("mdb-2", tmp_path)


def test_an_old_catalog_is_used_when_it_cannot_be_updated(catalog, tmp_path, monkeypatch):
    tries = []

    def download(url, path, attempts=3):
        tries.append(attempts)
        raise OSError("no network")

    monkeypatch.setattr(gs, "_download", download)
    old = time.time() - 30 * 86400
    os.utime(catalog / gs.MOBILITY_DATABASE_CATALOG.filename, (old, old))
    with pytest.warns(UserWarning, match="could not be updated.*using the copy of"):
        found = ga.find_feeds(point=(45.19, 5.72), folder=catalog)
    assert found["feed"].tolist() == ["mdb-4", "mdb-1", "mdb-2"]
    with pytest.raises(OSError, match="no network"):
        ga.find_feeds(point=(45.19, 5.72), folder=tmp_path / "empty")
    assert tries == [1, 3]  # no long wait when there is a copy to use


@pytest.mark.parametrize("name", ["mdb-1.zip", "f-u0h0-tag.zip"])
def test_cli_takes_a_file_named_as_a_feed_id(name, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("TRANSITLAND_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / name).write_bytes(b"PK")
    main(["--folder", str(tmp_path / "data"), "fetch", name])
    assert capsys.readouterr().out.strip() == name


def test_transitland_feed_needs_a_key(tmp_path, monkeypatch):
    monkeypatch.delenv("TRANSITLAND_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TRANSITLAND_API_KEY"):
        ga.fetch("f-u0h0-tag", tmp_path)
    with pytest.raises(KeyError, match="mdb-<id>"):
        ga.fetch("nowhere", tmp_path)


def test_cli_feeds(catalog, capsys):
    main(["--folder", str(catalog), "feeds", "--point", "45.19", "5.72"])
    out = capsys.readouterr().out
    assert "mdb-1" in out and "mdb-6" not in out


def test_find_feeds_on_transitland(monkeypatch):
    pages = [
        {
            "feeds": [
                {
                    "onestop_id": "f-u-flixbus",
                    "name": None,
                    "urls": {"static_current": "http://example.org/flix.zip"},
                    "license": {"spdx_identifier": "ODbL-1.0", "url": "https://example.org/l"},
                    "feed_state": {
                        "feed_version": {
                            "fetched_at": "2026-12-07T11:29:52Z",
                            "geometry": {"coordinates": [[[-9, 38], [23, 42], [10, 53], [-9, 38]]]},
                        }
                    },
                },
            ],
            "meta": {"after": 5},
        },
        {
            "feeds": [
                {
                    "onestop_id": "f-u0h0-tag",
                    "name": "TAG",
                    "urls": {"static_current": "https://example.org/sem.zip"},
                    "license": {},
                    "feed_state": {
                        "feed_version": {
                            "fetched_at": "2026-12-08T11:19:04Z",
                            "geometry": {
                                "coordinates": [
                                    [[5.6, 45.1], [5.9, 45.1], [5.9, 45.3], [5.6, 45.1]]
                                ]
                            },
                        }
                    },
                },
                {"onestop_id": "f-empty", "urls": {}, "feed_state": None},
            ],
            "meta": {},
        },
    ]
    asked = []

    def get(path, params):
        asked.append(dict(params))
        return pages[len(asked) - 1]

    monkeypatch.setattr(gs, "_transitland_get", get)
    found = ga.find_feeds(point=(45.19, 5.72), catalog="transitland")
    assert found["feed"].tolist() == ["f-u0h0-tag", "f-u-flixbus"]  # local first; no stops: out
    assert found.loc[0, "fetched"] == "2026-12-08" and found.loc[1, "licence"] == "ODbL-1.0"
    assert found.loc[0, "latest"].endswith("/feeds/f-u0h0-tag/download_latest_feed_version")
    assert asked[0]["bbox"] == "5.72,45.19,5.72,45.19" and asked[1]["after"] == 5
    with pytest.raises(ValueError, match="by area"):
        ga.find_feeds(catalog="transitland")
    with pytest.raises(ValueError, match="country"):
        ga.find_feeds(point=(45.19, 5.72), country="FR", catalog="transitland")


def test_transitland_search_needs_a_key(monkeypatch):
    monkeypatch.delenv("TRANSITLAND_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TRANSITLAND_API_KEY"):
        ga.find_feeds(point=(45.19, 5.72), catalog="transitland")
