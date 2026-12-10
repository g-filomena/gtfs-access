"""The command line, on the street and timetable of ``test_timetable`` (no downloads)."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, box
from test_timetable import CRS, STOPS, X0, Y0, _network, _transfer_feed

import gtfs_access as ga
from gtfs_access.cli import main


def _lat_lon(x: float, y: float) -> list[str]:
    point = gpd.GeoSeries([Point(X0 + x, Y0 + y)], crs=CRS).to_crs(4326).iloc[0]
    return [f"{point.y:.7f}", f"{point.x:.7f}"]


@pytest.fixture
def offline(tmp_path, monkeypatch):
    """The street of ``test_timetable`` in place of OpenStreetMap, and its feed on disk."""
    import gtfs_access.osm as osm

    area = gpd.GeoDataFrame(geometry=[box(X0 - 300, Y0 - 300, X0 + 4300, Y0 + 300)], crs=CRS)
    monkeypatch.setattr(osm, "osm_boundary", lambda *args, **kwargs: area.to_crs(4326))
    monkeypatch.setattr(osm, "walk_network", lambda *args, **kwargs: _network())
    return ga.write_feed(_transfer_feed(), tmp_path / "feed.zip")


TIMES = ["--date", "2026-12-09", "--departure", "08:00:00", "--max-time", "40"]


def test_cli_access_writes_the_cells_with_their_opportunities(offline, tmp_path, capsys):
    jobs = gpd.GeoDataFrame(
        {"jobs": [10, 20, 30]},
        geometry=[Point(X0 + x, Y0) for x in STOPS.values()],
        crs=CRS,
    ).to_crs(4326)
    jobs.to_file(tmp_path / "jobs.geojson")
    out = tmp_path / "access.gpkg"
    main(
        ["access", "--place", "Test", "--feeds", str(offline), "--crs", CRS]
        + ["--destinations", str(tmp_path / "jobs.geojson"), "--opportunities", "jobs"]
        + ["--out", str(out), "--matrix", str(tmp_path / "matrix.csv"), "--cell", "500"]
        + ["--map", str(tmp_path / "access.png")]
        + ["--window", "10", "--step", "5", "--thresholds", "10", "40", *TIMES]
    )
    assert (tmp_path / "access.png").stat().st_size > 1000
    cells = gpd.read_file(out, layer="access")
    assert {"within_10", "within_40", "gravity", "nearest_1"} <= set(cells.columns)
    assert cells["within_40"].max() == 60  # every job, by bus from somewhere
    assert (pd.read_csv(tmp_path / "matrix.csv")["time"] <= 40).all()
    with pytest.raises(SystemExit, match="--destinations or --osm"):
        main(["access", "--place", "Test", "--feeds", str(offline), "--out", str(out)])
    with pytest.raises(SystemExit, match="past --max-time"):
        main(
            ["access", "--place", "Test", "--feeds", str(offline), "--out", str(out)]
            + ["--osm", "amenity=school", "--thresholds", "60", *TIMES]
        )


def test_cli_isochrone_and_itinerary(offline, tmp_path, capsys):
    out = tmp_path / "isochrone.gpkg"
    main(
        ["isochrone", "--from", *_lat_lon(0, 0), "--feeds", str(offline), "--crs", CRS]
        + ["--out", str(out), "--cell", "500", "--window", "5", *TIMES]
        + ["--map", str(tmp_path / "isochrone.png")]
    )
    assert (tmp_path / "isochrone.png").stat().st_size > 1000
    grid = gpd.read_file(out, layer="isochrone")
    assert grid["time"].min() < 10 and grid["time"].max() <= 40
    capsys.readouterr()
    main(
        ["itinerary", "--from", *_lat_lon(0, 0), "--to", *_lat_lon(4000, 0)]
        + ["--feeds", str(offline), "--crs", CRS, *TIMES]
    )
    printed = capsys.readouterr().out
    assert "R1" in printed and "R2" in printed
    with pytest.raises(SystemExit, match="latitude then longitude"):
        main(["itinerary", "--from", "500", "9", "--to", "45", "9", "--feeds", str(offline)])
