"""Where people live: population by census area or on a grid, from open data.

- :func:`istat_sections`: the census sections of Italy (ISTAT, 2021), a few hundred people
  each in a city;
- :func:`ons_output_areas`: the Output Areas of England and Wales (ONS, Census 2021),
  100 to 625 people each;
- :func:`eurostat_population`: the 1 km census grid of the European Union and EFTA
  (Eurostat, 2021);
- :func:`ghsl_population`: the 100 m grid of the Global Human Settlement Layer (JRC),
  worldwide, modelled from census data and built-up areas.

:func:`areal_interpolation` moves counts from these areas to the cells of an analysis
grid, so that PTAL or accessibility can be weighted by the people who live in each cell
(see :mod:`gtfs_access.equity`). The grids need ``rasterio`` (``pip install
gtfs-access[raster]``).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry.base import BaseGeometry

from .sources import (
    ONS_OUTPUT_AREAS_SOURCE,
    SOURCES,
    USER_AGENT,
    data_dir,
    fetch,
    ghsl_source,
    write_record,
)

ISTAT_REGIONS: dict[str, int] = {
    "Piemonte": 1,
    "Valle d'Aosta": 2,
    "Lombardia": 3,
    "Trentino-Alto Adige": 4,
    "Veneto": 5,
    "Friuli-Venezia Giulia": 6,
    "Liguria": 7,
    "Emilia-Romagna": 8,
    "Toscana": 9,
    "Umbria": 10,
    "Marche": 11,
    "Lazio": 12,
    "Abruzzo": 13,
    "Molise": 14,
    "Campania": 15,
    "Puglia": 16,
    "Basilicata": 17,
    "Calabria": 18,
    "Sicilia": 19,
    "Sardegna": 20,
}
"""ISTAT codes of the Italian regions."""

GHSL_EPOCHS = tuple(range(1975, 2035, 5))
MOLLWEIDE = "ESRI:54009"


def _area(area) -> gpd.GeoSeries:
    """``area`` as a GeoSeries: a GeoDataFrame or GeoSeries, or a geometry in EPSG:4326."""
    if isinstance(area, BaseGeometry):
        return gpd.GeoSeries([area], crs=4326)
    if isinstance(area, gpd.GeoDataFrame):
        return area.geometry
    if isinstance(area, gpd.GeoSeries):
        return area
    raise TypeError("area must be a GeoDataFrame, a GeoSeries or a Shapely geometry")


def _finish(frame: gpd.GeoDataFrame, area: gpd.GeoSeries, crs, attribution: str):
    shape = area.to_crs(frame.crs).union_all()
    frame = frame.loc[frame.intersects(shape)].reset_index(drop=True)
    if crs is not None:
        frame = frame.to_crs(crs)
    frame.attrs["attribution"] = attribution
    return frame


def _rasterio():
    try:
        import rasterio
    except ImportError as error:
        raise ImportError(
            "population grids need rasterio: pip install gtfs-access[raster]"
        ) from error
    return rasterio


def _cells(raster_path: str, bounds, *, column: str = "population") -> gpd.GeoDataFrame:
    """The cells of a raster within ``bounds`` (in its CRS) with a value above 0, as squares."""
    rasterio = _rasterio()
    from rasterio.windows import Window, from_bounds

    with rasterio.open(raster_path) as raster:
        exact = from_bounds(*bounds, transform=raster.transform)
        # every pixel the bounds touch, even in part: floor the start, ceil the end
        col, row = math.floor(exact.col_off), math.floor(exact.row_off)
        window = Window(
            col,
            row,
            max(1, math.ceil(exact.col_off + exact.width) - col),
            max(1, math.ceil(exact.row_off + exact.height) - row),
        )
        values = raster.read(1, window=window, boundless=True, fill_value=0).astype(float)
        if raster.nodata is not None:
            values[values == raster.nodata] = 0.0
        transform = raster.window_transform(window)
        crs = raster.crs
    rows, cols = np.nonzero(values > 0)
    width, height = transform.a, -transform.e
    left = transform.c + cols * width
    top = transform.f - rows * height
    boxes = shapely.box(left, top - height, left + width, top)
    return gpd.GeoDataFrame({column: values[rows, cols]}, geometry=boxes, crs=crs)


def eurostat_population(area, crs=None, *, folder=None) -> gpd.GeoDataFrame:
    """Residents on the 1 km grid of the 2021 census, in the European Union and EFTA.

    Returns the cells that intersect ``area``, with ``population``, in ``crs`` (ETRS89-LAEA,
    EPSG:3035, by default). The United Kingdom is not covered: use :func:`ons_output_areas`.
    """
    area = _area(area)
    path = fetch("eurostat_population_2021", folder)
    bounds = area.to_crs(3035).total_bounds
    cells = _cells(str(path), bounds)
    return _finish(cells, area, crs, SOURCES["eurostat_population_2021"].attribution)


def ghsl_tiles(area) -> list[tuple[int, int]]:
    """The (row, column) of the GHSL 100 m tiles that cover ``area``.

    The tiles are 1,000 km squares of the World Mollweide projection, numbered from 1 at
    the top left corner (-18,041,000, 9,000,000).
    """
    left, bottom, right, top = _area(area).to_crs(MOLLWEIDE).total_bounds
    columns = range(
        int((left + 18_041_000) // 1_000_000) + 1, int((right + 18_041_000) // 1_000_000) + 2
    )
    rows = range(
        int((9_000_000 - top) // 1_000_000) + 1, int((9_000_000 - bottom) // 1_000_000) + 2
    )
    return [(row, column) for row in rows for column in columns]


def ghsl_population(area, crs=None, *, epoch: int = 2025, folder=None) -> gpd.GeoDataFrame:
    """Residents on the 100 m grid of the Global Human Settlement Layer (GHS-POP R2023A).

    The grid is modelled: census counts spread over the built-up areas seen from
    satellites, for ``epoch`` (1975 to 2030, every 5 years; 2025 and 2030 are
    projections). It covers the world, with a tile of about 100 MB downloaded for each
    1,000 km square. Returns the cells with people that intersect ``area``, with
    ``population``, in ``crs`` (World Mollweide by default).
    """
    if epoch not in GHSL_EPOCHS:
        raise ValueError(f"epoch must be one of {GHSL_EPOCHS}")
    area = _area(area)
    bounds = area.to_crs(MOLLWEIDE).total_bounds
    frames = []
    for row, column in ghsl_tiles(area):
        source = ghsl_source(row, column, epoch)
        path = fetch(source, folder)
        name = source.filename.replace(".zip", ".tif")
        frames.append(_cells(f"zip://{path.as_posix()}!/{name}", bounds))
    # each tile gives its own cells: beyond its edges, the read is filled with 0 and dropped
    cells = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
    return _finish(cells, area, crs, source.attribution)


def istat_sections(area, region: int | str, crs=None, *, folder=None) -> gpd.GeoDataFrame:
    """The census sections of an Italian region (ISTAT, 2021) that intersect ``area``.

    ``region`` is a name of ``ISTAT_REGIONS`` or its code (Lombardia: 3). Returns
    ``SEZ21_ID`` (the section), ``PRO_COM`` (the municipality), ``population`` and
    ``households`` on 31 December 2021, in ``crs`` (WGS 84 / UTM 32N, EPSG:32632, by
    default). The region's file is about 60 MB.

    The fictitious sections ``888888x``, which hold the residents of no fixed abode at a
    conventional address (8,545 people in Milan, on a polygon of 100 m² at the town hall),
    are left out: they do not live where the polygon lies.
    """
    code = ISTAT_REGIONS[region] if isinstance(region, str) else int(region)
    key = f"istat_sections_2021_r{code:02d}"
    path = fetch(key, folder)
    area = _area(area)
    bounds = tuple(area.to_crs(32632).total_bounds)
    sections = gpd.read_file(
        f"/vsizip/{path.as_posix()}/SHP/R{code:02d}_21_WGS84.shp",
        bbox=bounds,
        columns=["SEZ21", "SEZ21_ID", "PRO_COM", "POP21", "FAM21"],
    ).rename(columns={"POP21": "population", "FAM21": "households"})
    fictitious = pd.to_numeric(sections["SEZ21"], errors="coerce") // 10 == 888888
    sections = sections.loc[~fictitious].drop(columns="SEZ21")
    return _finish(sections, area, crs, SOURCES[key].attribution)


def istat_workplaces(area, region: int | str, crs=None, *, folder=None) -> gpd.GeoDataFrame:
    """Where people work in an Italian region: workers by census section (ISTAT, 2011).

    The 2011 census of industry and services counted the workers (addetti) of every local
    unit of firms, public institutions and non-profits by census section; the later
    censuses give them by municipality only. Returns the 2011 sections that intersect
    ``area`` with ``SEZ2011``, ``PRO_COM``, ``workers`` (all), ``firm_workers``,
    ``public_workers`` and ``nonprofit_workers`` and ``units`` (local units), in ``crs``
    (WGS 84 / UTM 32N by default). The files are about 25 MB for all of Italy, and 45 MB
    for the boundaries of a region such as Lombardy. Milan had 882,774 workers.
    """
    code = ISTAT_REGIONS[region] if isinstance(region, str) else int(region)
    key = f"istat_sections_2011_r{code:02d}"
    path = fetch(key, folder)
    area = _area(area)
    bounds = tuple(area.to_crs(32632).total_bounds)
    sections = gpd.read_file(
        f"/vsizip/{path.as_posix()}/R{code:02d}_11_WGS84/R{code:02d}_11_WGS84.shp",
        bbox=bounds,
        columns=["SEZ2011", "PRO_COM"],
    )
    sections["SEZ2011"] = pd.to_numeric(sections["SEZ2011"], errors="coerce").astype("Int64")
    sections["PRO_COM"] = pd.to_numeric(sections["PRO_COM"], errors="coerce").astype("Int64")
    table = fetch("istat_workplaces_2011", folder)
    with zipfile.ZipFile(table) as archive:
        names = [
            name
            for name in archive.namelist()
            if name.replace("\\", "/").endswith(f"/{code:02d}_AttEcon_SCE_2011.txt")
        ]
        if not names:
            raise ValueError(f"no 2011 workers by census section for region {code:02d}")
        with archive.open(names[0]) as fh:
            units = pd.read_csv(fh, sep=";", encoding="latin-1")
    units["SEZ2011"] = units["PRO_COM" if "PRO_COM" in units else "PROCOM"].astype("int64") * (
        10**7
    ) + units["NSEZ"].astype("int64")
    counts = units.pivot_table(
        index="SEZ2011", columns="TIPO_SOGGETTO", values="ADDETTI", aggfunc="sum", fill_value=0
    ).rename(columns={"IM": "firm_workers", "IP": "public_workers", "NP": "nonprofit_workers"})
    for column in ("firm_workers", "public_workers", "nonprofit_workers"):
        if column not in counts:
            counts[column] = 0
    counts = counts[["firm_workers", "public_workers", "nonprofit_workers"]]
    counts.insert(0, "workers", counts.sum(axis=1))
    counts["units"] = units.groupby("SEZ2011")["NUM_UNITA"].sum()
    sections = sections.merge(counts, left_on="SEZ2011", right_index=True, how="left")
    columns = ["workers", "firm_workers", "public_workers", "nonprofit_workers", "units"]
    sections[columns] = sections[columns].fillna(0).astype(int)
    attribution = f"{SOURCES[key].attribution} {SOURCES['istat_workplaces_2011'].attribution}"
    return _finish(sections, area, crs, attribution)


def _output_area_boundaries(area: gpd.GeoSeries, folder) -> gpd.GeoDataFrame:
    """Output Area boundaries over the bounding box of ``area``, from the ONS's service."""
    left, bottom, right, top = area.to_crs(4326).total_bounds
    # rounded outwards, to about 10 m, so that the cached file serves the same area again
    west, south = np.floor(left * 1e4) / 1e4, np.floor(bottom * 1e4) / 1e4
    east, north = np.ceil(right * 1e4) / 1e4, np.ceil(top * 1e4) / 1e4
    tag = hashlib.sha1(f"{west},{south},{east},{north}".encode()).hexdigest()[:10]
    path = data_dir(folder) / f"ons_output_areas_2021_{tag}.gpkg"
    if path.exists():
        return gpd.read_file(path)
    frames, offset = [], 0
    while True:
        query = urllib.parse.urlencode(
            {
                "where": "1=1",
                "geometry": f"{west},{south},{east},{north}",
                "geometryType": "esriGeometryEnvelope",
                "inSR": 4326,
                "spatialRel": "esriSpatialRelIntersects",
                "outFields": "OA21CD,LSOA21CD,LSOA21NM",
                "outSR": 4326,
                "resultOffset": offset,
                "resultRecordCount": 2000,
                "f": "geojson",
            }
        )
        page = _arcgis_page(f"{ONS_OUTPUT_AREAS_SOURCE.url}?{query}")
        features = page["features"]
        if features:
            frames.append(gpd.GeoDataFrame.from_features(features, crs=4326))
        if not page.get("properties", {}).get("exceededTransferLimit") and not page.get(
            "exceededTransferLimit"
        ):
            break
        if not features:
            raise RuntimeError("the ONS service said there were more Output Areas, and gave none")
        offset += len(features)
    columns = ["OA21CD", "LSOA21CD", "LSOA21NM", "geometry"]
    boundaries = (
        gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=4326)[columns]
        if frames
        else gpd.GeoDataFrame(columns=columns, geometry="geometry", crs=4326)
    )
    boundaries = boundaries.drop_duplicates("OA21CD")
    if len(boundaries):  # all pages read: kept, through a temporary file
        partial = path.with_suffix(".part.gpkg")
        boundaries.to_file(partial, driver="GPKG")
        partial.replace(path)
        write_record(ONS_OUTPUT_AREAS_SOURCE, path, ONS_OUTPUT_AREAS_SOURCE.url)
    return boundaries


def _arcgis_page(url: str, *, attempts: int = 3, wait: float = 10.0) -> dict:
    """A page of an ArcGIS query, retried when the network or the service fails.

    ArcGIS reports its errors in the body of an answer, with HTTP 200: ``{"error": ...}``.
    """
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=300) as response:
                page = json.load(response)
            if "error" in page or "features" not in page:
                raise RuntimeError(f"the ONS service answered: {page.get('error', page)}")
            return page
        except (RuntimeError, ValueError, OSError) as error:
            if attempt == attempts - 1:
                raise RuntimeError(f"could not read the Output Areas: {error}") from error
            time.sleep(wait * 2**attempt)
    raise AssertionError("unreachable")


def ons_output_areas(area, crs=None, *, folder=None) -> gpd.GeoDataFrame:
    """The Output Areas of England and Wales that intersect ``area``, with their residents.

    Boundaries from the ONS Open Geography Portal (December 2021, generalised to 20 m),
    residents from the 2021 Census (table TS001, through Nomis). Returns ``OA21CD``,
    ``LSOA21CD``, ``LSOA21NM`` and ``population``, in ``crs`` (WGS 84 by default).
    """
    area = _area(area)
    boundaries = _output_area_boundaries(area, folder)
    table = fetch("ons_census_2021_ts001", folder)
    with zipfile.ZipFile(table) as archive, archive.open("census2021-ts001-oa.csv") as fh:
        counts = pd.read_csv(fh)
    counts = counts.rename(
        columns={
            "geography code": "OA21CD",
            "Residence type: Total; measures: Value": "population",
        }
    )[["OA21CD", "population"]]
    areas = boundaries.merge(counts, on="OA21CD", how="left")
    attribution = (
        f"{ONS_OUTPUT_AREAS_SOURCE.attribution} {SOURCES['ons_census_2021_ts001'].attribution}"
    )
    return _finish(areas, area, crs, attribution)


def ons_workplace_population(area, crs=None, *, folder=None) -> gpd.GeoDataFrame:
    """Where people work in England and Wales: the workers of each Output Area (Census 2021).

    The usual residents aged 16 and over whose workplace lies in each Output Area (table
    WP001, through Nomis), on the boundaries of :func:`ons_output_areas`. Returns
    ``OA21CD``, ``LSOA21CD``, ``LSOA21NM`` and ``workers``, in ``crs`` (WGS 84 by default).
    The census was taken in March 2021, when many worked from home: they count where they
    live.
    """
    area = _area(area)
    boundaries = _output_area_boundaries(area, folder)
    table = fetch("ons_census_2021_wp001", folder)
    with zipfile.ZipFile(table) as archive, archive.open("WP001_oa.csv") as fh:
        counts = pd.read_csv(fh)
    counts = counts.rename(columns={"Output Areas Code": "OA21CD", "Count": "workers"})
    areas = boundaries.merge(counts[["OA21CD", "workers"]], on="OA21CD", how="left")
    areas["workers"] = areas["workers"].fillna(0).astype(int)
    attribution = (
        f"{ONS_OUTPUT_AREAS_SOURCE.attribution} {SOURCES['ons_census_2021_wp001'].attribution}"
    )
    return _finish(areas, area, crs, attribution)


def areal_interpolation(
    source: gpd.GeoDataFrame,
    target: gpd.GeoDataFrame,
    columns: str | Sequence[str] = "population",
) -> pd.DataFrame:
    """Counts of ``source`` areas moved to ``target`` cells, in proportion to their overlap.

    Each source area gives a cell the share of its count that the cell covers of its area:
    people are taken as spread evenly within each area. That is closest to the truth when
    the areas are small (census sections, Output Areas, 100 m cells). Returns the
    ``columns`` for each row of ``target`` (0 where no area overlaps it).
    """
    columns = [columns] if isinstance(columns, str) else list(columns)
    source = source.to_crs(target.crs)
    if not source.crs or not source.crs.is_projected:
        raise ValueError("use a projected CRS, in metres, for the areas to be right")
    pieces = gpd.overlay(
        source[[*columns, "geometry"]].assign(_source_area=source.geometry.area),
        gpd.GeoDataFrame(
            {"_target": np.arange(len(target))}, geometry=target.geometry.values, crs=target.crs
        ),
        how="intersection",
        keep_geom_type=True,
    )
    share = pieces.geometry.area / pieces["_source_area"]
    moved = pd.DataFrame(
        {
            column: pd.to_numeric(pieces[column], errors="coerce").fillna(0) * share
            for column in columns
        }
    )
    totals = moved.groupby(pieces["_target"].to_numpy()).sum()
    out = totals.reindex(np.arange(len(target)), fill_value=0.0)
    out.index = target.index
    return out


__all__ = [
    "ISTAT_REGIONS",
    "areal_interpolation",
    "eurostat_population",
    "ghsl_population",
    "ghsl_tiles",
    "istat_sections",
    "istat_workplaces",
    "ons_output_areas",
    "ons_workplace_population",
]
