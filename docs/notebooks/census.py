"""Functions for obtaining residents and workplaces from the census, used in the example notebooks.

They are not part of gtfs-access. In fact, each country publishes its census in a different way,
and the services change over time. For this reason, these functions are kept next to the
notebooks that use them. To use them in another notebook, copy this file next to it.

- :func:`istat_sections` and :func:`istat_workplaces` return the census sections of Italy, with
  their residents (2021) and workers (2011). They are used in the Milan notebook.
- :func:`ons_output_areas` and :func:`ons_workplace_population` return the Output Areas of
  England and Wales, with their residents and workers (Census 2021). They are used in the
  Liverpool City Region notebook.
- :func:`insee_grid`, :func:`sirene_workplaces` and :func:`epci_boundary` return the 200 m grid
  of France with residents and incomes (INSEE, Filosofi 2021), the establishments with their
  employees (INSEE, Sirene) and the boundaries of the groupings of municipalities. They are used
  in the Grenoble notebook.

Use :func:`gtfs_access.areal_interpolation` to transfer the counts to the cells of a grid.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from gtfs_access.sources import (
    CC_BY_4,
    OGL_V3,
    USER_AGENT,
    DataSource,
    data_dir,
    fetch,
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

LICENCE_OUVERTE = (
    "Licence Ouverte / Open Licence 2.0 (Etalab)",
    "https://www.etalab.gouv.fr/licence-ouverte-open-licence/",
)

SIRENE_SOURCE = DataSource(
    key="insee_sirene",
    title="Base Sirene des entreprises et de leurs établissements (SIRENE V3 consolidée)",
    publisher="INSEE, geocoded and served by Opendatasoft",
    page="https://public.opendatasoft.com/explore/dataset/economicref-france-sirene-v3/",
    licence=LICENCE_OUVERTE[0],
    licence_url=LICENCE_OUVERTE[1],
    attribution="Source : Insee, base Sirene des entreprises et de leurs établissements "
    "(Licence Ouverte 2.0), géolocalisée par Opendatasoft.",
    filename="insee_sirene.csv",
    url="https://public.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
    "economicref-france-sirene-v3/exports/csv",
    coverage="The active establishments of France with employees, their headcount band "
    "and their position; downloaded for a study area by sirene_workplaces",
)
"""The establishments of Sirene, which ``sirene_workplaces`` downloads for a study area
from Opendatasoft's service: not a single file to ``fetch``."""

SIRENE_EMPLOYEES: dict[int, float] = {
    0: 0.0,
    1: 1.5,
    2: 4.0,
    3: 7.5,
    11: 14.5,
    12: 34.5,
    21: 74.5,
    22: 149.5,
    31: 224.5,
    32: 374.5,
    41: 749.5,
    42: 1499.5,
    51: 3499.5,
    52: 7499.5,
    53: 10000.0,
}
"""Employees of an establishment by Sirene's headcount band (``tranche d'effectifs``): the
middle of the band (00: none; 01: 1 or 2; 02: 3 to 5; ...; 53: 10,000 or more)."""


def epci_source(code: str) -> DataSource:
    """Return the source of the boundary of a French EPCI, from its SIREN code."""
    return DataSource(
        key=f"france_epci_{code}",
        title=f"Contour de l'EPCI {code} (API Découpage administratif)",
        publisher="IGN Admin Express, through geo.api.gouv.fr (DINUM, Etalab)",
        page="https://geo.api.gouv.fr/decoupage-administratif",
        licence=LICENCE_OUVERTE[0],
        licence_url=LICENCE_OUVERTE[1],
        attribution="Source : IGN, Admin Express, via geo.api.gouv.fr (Licence Ouverte 2.0).",
        filename=f"france_epci_{code}.geojson",
        url=f"https://geo.api.gouv.fr/epcis/{code}?fields=nom,code,population"
        "&format=geojson&geometry=contour",
        coverage="The boundary, name and population of the EPCI",
    )


def istat_source(region: int, year: int = 2021) -> DataSource:
    """Return the source of the census sections of an Italian region (ISTAT, 2021 or 2011)."""
    if year == 2021:
        return DataSource(
            key=f"istat_sections_2021_r{region:02d}",
            title=f"Basi territoriali 2021, sezioni di censimento (regione {region:02d})",
            publisher="Istituto Nazionale di Statistica (ISTAT)",
            page="https://www.istat.it/notizia/basi-territoriali-e-variabili-censuarie/",
            licence=CC_BY_4[0],
            licence_url=CC_BY_4[1],
            attribution="Fonte: ISTAT, Basi territoriali e variabili censuarie 2021 (CC BY 4.0).",
            filename=f"istat_R{region:02d}_21.zip",
            url=f"https://www.istat.it/storage/cartografia/basi_territoriali/2021/R{region:02d}_21.zip",
            coverage="The census sections of the region in WGS 84 / UTM 32N, with residents "
            "(POP21) and households (FAM21) on 31 December 2021",
        )
    if year == 2011:
        return DataSource(
            key=f"istat_sections_2011_r{region:02d}",
            title=f"Basi territoriali 2011, sezioni di censimento (regione {region:02d})",
            publisher="Istituto Nazionale di Statistica (ISTAT)",
            page="https://www.istat.it/notizia/basi-territoriali-e-variabili-censuarie/",
            licence=CC_BY_4[0],
            licence_url=CC_BY_4[1],
            attribution="Fonte: ISTAT, Basi territoriali e variabili censuarie 2011 (CC BY 4.0).",
            filename=f"istat_R{region:02d}_11_WGS84.zip",
            url="https://www.istat.it/storage/cartografia/basi_territoriali/WGS_84_UTM/2011/"
            f"R{region:02d}_11_WGS84.zip",
            coverage="The census sections of the region in 2011, in WGS 84 / UTM 32N",
        )
    raise ValueError("year must be 2021 or 2011")


ONS_OUTPUT_AREAS_SOURCE = DataSource(
    key="ons_output_areas_2021",
    title="Output Areas (December 2021) Boundaries EW BGC (V2)",
    publisher="Office for National Statistics, Open Geography Portal",
    page="https://geoportal.statistics.gov.uk/",
    licence=OGL_V3[0],
    licence_url=OGL_V3[1],
    attribution="Source: Office for National Statistics licensed under the Open "
    "Government Licence v3.0. Contains OS data © Crown copyright and database right "
    "2021.",
    filename="ons_output_areas_2021.gpkg",
    url="https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/"
    "OA_2021_EW_BGC_V2_RUC/FeatureServer/0/query",
    coverage="Output Areas of England and Wales, generalised to 20 m; downloaded for "
    "a study area by ons_output_areas",
)
"""The boundaries of the Output Areas, which ``ons_output_areas`` downloads for a study
area from the ONS's feature service, a page at a time: not a single file to ``fetch``."""


SOURCES: dict[str, DataSource] = {
    source.key: source
    for source in [
        *(istat_source(region) for region in range(1, 21)),
        *(istat_source(region, 2011) for region in range(1, 21)),
        DataSource(
            key="istat_workplaces_2011",
            title="9° Censimento dell'industria e dei servizi 2011: dati per sezione di censimento",
            publisher="Istituto Nazionale di Statistica (ISTAT)",
            page="https://www.istat.it/notizia/basi-territoriali-e-variabili-censuarie/",
            licence=CC_BY_4[0],
            licence_url=CC_BY_4[1],
            attribution="Fonte: ISTAT, 9° Censimento dell'industria e dei servizi e "
            "Censimento delle istituzioni non profit, 2011 (CC BY 4.0).",
            filename="istat_dati-sce_2011.zip",
            url="https://www.istat.it/storage/cartografia/variabili-censuarie/dati-sce_2011.zip",
            coverage="Local units and workers (addetti) of firms, public institutions and "
            "non-profits by 2011 census section and ATECO group, by region",
        ),
        DataSource(
            key="ons_census_2021_ts001",
            title="Census 2021, TS001: number of usual residents",
            publisher="Office for National Statistics, through Nomis",
            page="https://www.nomisweb.co.uk/sources/census_2021_bulk",
            licence=OGL_V3[0],
            licence_url=OGL_V3[1],
            attribution="Source: Office for National Statistics licensed under the Open "
            "Government Licence v3.0 (Census 2021).",
            filename="census2021-ts001.zip",
            url="https://www.nomisweb.co.uk/output/census/2021/census2021-ts001.zip",
            coverage="Usual residents of England and Wales by Output Area, LSOA, MSOA and "
            "local authority, 21 March 2021",
        ),
        DataSource(
            key="ons_census_2021_wp001",
            title="Census 2021, WP001: workplace population",
            publisher="Office for National Statistics, through Nomis",
            page="https://www.nomisweb.co.uk/sources/census_2021_wp",
            licence=OGL_V3[0],
            licence_url=OGL_V3[1],
            attribution="Source: Office for National Statistics licensed under the Open "
            "Government Licence v3.0 (Census 2021).",
            filename="census2021-wp001.zip",
            url="https://www.nomisweb.co.uk/output/census/2021/wp001.zip",
            coverage="Usual residents aged 16 and over working in each Output Area, LSOA, "
            "MSOA and local authority of England and Wales, 21 March 2021",
        ),
        ONS_OUTPUT_AREAS_SOURCE,
        DataSource(
            key="insee_filosofi_2021",
            title="Revenus, pauvreté et niveau de vie en 2021, données au carreau de 200 m "
            "(Filosofi)",
            publisher="Institut national de la statistique et des études économiques (INSEE)",
            page="https://www.insee.fr/fr/statistiques/8735162",
            licence=LICENCE_OUVERTE[0],
            licence_url=LICENCE_OUVERTE[1],
            attribution="Source : Insee, Filosofi 2021, données carroyées à 200 m "
            "(Licence Ouverte 2.0).",
            filename="Filosofi2021_carreaux_200m_csv.zip",
            url="https://www.insee.fr/fr/statistiques/fichier/8735162/"
            "Filosofi2021_carreaux_200m_csv.zip",
            coverage="Residents, households, households in poverty and incomes on the 200 m "
            "grid of France, metropolitan France (EPSG:3035), Martinique and La Réunion; "
            "insee_grid reads metropolitan France",
        ),
        SIRENE_SOURCE,
    ]
}
"""The census files these helpers read, by key. Pass the sources themselves to
``gtfs_access.fetch`` and ``gtfs_access.sources_table`` (``fetch(SOURCES[key])``): their keys
are not in the package's own ``SOURCES``."""


def _area(area) -> gpd.GeoSeries:
    """Return ``area`` as a GeoSeries, from a GeoDataFrame, a GeoSeries or a geometry in EPSG:4326."""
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


def istat_sections(area, region: int | str, crs=None, *, folder=None) -> gpd.GeoDataFrame:
    """Download the census sections of an Italian region (ISTAT, 2021) that intersect ``area``.

    ``region`` is a name in ``ISTAT_REGIONS`` or its code (Lombardia: 3). The function returns
    ``SEZ21_ID`` (the section), ``PRO_COM`` (the municipality), ``population`` and ``households``
    on 31 December 2021, in ``crs`` (WGS 84 / UTM 32N, EPSG:32632, by default). The file of a
    region is about 60 MB.

    The fictitious sections ``888888x`` are left out. They contain the residents of no fixed
    abode, registered at a conventional address (in Milan, 8,545 people on a polygon of 100 m² at
    the town hall), who do not live at that location.
    """
    code = ISTAT_REGIONS[region] if isinstance(region, str) else int(region)
    key = f"istat_sections_2021_r{code:02d}"
    path = fetch(SOURCES[key], folder)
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
    """Download the number of workers by census section in an Italian region (ISTAT, 2011).

    The 2011 census of industry and services counted the workers (addetti) of each local unit of
    firms, public institutions and non-profits by census section. The following censuses only
    provide them by municipality.

    The function returns the 2011 sections that intersect ``area``, with ``SEZ2011``,
    ``PRO_COM``, ``workers`` (all), ``firm_workers``, ``public_workers``, ``nonprofit_workers``
    and ``units`` (local units), in ``crs`` (WGS 84 / UTM 32N by default). The files are about 25
    MB for all of Italy, and 45 MB for the boundaries of a region such as Lombardy. As a
    reference, Milan had 882,774 workers.
    """
    code = ISTAT_REGIONS[region] if isinstance(region, str) else int(region)
    key = f"istat_sections_2011_r{code:02d}"
    path = fetch(SOURCES[key], folder)
    area = _area(area)
    bounds = tuple(area.to_crs(32632).total_bounds)
    sections = gpd.read_file(
        f"/vsizip/{path.as_posix()}/R{code:02d}_11_WGS84/R{code:02d}_11_WGS84.shp",
        bbox=bounds,
        columns=["SEZ2011", "PRO_COM"],
    )
    sections["SEZ2011"] = pd.to_numeric(sections["SEZ2011"], errors="coerce").astype("Int64")
    sections["PRO_COM"] = pd.to_numeric(sections["PRO_COM"], errors="coerce").astype("Int64")
    table = fetch(SOURCES["istat_workplaces_2011"], folder)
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
    """Download the Output Area boundaries in the bounding box of ``area``, from the ONS."""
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
    """Request a page of an ArcGIS query, and try again when the network or the service fails.

    ArcGIS returns its errors in the body of the answer, with HTTP 200: ``{"error": ...}``.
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
    """Download the Output Areas of England and Wales that intersect ``area``, with their residents.

    The boundaries are obtained from the ONS Open Geography Portal (December 2021, generalised to
    20 m), and the residents from the 2021 Census (table TS001, through Nomis). The function
    returns ``OA21CD``, ``LSOA21CD``, ``LSOA21NM`` and ``population``, in ``crs`` (WGS 84 by
    default).
    """
    area = _area(area)
    boundaries = _output_area_boundaries(area, folder)
    table = fetch(SOURCES["ons_census_2021_ts001"], folder)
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
    """Download the number of workers in each Output Area of England and Wales (Census 2021).

    These are the usual residents aged 16 and over whose workplace is in the Output Area (table
    WP001, through Nomis). The boundaries are the ones of :func:`ons_output_areas`. The function
    returns ``OA21CD``, ``LSOA21CD``, ``LSOA21NM`` and ``workers``, in ``crs`` (WGS 84 by
    default). The census took place in March 2021, when many people worked from home; they are
    counted where they live.
    """
    area = _area(area)
    boundaries = _output_area_boundaries(area, folder)
    table = fetch(SOURCES["ons_census_2021_wp001"], folder)
    with zipfile.ZipFile(table) as archive, archive.open("WP001_oa.csv") as fh:
        counts = pd.read_csv(fh)
    counts = counts.rename(columns={"Output Areas Code": "OA21CD", "Count": "workers"})
    areas = boundaries.merge(counts[["OA21CD", "workers"]], on="OA21CD", how="left")
    areas["workers"] = areas["workers"].fillna(0).astype(int)
    attribution = (
        f"{ONS_OUTPUT_AREAS_SOURCE.attribution} {SOURCES['ons_census_2021_wp001'].attribution}"
    )
    return _finish(areas, area, crs, attribution)


def epci_boundary(code: str, crs=None, *, folder=None) -> gpd.GeoDataFrame:
    """Download the boundary of a French grouping of municipalities (EPCI).

    The function returns ``nom``, ``code`` and ``population``, in ``crs`` (WGS 84 by default).
    For example, the code of Grenoble-Alpes-Métropole is 200040715.
    """
    frame = gpd.read_file(fetch(epci_source(code), folder))
    frame.attrs["attribution"] = epci_source(code).attribution
    return frame.to_crs(crs) if crs is not None else frame


def insee_grid(area, crs=None, *, folder=None) -> gpd.GeoDataFrame:
    """Download the inhabited 200 m cells of France that intersect ``area`` (INSEE, 2021).

    The source is Filosofi 2021. The function returns the cells as squares, in ``crs``
    (ETRS89-LAEA, EPSG:3035, by default), with:

    - ``idcar_200m``;
    - ``population`` (``ind``: residents) and ``households`` (``men``);
    - ``poor_households`` (``men_pauv``: below the poverty line, i.e. 60% of the median standard
      of living);
    - ``living_standard`` (``ind_snv`` over ``ind``: the mean yearly standard of living of the
      residents, in euros);
    - the other counts of the file, with their original names (households by size and tenure,
      dwellings by age, residents by age).

    The values of the cells with fewer than 11 households are imputed from their neighbours
    (``i_est_200`` is 1). The file is about 90 MB, for all of metropolitan France.

    Only metropolitan France is supported. In fact, Martinique and La Réunion are included in the
    same file, but their grids have different projections. When the area is outside metropolitan
    France, the function raises a ValueError.
    """
    area = _area(area)
    west, south, east, north = area.to_crs(3035).total_bounds
    # metropolitan France and Corsica, in ETRS89-LAEA, with a margin
    if west > 4_300_000 or east < 3_150_000 or south > 3_200_000 or north < 2_000_000:
        raise ValueError("insee_grid reads metropolitan France only, and the area lies outside it")
    source = SOURCES["insee_filosofi_2021"]
    path = fetch(source, folder)
    frames = []
    with zipfile.ZipFile(path) as archive, archive.open("carreaux_200m_met.csv") as fh:
        for chunk in pd.read_csv(fh, chunksize=500_000):
            ids = chunk["idcar_200m"].str.extract(r"N(\d+)E(\d+)$").astype(float)
            inside = ids[1].between(west - 200, east) & ids[0].between(south - 200, north)
            if inside.any():
                frames.append(
                    chunk.loc[inside].assign(_y=ids.loc[inside, 0], _x=ids.loc[inside, 1])
                )
    cells = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["idcar_200m", "ind", "men", "men_pauv", "ind_snv", "_x", "_y"])
    )
    squares = [box(x, y, x + 200, y + 200) for x, y in zip(cells["_x"], cells["_y"], strict=True)]
    cells = cells.drop(columns=["_x", "_y"]).rename(
        columns={"ind": "population", "men": "households", "men_pauv": "poor_households"}
    )
    cells["living_standard"] = cells["ind_snv"] / cells["population"].where(cells["population"] > 0)
    grid = gpd.GeoDataFrame(cells, geometry=squares, crs=3035)
    return _finish(grid, area, crs, source.attribution)


def sirene_workplaces(area, crs=None, *, folder=None) -> gpd.GeoDataFrame:
    """Download the establishments with employees in France, as points (INSEE, Sirene).

    The function returns the active establishments (``etatAdministratif`` A) with at least one
    employee in their latest headcount band, within the bounding box of ``area``. The data is the
    Sirene register of INSEE, as geocoded by Opendatasoft. The columns are ``workers`` (the
    middle of the band: see ``SIRENE_EMPLOYEES``), ``band`` (its code), ``section`` (the
    activity, NAF section) and the point, in ``crs`` (WGS 84 by default). The names of the
    establishments are not included, since some of them are names of people.

    Only employees are counted, not the self-employed. They are located at the address of their
    establishment, as last declared to INSEE. As a consequence, all the staff of a firm may be
    located at its head office.
    """
    area = _area(area)
    left, bottom, right, top = area.to_crs(4326).total_bounds
    # rounded outwards, to about 100 m, so that the cached file serves the same area again
    west, south = np.floor(left * 1e3) / 1e3, np.floor(bottom * 1e3) / 1e3
    east, north = np.ceil(right * 1e3) / 1e3, np.ceil(top * 1e3) / 1e3
    tag = hashlib.sha1(f"{west},{south},{east},{north}".encode()).hexdigest()[:10]
    path = data_dir(folder) / f"insee_sirene_{tag}.csv"
    if not path.exists():
        query = urllib.parse.urlencode(
            {
                "select": "trancheeffectifsetablissementtriable,sectionetablissement,"
                "geolocetablissement",
                "where": 'etatadministratifetablissement="Actif" and '
                "trancheeffectifsetablissementtriable>=1 and "
                f"in_bbox(geolocetablissement, {south}, {west}, {north}, {east})",
                "delimiter": ";",
            }
        )
        url = f"{SIRENE_SOURCE.url}?{query}"
        partial = path.with_suffix(".part.csv")
        for attempt in range(3):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(request, timeout=600) as response:
                    partial.write_bytes(response.read())
                break
            except (OSError, http.client.HTTPException) as error:
                # a refused query (4xx, other than too many requests) fails the same way again
                refused = isinstance(error, urllib.error.HTTPError) and (
                    400 <= error.code < 500 and error.code != 429
                )
                if refused or attempt == 2:
                    raise RuntimeError(f"could not read Sirene: {error}") from error
                time.sleep(10 * 2**attempt)
        partial.replace(path)
        write_record(SIRENE_SOURCE, path, url)
    table = pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype={"geolocetablissement": str})
    table = table.dropna(subset=["geolocetablissement"])
    if table.empty:  # no establishment with employees, or none with a position
        lat_lon = pd.DataFrame({0: pd.Series(dtype=float), 1: pd.Series(dtype=float)})
    else:
        lat_lon = table["geolocetablissement"].str.split(",", n=1, expand=True).astype(float)
    band = table["trancheeffectifsetablissementtriable"].astype(int)
    places = gpd.GeoDataFrame(
        {
            "workers": band.map(SIRENE_EMPLOYEES).fillna(0.0).astype(float),
            "band": band,
            "section": table["sectionetablissement"].astype(object),
        },
        geometry=gpd.points_from_xy(lat_lon[1].to_numpy(), lat_lon[0].to_numpy()),
        crs=4326,
    )
    return _finish(places, area, crs, SIRENE_SOURCE.attribution)
