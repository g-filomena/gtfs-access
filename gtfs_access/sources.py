"""Open data sources, with their download address, licence and attribution.

The function ``fetch`` downloads a source once into a data folder. It also writes, next to the
file, a ``<file>.source.json`` with the URL, the publisher, the licence and the time of the
download.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

USER_AGENT = "gtfs-access (https://github.com/g-filomena/gtfs-access)"

OGL_V3 = (
    "Open Government Licence v3.0",
    "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/",
)
OGL_V2 = (
    "Open Government Licence v2.0",
    "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/2/",
)
CC_BY_4 = ("Creative Commons Attribution 4.0", "https://creativecommons.org/licenses/by/4.0/")
ODBL = ("Open Database License 1.0", "https://opendatacommons.org/licenses/odbl/1-0/")

OSM_ATTRIBUTION = "© OpenStreetMap contributors"
"""Attribution for maps and data derived from OpenStreetMap (ODbL 1.0)."""


@dataclass(frozen=True)
class DataSource:
    """An open dataset, with the information needed to download it.

    ``url`` can be the address of the file or a function that returns the current one. The latter
    is needed for the portals that publish each update at a new address. When a source requires a
    free API key, ``key_env`` is the name of the environment variable that contains it, and
    ``key_param`` is the corresponding parameter of the request. The key is never written next to
    the file.
    """

    key: str
    title: str
    publisher: str
    page: str
    licence: str
    licence_url: str
    attribution: str
    filename: str
    url: str | Callable[[], str] = field(repr=False)
    coverage: str = ""
    key_env: str = ""
    key_param: str = ""
    key_help: str = ""

    def download_url(self) -> str:
        return self.url() if callable(self.url) else self.url

    def record(self) -> dict:
        """Return the metadata of the source as a dictionary, without the function for the URL."""
        record = asdict(self)
        record.pop("url")
        for name in ("key_param", "key_help"):
            record.pop(name)
        return record


def _ckan_resource_url(portal: str, package: str, fmt: str) -> Callable[[], str]:
    """Return the current download URL of the first ``fmt`` resource of a CKAN package."""

    def resolve() -> str:
        request = urllib.request.Request(
            f"{portal}/api/3/action/package_show?id={package}",
            headers={"User-Agent": USER_AGENT},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            package_info = json.load(response)["result"]
        for resource in package_info["resources"]:
            if (resource.get("format") or "").lower() == fmt.lower():
                return resource["url"]
        raise LookupError(f"no {fmt} resource in {portal} package {package}")

    return resolve


BODS_REGIONS = (
    "all",
    "east_anglia",
    "east_midlands",
    "london",
    "north_east",
    "north_west",
    "scotland",
    "south_east",
    "south_west",
    "wales",
    "west_midlands",
    "yorkshire",
)


def bods_source(region: str) -> DataSource:
    """Return the GTFS timetables of a region from the Bus Open Data Service.

    The service covers England, Scotland and Wales. The feeds include the buses and, in London,
    the Underground, the DLR and Tramlink. They do not include the National Rail services.
    """
    if region not in BODS_REGIONS:
        raise ValueError(f"region must be one of {', '.join(BODS_REGIONS)}")
    licence, licence_url = OGL_V3
    return DataSource(
        key=f"bods_{region}",
        title=f"Bus Open Data Service timetables, GTFS ({region.replace('_', ' ')})",
        publisher="Department for Transport",
        page="https://data.bus-data.dft.gov.uk/",
        licence=licence,
        licence_url=licence_url,
        attribution="Contains public sector information licensed under the Open Government Licence v3.0 (Department for Transport, Bus Open Data Service).",
        filename=f"bods_{region}.zip",
        url=f"https://data.bus-data.dft.gov.uk/timetable/download/gtfs-file/{region}/",
        coverage="Bus services; in London also the Underground, the DLR and Tramlink",
    )


SOURCES: dict[str, DataSource] = {
    source.key: source
    for source in [
        *(bods_source(region) for region in BODS_REGIONS),
        DataSource(
            key="milano_atm",
            title="Orari del trasporto pubblico locale nel Comune di Milano, GTFS",
            publisher="AMAT - Agenzia Mobilità Ambiente Territorio, Comune di Milano",
            page="https://dati.comune.milano.it/dataset/ds929-orari-del-trasporto-pubblico-locale-nel-comune-di-milano-in-formato-gtfs",
            licence="Creative Commons Attribution (CC BY)",
            licence_url="https://opendefinition.org/licenses/cc-by/",
            attribution="Comune di Milano - AMAT, GTFS del trasporto pubblico locale (CC BY).",
            filename="milano_atm.zip",
            url=_ckan_resource_url(
                "https://dati.comune.milano.it",
                "ds929-orari-del-trasporto-pubblico-locale-nel-comune-di-milano-in-formato-gtfs",
                "GTFS",
            ),
            coverage="ATM metro, tram, bus and trolleybus in Milan and nearby municipalities",
        ),
        DataSource(
            key="lombardia_trenord",
            title="Orario Ferroviario Regionale, GTFS",
            publisher="Trenord, through Regione Lombardia open data",
            page="https://www.dati.lombardia.it/d/3z4k-mxz9",
            licence=CC_BY_4[0],
            licence_url=CC_BY_4[1],
            attribution="Trenord, Orario Ferroviario Regionale (Regione Lombardia open data, CC BY 4.0).",
            filename="lombardia_trenord.zip",
            url="https://www.dati.lombardia.it/download/3z4k-mxz9/application%2Fzip",
            coverage="Trenord regional and suburban trains (S lines) and Malpensa Express",
        ),
        DataSource(
            key="grenoble_m_reso",
            title="Horaires théoriques du réseau TAG (M réso), GTFS",
            publisher="Mobilités M - Syndicat Mixte des Mobilités de l'Aire Grenobloise (SMMAG)",
            page="https://transport.data.gouv.fr/datasets/horaires-theoriques-du-reseau-tag",
            licence=ODBL[0],
            licence_url=ODBL[1],
            attribution="Mobilités M - SMMAG, horaires théoriques du réseau TAG (ODbL).",
            filename="grenoble_m_reso.zip",
            url="https://data.mobilites-m.fr/api/gtfs/SEM",
            coverage="Trams and buses of the Grenoble area (M réso, formerly TAG), with the "
            "step-free access of stops and vehicles",
        ),
        DataSource(
            key="sncf_france",
            title="Horaires des TGV, Intercités et TER, GTFS",
            publisher="SNCF Voyageurs",
            page="https://transport.data.gouv.fr/datasets/horaires-sncf",
            licence=ODBL[0],
            licence_url=ODBL[1],
            attribution="SNCF Voyageurs, horaires des TGV, Intercités et TER (ODbL).",
            filename="sncf_france.zip",
            url="https://eu.ftp.opendatasoft.com/sncf/plandata/"
            "Export_OpenData_SNCF_GTFS_NewTripId.zip",
            coverage="Every TGV, Intercités and TER train of France, and the coaches that "
            "stand in for them",
        ),
        DataSource(
            key="tfl_ptal_2015",
            title="Public Transport Accessibility Levels, 2015 grid values",
            publisher="Transport for London, through the London Datastore",
            page="https://data.london.gov.uk/dataset/public-transport-accessibility-levels",
            licence=OGL_V2[0],
            licence_url=OGL_V2[1],
            attribution="Transport for London, PTAL 2015 (London Datastore, Open Government Licence v2.0).",
            filename="tfl_ptal_2015_grid.zip",
            url="https://data.london.gov.uk/download/24rz6/514d2847-94a8-4b9d-8a70-fdded01719a0/2015%20%20PTALs%20Grid%20Values.zip",
            coverage="Access index and PTAL band every 100 m over Greater London",
        ),
        DataSource(
            key="uk_rail",
            title="UK National Rail, GTFS",
            publisher="National Rail Enquiries timetable, converted into GTFS by Interline "
            "(Transitland)",
            page="https://www.transit.land/feeds/f-uk~rail",
            licence="NRE Open Data Licence v3.0 (timetables); TfL open data; Open Government "
            "Licence v3.0 (NaPTAN stops); ODbL 1.0 (shapes map-matched on OpenStreetMap)",
            licence_url="https://opendata.nationalrail.co.uk/terms",
            attribution="Powered by National Rail Enquiries. Powered by TfL Open Data; contains "
            "OS data © Crown copyright and database rights. Contains public sector information "
            "licensed under the Open Government Licence v3.0 (NaPTAN). Shapes © OpenStreetMap "
            "contributors (ODbL). GTFS by Interline Technologies.",
            filename="uk_rail.zip",
            url="https://transit.land/api/v2/rest/feeds/f-uk~rail/download_latest_feed_version",
            coverage="Every National Rail operator in Great Britain, the Overground and the "
            "Elizabeth line included",
            key_env="TRANSITLAND_API_KEY",
            key_param="apikey",
            key_help="Sign in at https://www.transit.land, create an API key (the free plan "
            "is enough) and set it in the TRANSITLAND_API_KEY environment variable.",
        ),
        DataSource(
            key="ons_combined_authorities",
            title="Combined Authorities (December 2025) Boundaries EN BGC",
            publisher="Office for National Statistics, Open Geography Portal",
            page="https://geoportal.statistics.gov.uk/",
            licence=OGL_V3[0],
            licence_url=OGL_V3[1],
            attribution="Source: Office for National Statistics licensed under the Open "
            "Government Licence v3.0. Contains OS data © Crown copyright and database right "
            "2025.",
            filename="ons_combined_authorities.geojson",
            url="https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/"
            "Combined_Authorities_December_2025_Boundaries_EN_BGC/FeatureServer/0/query"
            "?where=1%3D1&outFields=CAUTH25CD,CAUTH25NM&outSR=4326&f=geojson",
            coverage="The 15 combined authorities of England, generalised to 20 m and clipped "
            "to the coastline; the name is in CAUTH25NM",
        ),
        DataSource(
            key="naptan",
            title="National Public Transport Access Nodes (NaPTAN), stops",
            publisher="Department for Transport",
            page="https://beta-naptan.dft.gov.uk/",
            licence=OGL_V3[0],
            licence_url=OGL_V3[1],
            attribution="Contains public sector information licensed under the Open Government Licence v3.0 (Department for Transport, NaPTAN).",
            filename="naptan_stops.csv",
            url="https://naptan.api.dft.gov.uk/v1/access-nodes?dataFormat=csv",
            coverage="Every bus stop, rail station, tram and metro stop in Great Britain, with "
            "coordinates; rail stations are keyed by TIPLOC (ATCO code 9100<TIPLOC>)",
        ),
    ]
}


CC0 = ("Creative Commons CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/")

MOBILITY_DATABASE_CATALOG = DataSource(
    key="mobility_database_catalog",
    title="The Mobility Database catalog of transit feeds",
    publisher="MobilityData",
    page="https://mobilitydatabase.org/",
    licence=CC0[0],
    licence_url=CC0[1],
    attribution="Feed catalog: the Mobility Database, MobilityData (CC0 1.0).",
    filename="mobility_database_catalog.csv",
    url="https://share.mobilitydata.org/catalogs-csv",
    coverage="The GTFS feeds of the world that MobilityData lists: their producers' URLs, a "
    "copy of the latest version kept by MobilityData, their licence and bounding box",
)
"""The catalog that ``find_feeds`` searches; each feed in it has a licence of its own."""

SOURCES[MOBILITY_DATABASE_CATALOG.key] = MOBILITY_DATABASE_CATALOG

_CATALOG_COLUMNS = {
    "mdb_source_id": "feed",
    "provider": "provider",
    "name": "name",
    "location.country_code": "country",
    "location.subdivision_name": "subdivision",
    "location.municipality": "municipality",
    "status": "status",
    "is_official": "official",
    "urls.direct_download": "url",
    "urls.latest": "latest",
    "urls.license": "licence_url",
    "urls.authentication_type": "authentication",
    "redirect.id": "replaced_by",
    "location.bounding_box.minimum_longitude": "west",
    "location.bounding_box.minimum_latitude": "south",
    "location.bounding_box.maximum_longitude": "east",
    "location.bounding_box.maximum_latitude": "north",
}


def _catalog(folder=None, max_age_days: float = 7) -> pd.DataFrame:
    """Return the GTFS feeds of the Mobility Database catalog, one row each.

    When the local copy is too old but a new one cannot be downloaded, the function uses it with
    a warning.
    """
    path = data_dir(folder) / MOBILITY_DATABASE_CATALOG.filename
    old = path.exists()
    try:
        fetch(
            MOBILITY_DATABASE_CATALOG,
            folder,
            max_age_days=max_age_days,
            attempts=1 if old else 3,
        )
    except OSError as error:  # no network, or the server's errors
        if not old:
            raise
        day = dt.date.fromtimestamp(path.stat().st_mtime)
        warnings.warn(
            f"the Mobility Database catalog could not be updated ({error}): using the copy "
            f"of {day}",
            stacklevel=3,
        )
    table = pd.read_csv(path, dtype=str)
    table = table.loc[table["data_type"].eq("gtfs")]
    table = table[[column for column in _CATALOG_COLUMNS if column in table]].rename(
        columns=_CATALOG_COLUMNS
    )
    table["feed"] = "mdb-" + table["feed"].astype(str)
    table["official"] = table["official"].eq("True")
    table["status"] = table["status"].fillna("active")
    # the first of them, as 1055 or mdb-1055; those of other catalogs (tld-688) stay as they are
    replaced_by = table["replaced_by"].str.split(r"[,|]", regex=True).str[0].str.strip()
    table["replaced_by"] = replaced_by.str.replace(r"^(\d+)$", r"mdb-\1", regex=True)
    for column in ("west", "south", "east", "north"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    return table.reset_index(drop=True)


def find_feeds(
    area=None,
    *,
    point: tuple[float, float] | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    country: str | None = None,
    include_inactive: bool = False,
    catalog: str = "mobility_database",
    folder: str | os.PathLike | None = None,
    max_age_days: float = 7,
) -> pd.DataFrame:
    """Find the GTFS feeds that cover an area. Their ids can be used in ``fetch``.

    Choose between the following catalogs:

    - ``"mobility_database"`` (the default) does not require an account. The catalog of
      MobilityData (``MOBILITY_DATABASE_CATALOG``, CC0) is downloaded once, and again after
      ``max_age_days``. If the download fails, the existing copy is used, with a warning.
    - ``"transitland"`` requires an area and a free API key in ``TRANSITLAND_API_KEY``. It is
      often more complete and up to date.

    The area can be provided as ``area`` (a GeoDataFrame, a GeoSeries or a Shapely geometry in
    EPSG:4326), ``point`` (lat, lon) or ``bbox`` (west, south, east, north, in degrees). When
    none of them is provided, all the feeds are returned. A feed covers the area when the
    bounding box of its stops overlaps it; the feeds without a bounding box in the catalog are
    not included. ``country`` (ISO code, e.g. ``"FR"``) only keeps the feeds of one country. This
    is useful because the feeds with international lines may have a bounding box as large as a
    continent.

    The function returns one row per feed, with the following columns:

    - ``feed``: the id of the feed, e.g. ``mdb-1055``, which can be downloaded with
      ``fetch("mdb-1055")``;
    - ``provider``, ``name``, ``country``, ``subdivision``, ``municipality`` and ``status``;
    - ``official``: whether the feed is published by the agency itself;
    - ``url``: the address of the producer;
    - ``latest``: the address of the copy kept by MobilityData;
    - ``licence_url``;
    - ``replaced_by``: the feed that replaces a deprecated one;
    - the bounding box.

    The feeds are sorted from the smallest to the largest bounding box, so that the local feeds
    precede the national ones; among equals, the official ones come first. The feeds that are
    inactive or deprecated, i.e. replaced by another one, are only returned when
    ``include_inactive=True``. When the id in ``replaced_by`` does not start with ``mdb-`` (e.g.
    ``tld-688``), the feed is not in the catalog and cannot be used in ``fetch``.

    With Transitland, the ids are Onestop IDs (``f-u0h0-tag``), ``latest`` is the copy kept by
    Transitland, ``fetched`` is the day on which the feed was last read, and the bounding box
    refers to the stops of the latest version. ``country``, ``official``, ``replaced_by`` and the
    columns of the place are only available in the Mobility Database.

    Each feed has its own licence. The user has to check it before publishing any result based on
    the feed.
    """
    if sum(value is not None for value in (area, point, bbox)) > 1:
        raise ValueError("give one of area, point and bbox")
    if catalog not in ("mobility_database", "transitland"):
        raise ValueError("catalog must be 'mobility_database' or 'transitland'")
    if point is not None:
        lat, lon = point
        bbox = (lon, lat, lon, lat)
    elif area is not None:
        import geopandas as gpd
        from shapely.geometry.base import BaseGeometry

        if isinstance(area, BaseGeometry):
            area = gpd.GeoSeries([area], crs=4326)
        bbox = tuple(float(value) for value in area.to_crs(4326).total_bounds)
    if catalog == "transitland":
        if country is not None:
            raise ValueError("country is for the Mobility Database: Transitland does not give it")
        if bbox is None:
            raise ValueError("Transitland is searched by area: give area, point or bbox")
        table = _transitland_feeds(bbox)
    else:
        table = _catalog(folder, max_age_days)
    if country is not None:
        table = table.loc[table["country"].str.upper().eq(country.upper())]
    if not include_inactive:
        table = table.loc[table["status"].isin(["active", "development"])]
    if bbox is not None:
        west, south, east, north = bbox
        known = table[["west", "south", "east", "north"]].notna().all(axis=1)
        table = table.loc[
            known
            & (table["west"] <= east)
            & (table["east"] >= west)
            & (table["south"] <= north)
            & (table["north"] >= south)
        ]
    size = (table["east"] - table["west"]) * (table["north"] - table["south"])
    order = table.assign(_size=size.fillna(float("inf"))).sort_values(
        ["_size", "official"], ascending=[True, False]
    )
    return order.drop(columns=["_size", "authentication"], errors="ignore").reset_index(drop=True)


TRANSITLAND_API = "https://transit.land/api/v2/rest"


def _transitland_get(path: str, params: dict) -> dict:
    """Request a page of Transitland's REST API. The key is sent in a header, not in the URL."""
    api_key = os.environ.get("TRANSITLAND_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Transitland needs an API key. Sign in at https://www.transit.land, create an API "
            "key (the free plan is enough) and set it in the TRANSITLAND_API_KEY environment "
            "variable; or search the Mobility Database, which needs none."
        )
    request = urllib.request.Request(
        f"{TRANSITLAND_API}/{path}?{urllib.parse.urlencode(params)}",
        headers={"apikey": api_key, "User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def _transitland_feeds(bbox: tuple[float, float, float, float], limit: int = 100) -> pd.DataFrame:
    """Return the GTFS feeds of Transitland whose stops are in ``bbox``, one row each."""
    west, south, east, north = bbox
    params = {"spec": "gtfs", "bbox": f"{west},{south},{east},{north}", "limit": limit}
    rows = []
    while True:
        page = _transitland_get("feeds", params)
        for feed in page.get("feeds", []):
            state = feed.get("feed_state") or {}
            version = state.get("feed_version") or {}
            points = [
                point
                for ring in ((version.get("geometry") or {}).get("coordinates") or [])
                for point in ring
            ]
            lons = [point[0] for point in points]
            lats = [point[1] for point in points]
            licence = feed.get("license") or {}
            onestop = feed["onestop_id"]
            rows.append(
                {
                    "feed": onestop,
                    "provider": feed.get("name") or onestop,
                    "status": "active",
                    "url": (feed.get("urls") or {}).get("static_current"),
                    "latest": f"{TRANSITLAND_API}/feeds/{onestop}/download_latest_feed_version",
                    "licence": licence.get("spdx_identifier") or None,
                    "licence_url": licence.get("url") or None,
                    "fetched": (version.get("fetched_at") or "")[:10] or None,
                    "west": min(lons) if lons else None,
                    "south": min(lats) if lats else None,
                    "east": max(lons) if lons else None,
                    "north": max(lats) if lats else None,
                }
            )
        after = (page.get("meta") or {}).get("after")
        if not after or not page.get("feeds"):
            break
        params = {**params, "after": after}
    columns = ["feed", "provider", "status", "url", "latest", "licence", "licence_url", "fetched"]
    table = pd.DataFrame(rows, columns=[*columns, "west", "south", "east", "north"])
    for column in ("west", "south", "east", "north"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    return table.assign(official=pd.NA, country=pd.NA)


def mobility_database_source(
    feed: str | int, *, mirror: bool = True, folder: str | os.PathLike | None = None
) -> DataSource:
    """Return a feed of the Mobility Database as a source for ``fetch``, given its id.

    The id has the form ``mdb-1055``. When ``mirror=True`` (the default), the file is the copy of
    the latest version kept by MobilityData. This copy does not require a key, even when the URL
    of the producer does. Otherwise, the URL of the producer is used. The licence is the one of
    the feed, available at ``licence_url`` when it is included in the catalog.
    """
    feed = str(feed)
    feed = feed if feed.startswith("mdb-") else f"mdb-{feed}"
    table = _catalog(folder)
    rows = table.loc[table["feed"].eq(feed)]
    if rows.empty:
        raise KeyError(f"{feed} is not a GTFS feed of the Mobility Database")
    row = rows.iloc[0]
    if not mirror and str(row["authentication"]) in ("1", "2"):
        raise ValueError(f"{feed}: the producer's URL needs a key; use the mirror")
    licence_url = row["licence_url"] if isinstance(row["licence_url"], str) else ""
    place = ", ".join(
        str(value)
        for value in (row["municipality"], row["subdivision"], row["country"])
        if isinstance(value, str)
    )
    name = f" ({row['name']})" if isinstance(row["name"], str) else ""
    return DataSource(
        key=feed,
        title=f"{row['provider']}{name}, GTFS",
        publisher=f"{row['provider']}, through the Mobility Database",
        page=f"https://mobilitydatabase.org/feeds/gtfs/{feed}",
        licence="The feed's own licence" + ("" if licence_url else ": not in the catalog"),
        licence_url=licence_url,
        attribution=f"{row['provider']}, GTFS timetables (feed {feed} of the Mobility Database).",
        filename=f"{feed}.zip",
        url=row["latest"] if mirror else row["url"],
        coverage=place,
    )


def transitland_source(onestop_id: str) -> DataSource:
    """Return a feed of Transitland as a source for ``fetch``, given its Onestop ID.

    The Onestop ID has the form ``f-u0h0-tag``. The latest version kept by Transitland is
    downloaded. This requires a free API key in ``TRANSITLAND_API_KEY``. The licence is the one
    of the feed, available on its Transitland page.
    """
    return DataSource(
        key=onestop_id,
        title=f"Transitland feed {onestop_id}, GTFS",
        publisher="Through Transitland (Interline Technologies)",
        page=f"https://www.transit.land/feeds/{onestop_id}",
        licence="The feed's own licence",
        licence_url=f"https://www.transit.land/feeds/{onestop_id}",
        attribution=f"GTFS timetables of {onestop_id}, through Transitland.",
        filename=f"transitland_{onestop_id.replace('~', '_')}.zip",
        url=f"https://transit.land/api/v2/rest/feeds/{onestop_id}/download_latest_feed_version",
        coverage="",
        key_env="TRANSITLAND_API_KEY",
        key_param="apikey",
        key_help="Sign in at https://www.transit.land, create an API key (the free plan is "
        "enough) and set it in the TRANSITLAND_API_KEY environment variable.",
    )


def _known_source(key: str, folder=None) -> DataSource:
    """Return a source from its key in ``SOURCES``, or from a Mobility Database or Transitland id."""
    if key in SOURCES:
        return SOURCES[key]
    if key.startswith("mdb-"):
        return mobility_database_source(key, folder=folder)
    if key.startswith("f-"):
        return transitland_source(key)
    raise KeyError(
        f"unknown source {key!r}: a key of SOURCES ({', '.join(SOURCES)}), a Mobility "
        "Database feed (mdb-<id>, see find_feeds) or a Transitland one (f-<onestop id>)"
    )


def data_dir(folder: str | os.PathLike | None = None) -> Path:
    """Return the folder for the downloads: ``folder``, else ``$GTFS_ACCESS_DATA``, else ``./data``."""
    path = Path(folder or os.environ.get("GTFS_ACCESS_DATA") or "data")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _retryable(error: Exception) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        return error.code == 429 or error.code >= 500
    return isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError))


def _is_web_page(path: Path) -> bool:
    """Check whether a file is an HTML page, on the basis of its first bytes."""
    with open(path, "rb") as file:
        start = file.read(512)
    return start.lstrip(b"\xef\xbb\xbf \t\r\n").lower().startswith((b"<!doctype html", b"<html"))


def _download(url: str, path: Path, *, attempts: int = 3, wait: float = 10.0) -> None:
    """Download ``url`` to ``path`` through a temporary file; try again after temporary failures."""
    attempts = max(1, int(attempts))
    for attempt in range(attempts):
        tmp = None
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=600) as response:
                with tempfile.NamedTemporaryFile(
                    dir=path.parent, delete=False, suffix=".part"
                ) as tmp:
                    shutil.copyfileobj(response, tmp, length=1 << 20)
            if path.suffix.lower() not in (".html", ".htm") and _is_web_page(Path(tmp.name)):
                # some portals report their errors in a page, with HTTP 200
                raise urllib.error.URLError(f"the server sent a web page instead of {path.name}")
            Path(tmp.name).replace(path)
            return
        except Exception as error:
            if tmp is not None:
                Path(tmp.name).unlink(missing_ok=True)
            if attempt == attempts - 1 or not _retryable(error):
                raise
            time.sleep(wait * 2**attempt)


def _is_fresh(path: Path, max_age_days: float | None) -> bool:
    """Check that ``path`` exists and is not older than ``max_age_days`` (None: any age)."""
    if not path.exists():
        return False
    age_days = (dt.datetime.now().timestamp() - path.stat().st_mtime) / 86400
    return max_age_days is None or age_days <= max_age_days


def fetch(
    source: str | DataSource,
    folder: str | os.PathLike | None = None,
    *,
    refresh: bool = False,
    max_age_days: float | None = None,
    attempts: int = 3,
) -> Path:
    """Download a source into ``folder`` (see ``data_dir``) and return the path of the file.

    ``source`` can be:

    - a ``DataSource``;
    - a key of ``SOURCES``;
    - the id of a feed of the Mobility Database (``mdb-1055``, see ``find_feeds``);
    - the Onestop ID of a feed of Transitland (``f-u0h0-tag``), which requires
      ``TRANSITLAND_API_KEY``.

    When the file already exists, it is not downloaded again, unless ``refresh=True`` or the file
    is older than ``max_age_days``. The function also writes ``<file>.source.json`` next to the
    file, with the URL, the publisher, the licence, the attribution and the time of the download.

    When the download fails because of the network or the server (5xx, 429, or a web page instead
    of the file), the function makes up to ``attempts`` attempts, waiting longer after each of
    them. An existing file is only replaced when the download is complete.
    """
    if isinstance(source, str):
        if source.startswith("mdb-") and not refresh:
            # already here: no need of the catalog, which may be due for another download
            path = data_dir(folder) / f"{source}.zip"
            if _is_fresh(path, max_age_days):
                return path
        source = _known_source(source, folder)
    path = data_dir(folder) / source.filename
    if not refresh and _is_fresh(path, max_age_days):
        return path

    url = source.download_url()
    request_url = url
    if source.key_env:
        api_key = os.environ.get(source.key_env)
        if not api_key:
            raise RuntimeError(f"{source.key} needs an API key. {source.key_help}")
        query = urllib.parse.urlencode({source.key_param: api_key})
        request_url = f"{url}{'&' if '?' in url else '?'}{query}"
    _download(request_url, path, attempts=attempts)
    write_record(source, path, url)
    return path


def write_record(source: DataSource, path: Path, url: str) -> Path:
    """Write ``<file>.source.json`` next to ``path``, with the origin of the file and its licence."""
    record = {
        **source.record(),
        "url": url,
        "downloaded": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    meta = Path(path).with_name(Path(path).name + ".source.json")
    meta.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def sources_table(keys: list[str | DataSource] | None = None) -> pd.DataFrame:
    """Return a table of the sources, with their publisher, licence and attribution.

    The sources can be keys of ``SOURCES``, ids of feeds (as in ``fetch``) or ``DataSource``
    objects defined by the user.
    """
    chosen = (
        [key if isinstance(key, DataSource) else _known_source(key) for key in keys]
        if keys is not None
        else list(SOURCES.values())
    )
    return pd.DataFrame([source.record() for source in chosen]).set_index("key")
