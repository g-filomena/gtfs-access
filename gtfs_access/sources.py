"""Open data sources: where to download them, under which licence, and how to credit them.

``fetch`` downloads a source once into a data folder and writes, next to the file, a
``<file>.source.json`` with the URL, the publisher, the licence and the download time.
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
    """An open dataset and where to download it.

    ``url`` is the download URL, or a function that finds the current one (for portals
    that publish each update under a new address). A source that needs a free API key
    names in ``key_env`` the environment variable that holds it, and in ``key_param`` the
    query parameter that carries it; the key is never written next to the file.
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
        """The source's metadata as a dict, without the URL resolver."""
        record = asdict(self)
        record.pop("url")
        for name in ("key_param", "key_help"):
            record.pop(name)
        return record


def _ckan_resource_url(portal: str, package: str, fmt: str) -> Callable[[], str]:
    """The current download URL of the first ``fmt`` resource of a CKAN package."""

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
    """The GTFS timetables of the Bus Open Data Service (England, Scotland and Wales) for a region.

    The feeds carry buses and, in London, the Underground, the DLR and Tramlink; they
    carry no National Rail services.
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


def data_dir(folder: str | os.PathLike | None = None) -> Path:
    """The folder for downloads: ``folder``, else ``$GTFS_ACCESS_DATA``, else ``./data``."""
    path = Path(folder or os.environ.get("GTFS_ACCESS_DATA") or "data")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _retryable(error: Exception) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        return error.code == 429 or error.code >= 500
    return isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError))


def _download(url: str, path: Path, *, attempts: int = 3, wait: float = 10.0) -> None:
    """Download ``url`` to ``path`` through a temporary file, retrying transient failures."""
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
            Path(tmp.name).replace(path)
            return
        except Exception as error:
            if tmp is not None:
                Path(tmp.name).unlink(missing_ok=True)
            if attempt == attempts - 1 or not _retryable(error):
                raise
            time.sleep(wait * 2**attempt)


def fetch(
    source: str | DataSource,
    folder: str | os.PathLike | None = None,
    *,
    refresh: bool = False,
    max_age_days: float | None = None,
    attempts: int = 3,
) -> Path:
    """Download a source into ``folder`` (see ``data_dir``) and return the file's path.

    A file already there is reused, unless ``refresh`` is true or it is older than
    ``max_age_days``. Next to the file goes ``<file>.source.json``, with the URL, the
    publisher, the licence, the attribution and the download time. A download that fails
    on the network or the server's side (5xx, 429) is tried again ``attempts`` times in
    all, waiting longer each time; the file is replaced only once a download completes.
    """
    if isinstance(source, str):
        try:
            source = SOURCES[source]
        except KeyError:
            raise KeyError(f"unknown source {source!r}; known: {', '.join(SOURCES)}") from None
    path = data_dir(folder) / source.filename
    if path.exists() and not refresh:
        age_days = (dt.datetime.now().timestamp() - path.stat().st_mtime) / 86400
        if max_age_days is None or age_days <= max_age_days:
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
    """Write ``<file>.source.json`` next to ``path``: where it came from, and its licence."""
    record = {
        **source.record(),
        "url": url,
        "downloaded": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    meta = Path(path).with_name(Path(path).name + ".source.json")
    meta.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def sources_table(keys: list[str | DataSource] | None = None) -> pd.DataFrame:
    """The sources (keys of ``SOURCES``, or sources of your own), with their publisher,
    licence and attribution, as a table."""
    chosen = (
        [key if isinstance(key, DataSource) else SOURCES[key] for key in keys]
        if keys is not None
        else list(SOURCES.values())
    )
    return pd.DataFrame([source.record() for source in chosen]).set_index("key")
