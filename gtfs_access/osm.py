"""Walking networks and boundaries from OpenStreetMap, through OSMnx.

OSMnx is installed with ``pip install gtfs-access[osm]``.

OpenStreetMap data is © OpenStreetMap contributors and is available under the Open Database
License 1.0. The maps and the results based on it must include this attribution
(``OSM_ATTRIBUTION``).
"""

from __future__ import annotations

import os
import time
import warnings
from pathlib import Path

import geopandas as gpd
import pandas as pd
from pyproj import CRS
from shapely.geometry.base import BaseGeometry

from .sources import OSM_ATTRIBUTION, data_dir

EDGE_COLUMNS = ["u", "v", "key", "length", "highway", "name", "wheelchair", "geometry"]
# The public Overpass servers turn requests away when busy: try them in turn.
OVERPASS_URLS = (
    "https://overpass-api.de/api",
    "https://overpass.private.coffee/api",
    "https://maps.mail.ru/osm/tools/overpass/api",
)


def _osmnx(cache_folder: str | os.PathLike | None):
    try:
        import osmnx as ox
    except ImportError as error:
        raise ImportError(
            "OpenStreetMap downloads need OSMnx: pip install gtfs-access[osm]"
        ) from error
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(Path(cache_folder) if cache_folder else data_dir() / "osm_cache")
    ox.settings.requests_timeout = max(ox.settings.requests_timeout, 600)
    if "wheelchair" not in ox.settings.useful_tags_way:  # for step_free
        ox.settings.useful_tags_way = [*ox.settings.useful_tags_way, "wheelchair"]
    return ox


def _nothing_found(ox, error: Exception) -> bool:
    """Check that OSMnx found no feature, rather than receiving an answer without data."""
    empty = getattr(getattr(ox, "_errors", None), "InsufficientResponseError", None)
    return empty is not None and isinstance(error, empty) and str(error).startswith("No matching")


def _with_retries(ox, request, attempts: int, wait: float = 30.0):
    """Run an Overpass request. After each failure, wait longer and use the next server.

    When the answer contains no matching feature, the request is immediately repeated once on the
    next server. In fact, a server that runs out of time also returns no feature (with a remark
    in the log).
    """
    attempts = max(1, int(attempts))
    empty_answers = 0
    for attempt in range(attempts):
        ox.settings.overpass_url = OVERPASS_URLS[attempt % len(OVERPASS_URLS)]
        try:
            return request()
        except Exception as error:  # OSMnx and requests raise several kinds
            if attempt == attempts - 1:
                raise
            if _nothing_found(ox, error):
                empty_answers += 1
                if empty_answers > 1:
                    raise
                continue
            warnings.warn(
                f"{ox.settings.overpass_url}: {error.__class__.__name__}; retrying in {wait:.0f} s",
                stacklevel=3,
            )
            time.sleep(wait)
            wait *= 2
    raise AssertionError("unreachable")


def osm_boundary(place: str | list[str], crs=None, *, cache_folder=None) -> gpd.GeoDataFrame:
    """Download the boundary of a place from OpenStreetMap's Nominatim, e.g. ``"Milano, Italia"``.

    When a list of places is provided, the function returns one row for each of them. Use
    ``union_all()`` to obtain the entire area.
    """
    ox = _osmnx(cache_folder)
    boundary = ox.geocode_to_gdf(place)
    boundary.attrs["attribution"] = OSM_ATTRIBUTION
    return boundary.to_crs(crs) if crs is not None else boundary


def _polygon(area, buffer: float, crs) -> BaseGeometry:
    """Return ``area`` as one polygon in EPSG:4326, extended by ``buffer`` metres."""
    if isinstance(area, str):
        area = osm_boundary(area)
    elif isinstance(area, BaseGeometry):
        area = gpd.GeoSeries([area], crs=4326)
    shapes = gpd.GeoSeries(area.geometry, crs=area.crs)
    if buffer:
        projected = crs is not None and CRS.from_user_input(crs).is_projected
        metric = crs if projected else shapes.estimate_utm_crs()
        shapes = shapes.to_crs(metric).buffer(buffer)
    return shapes.to_crs(4326).union_all()


def walk_network(
    area=None,
    crs=None,
    *,
    point: tuple[float, float] | None = None,
    dist: float | None = None,
    buffer: float = 0.0,
    network_type: str = "walk",
    retain_all: bool = True,
    cache: str | os.PathLike | None = None,
    cache_folder: str | os.PathLike | None = None,
    attempts: int = 5,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Download the walking network of an area from OpenStreetMap, as nodes and edges.

    Parameters
    ----------
    area
        The name of a place for Nominatim (``"Milano, Italia"``), a GeoDataFrame or GeoSeries, or
        a Shapely geometry in EPSG:4326. It is not needed when ``point`` and ``dist`` are
        provided.
    crs
        The projected CRS of the result. By default, the local UTM zone is used.
    point, dist
        The latitude and longitude of a centre, and the distance around it, in metres.
    buffer
        The metres added around ``area``, to include the streets that are just outside it.
    network_type
        The network type of OSMnx (``"walk"`` by default).
    retain_all
        When ``True``, all the parts of the network are kept, rather than the largest connected
        one only. This is useful when a city is divided by water and its parts are not connected
        on foot (e.g. the Wirral and Liverpool, across the Mersey). In fact, their residents can
        still reach their own stops.
    cache
        A GeoPackage. If it exists, the network is read from it; otherwise, the network is saved
        there.
    cache_folder
        The folder in which OSMnx saves its HTTP cache. By default, ``osm_cache`` in
        ``data_dir()``.
    attempts
        The number of attempts when the Overpass servers are busy. After each of them, the
        function waits longer and uses the next server in ``OVERPASS_URLS``.

    Returns
    -------
    nodes, edges
        The undirected network. The nodes have ``nodeID``; the edges have ``u``, ``v``, ``key``,
        ``length`` (metres), ``highway``, ``name`` and ``wheelchair`` (when tagged; see
        :func:`step_free`). When OSMnx merges ways with different tags into one edge, their
        values are joined by ``;``. The attribution of OpenStreetMap is stored in
        ``.attrs["attribution"]`` of both.
    """
    if cache is not None and Path(cache).exists():
        nodes = gpd.read_file(cache, layer="nodes")
        edges = gpd.read_file(cache, layer="edges")
    else:
        ox = _osmnx(cache_folder)
        if point is not None:
            if dist is None:
                raise ValueError("give dist with point")
            graph = _with_retries(
                ox,
                lambda: ox.graph_from_point(
                    point, dist=dist, network_type=network_type, retain_all=retain_all
                ),
                attempts,
            )
        elif area is not None:
            polygon = _polygon(area, buffer, crs)
            graph = _with_retries(
                ox,
                lambda: ox.graph_from_polygon(
                    polygon, network_type=network_type, retain_all=retain_all
                ),
                attempts,
            )
        else:
            raise ValueError("give an area, or a point and dist")
        graph = ox.convert.to_undirected(graph)
        graph = ox.project_graph(graph, to_crs=crs) if crs is not None else ox.project_graph(graph)
        osm_nodes, osm_edges = ox.graph_to_gdfs(graph)
        nodes = osm_nodes.reset_index().rename(columns={"osmid": "nodeID"})[["nodeID", "geometry"]]
        edges = osm_edges.reset_index()
        edges = edges[[column for column in EDGE_COLUMNS if column in edges.columns]].copy()
        for column in ("highway", "name", "wheelchair"):
            if column in edges.columns:
                edges[column] = edges[column].map(_flatten)
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            nodes.to_file(cache, layer="nodes", driver="GPKG")
            edges.to_file(cache, layer="edges", driver="GPKG")
    for frame in (nodes, edges):
        frame.attrs["attribution"] = OSM_ATTRIBUTION
    return nodes, edges


def _flatten(value):
    """Join the lists that OSMnx creates when the merged edges have different tags."""
    if isinstance(value, list):
        return ";".join(str(v) for v in value)
    return None if pd.isna(value) else str(value)


STATION_TAGS = (
    "name",
    "railway",
    "train",
    "subway",
    "light_rail",
    "tram",
    "network",
    "operator",
    "ref:crs",
)


def osm_stations(
    area,
    crs=None,
    *,
    buffer: float = 0.0,
    cache: str | os.PathLike | None = None,
    cache_folder: str | os.PathLike | None = None,
    attempts: int = 5,
) -> gpd.GeoDataFrame:
    """Download the railway stations and halts (``railway=station|halt``) of an area, as points.

    See ``walk_network`` for ``area``, ``buffer``, ``cache`` and ``attempts``. The result
    includes the tags that describe the services: ``train``, ``subway``, ``light_rail``,
    ``tram``, ``network``, ``operator`` and ``ref:crs``.
    """
    if cache is not None and Path(cache).exists():
        stations = gpd.read_file(cache)
    else:
        ox = _osmnx(cache_folder)
        polygon = _polygon(area, buffer, crs)
        features = _with_retries(
            ox,
            lambda: ox.features_from_polygon(polygon, tags={"railway": ["station", "halt"]}),
            attempts,
        )
        features = features.reset_index()
        columns = [tag for tag in STATION_TAGS if tag in features.columns]
        stations = gpd.GeoDataFrame(
            features[columns].astype(object).where(features[columns].notna(), None),
            geometry=features.geometry.representative_point(),
            crs=features.crs,
        )
        stations = (
            stations.to_crs(crs)
            if crs is not None
            else stations.to_crs(stations.estimate_utm_crs())
        )
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            stations.to_file(cache, driver="GPKG")
    stations.attrs["attribution"] = OSM_ATTRIBUTION
    return stations


def osm_features(
    area,
    tags: dict,
    crs=None,
    *,
    keep: tuple[str, ...] = ("name",),
    buffer: float = 0.0,
    cache: str | os.PathLike | None = None,
    cache_folder: str | os.PathLike | None = None,
    attempts: int = 5,
) -> gpd.GeoDataFrame:
    """Download features from OpenStreetMap as points, e.g. schools, hospitals or shops.

    ``tags`` indicates the features to select, as in OSMnx, for example ``{"amenity": ["school",
    "hospital"]}`` or ``{"shop": True}``. Buildings and areas are converted into a point inside
    them. The result includes the columns of ``tags`` and ``keep``. When no feature matches the
    tags, it is empty. See ``walk_network`` for ``area``, ``buffer``, ``cache`` and ``attempts``.
    """
    if cache is not None and Path(cache).exists():
        features = gpd.read_file(cache)
    else:
        ox = _osmnx(cache_folder)
        polygon = _polygon(area, buffer, crs)
        try:
            found = _with_retries(
                ox, lambda: ox.features_from_polygon(polygon, tags=tags), attempts
            )
        except Exception as error:
            if not _nothing_found(ox, error):
                raise
            warnings.warn(
                f"no feature of OpenStreetMap matches {tags} in the area (not cached)",
                stacklevel=2,
            )
            found = gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs="EPSG:4326"))
        found = found.reset_index()
        columns = [c for c in dict.fromkeys([*tags, *keep]) if c in found.columns]
        features = gpd.GeoDataFrame(
            found[columns].astype(object).where(found[columns].notna(), None),
            geometry=found.geometry.representative_point(),
            crs=found.crs,
        )
        if crs is None:  # the local UTM zone, of the area when nothing was found in it
            located = features if len(features) else gpd.GeoSeries([polygon], crs=4326)
            crs = located.estimate_utm_crs()
        features = features.to_crs(crs)
        if cache is not None and len(features):
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            features.to_file(cache, driver="GPKG")
    features.attrs["attribution"] = OSM_ATTRIBUTION
    return features
