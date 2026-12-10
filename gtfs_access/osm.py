"""Walking networks and boundaries from OpenStreetMap, through OSMnx (``pip install gtfs-access[osm]``).

OpenStreetMap data is © OpenStreetMap contributors, under the Open Database License 1.0:
maps and results made from it must credit them (``OSM_ATTRIBUTION``).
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
    """OSMnx found no feature in the answer (not: the server answered with no data)."""
    empty = getattr(getattr(ox, "_errors", None), "InsufficientResponseError", None)
    return empty is not None and isinstance(error, empty) and str(error).startswith("No matching")


def _with_retries(ox, request, attempts: int, wait: float = 30.0):
    """Run an Overpass request, moving to the next server and waiting longer after each failure.

    An answer with no matching feature is asked once more, of the next server and at once: a
    server that ran out of time also answers with none (and a remark in the log).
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
    """The boundary of a place from OpenStreetMap's Nominatim, e.g. ``"Milano, Italia"``.

    With a list of places, one row each: ``union_all()`` gives the area they cover.
    """
    ox = _osmnx(cache_folder)
    boundary = ox.geocode_to_gdf(place)
    boundary.attrs["attribution"] = OSM_ATTRIBUTION
    return boundary.to_crs(crs) if crs is not None else boundary


def _polygon(area, buffer: float, crs) -> BaseGeometry:
    """``area`` as one polygon in EPSG:4326, grown by ``buffer`` metres."""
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
    """The OpenStreetMap walking network of an area, as nodes and edges for this package.

    Parameters
    ----------
    area
        A place name for Nominatim (``"Milano, Italia"``), a GeoDataFrame or GeoSeries, or a
        Shapely geometry in EPSG:4326. Leave it out to use ``point`` and ``dist``.
    crs
        Projected CRS of the result; by default the local UTM zone.
    point, dist
        Latitude and longitude of a centre, and the distance in metres around it.
    buffer
        Metres added around ``area``, so that streets just outside it count.
    network_type
        OSMnx network type: ``"walk"`` by default.
    retain_all
        Keep every part of the network, not only the largest connected one. A city split by
        water can have parts that walking does not join (the Wirral and Liverpool, across
        the Mersey), and their residents still reach their own stops.
    cache
        A GeoPackage: read the network from it if it exists, otherwise write it there.
    cache_folder
        Where OSMnx keeps its HTTP cache; by default ``osm_cache`` in ``data_dir()``.
    attempts
        Tries before giving up when the Overpass servers are busy, with a longer wait each
        time and the next server in ``OVERPASS_URLS``.

    Returns
    -------
    nodes, edges
        Undirected network: nodes with ``nodeID``; edges with ``u``, ``v``, ``key``,
        ``length`` (metres), ``highway``, ``name`` and ``wheelchair`` (where tagged; see
        :func:`step_free`). Both carry the OpenStreetMap attribution in
        ``.attrs["attribution"]``. Where OSMnx merges ways with different tags into one
        edge, their values are joined by ``;``.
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
    """OSMnx keeps a list where simplified edges merge ways with different tags."""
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
    """Railway stations and halts (``railway=station|halt``) of an area, as points.

    ``area``, ``buffer``, ``cache`` and ``attempts`` work as in ``walk_network``. The result
    keeps the tags that tell the services apart: ``train``, ``subway``, ``light_rail``,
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
    """Features of OpenStreetMap as points: destinations for accessibility measures.

    ``tags`` select them as in OSMnx, e.g. ``{"amenity": ["school", "hospital"]}`` or
    ``{"shop": True}``. Buildings and areas become a point inside them. The result keeps
    the columns of ``tags`` and ``keep``. ``area``, ``buffer``, ``cache`` and
    ``attempts`` work as in ``walk_network``. When nothing matches, the result is empty.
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
