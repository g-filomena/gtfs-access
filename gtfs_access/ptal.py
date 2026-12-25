"""Public Transport Accessibility Level (PTAL), as computed by Transport for London.

The method follows *Assessing transport connectivity in London* (TfL, 2015), table 2.1:

1. The walk time is computed from each point to the service access points (stops) within the
   maximum walk distance of each mode, along the street network, at 4.8 km/h. The maximum
   distance is 640 m (8 minutes) for buses and trams, and 960 m (12 minutes) for rail and
   Underground services.
2. For each route, only one stop is considered. This is the nearest stop in the most frequent
   direction of the route, among the directions with a stop within reach.
3. The scheduled waiting time is ``SWT = 0.5 * 60 / frequency``, where the frequency is the
   number of services per hour in the weekday morning peak (08:15-09:15). The average waiting
   time is ``AWT = SWT + K``, where ``K`` is a reliability factor of 2 minutes for buses and 0.75
   for rail, Underground and tram.
4. The total access time is ``TAT = walk time + AWT``, and the equivalent doorstep frequency is
   ``EDF = 0.5 * 60 / TAT``.
5. The access index of a mode is its largest EDF plus half the sum of the others. The Access
   Index of the point is the sum over the modes, and its PTAL is the corresponding band in table
   2.2.

All the parameters can be modified through :class:`PTALParams`, for example to study other
cities.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import geopandas as gpd
import numpy as np
import pandas as pd

from .modes import basic_route_type
from .network import (
    _mainland,
    _snap,
    _walks,
    _with_endpoints,
    assign_nearest_node,
    network_distances,
)

PTAL_AM_PEAK: tuple[str, str] = ("08:15:00", "09:15:00")

# Upper bounds (inclusive) of the access index of each PTAL band (TfL table 2.2).
PTAL_BANDS: tuple[tuple[float, str], ...] = (
    (0.0, "0"),
    (2.5, "1a"),
    (5.0, "1b"),
    (10.0, "2"),
    (15.0, "3"),
    (20.0, "4"),
    (25.0, "5"),
    (40.0, "6a"),
    (np.inf, "6b"),
)


def _frozen(mapping: Mapping) -> MappingProxyType:
    return MappingProxyType(dict(mapping))


@dataclass(frozen=True)
class PTALParams:
    """Parameters for computing PTAL. The default values are the ones used by TfL.

    Attributes
    ----------
    walking_speed:
        The walking speed, in metres per hour (TfL: 4.8 km/h).
    max_walk:
        The maximum walk distance to a stop, in metres, for each mode. The modes that are not
        listed are ignored.
    reliability:
        The reliability factor ``K``, in minutes, added to the scheduled waiting time of each
        mode.
    modes:
        The PTAL mode of each basic GTFS route type (the extended types are converted to the
        basic ones). As in TfL's PTAL, the Docklands Light Railway is considered as Underground
        (``metro``), and the route types that are not listed (ferries, cable cars) are left out.
    """

    walking_speed: float = 4800.0
    max_walk: Mapping[str, float] = field(
        default_factory=lambda: _frozen(
            {"bus": 640.0, "tram": 640.0, "metro": 960.0, "rail": 960.0}
        )
    )
    reliability: Mapping[str, float] = field(
        default_factory=lambda: _frozen({"bus": 2.0, "tram": 0.75, "metro": 0.75, "rail": 0.75})
    )
    modes: Mapping[int, str] = field(
        default_factory=lambda: _frozen(
            {0: "tram", 1: "metro", 2: "rail", 3: "bus", 11: "bus", 12: "metro"}
        )
    )

    def __post_init__(self) -> None:
        if not self.walking_speed > 0:
            raise ValueError("walking_speed must be positive")
        missing = set(self.max_walk) - set(self.reliability)
        if missing:
            raise ValueError(f"no reliability factor for modes {sorted(missing)}")
        for name in ("max_walk", "reliability", "modes"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))

    def walk_minutes(self, distance):
        """Convert a distance, in metres, to the corresponding walk time, in minutes."""
        return distance * 60.0 / self.walking_speed


def ptal_band(access_index):
    """Return the PTAL band ("0", "1a", ..., "6b") of an access index, or of a Series of them."""
    bounds = [-np.inf] + [upper for upper, _ in PTAL_BANDS]
    labels = [label for _, label in PTAL_BANDS]
    if np.isscalar(access_index):
        return str(pd.cut([access_index], bounds, labels=labels)[0])
    return pd.cut(pd.Series(access_index), bounds, labels=labels).astype(str)


def _prepare_stops(
    stops_gdf: gpd.GeoDataFrame,
    params: PTALParams,
    exclude_route_types: Iterable[int] | None,
    exclude_routes: Iterable[str] | None,
) -> pd.DataFrame:
    required = {"stop_id", "route_id", "route_type", "freq", "geometry"}
    missing = required - set(stops_gdf.columns)
    if missing:
        raise KeyError(f"stops_gdf missing required columns: {sorted(missing)}")
    stops = stops_gdf.copy()
    stops["freq"] = pd.to_numeric(stops["freq"], errors="coerce")
    basic = stops["route_type"].map(basic_route_type)
    stops["mode"] = basic.map(lambda code: params.modes.get(code) if code is not None else None)
    keep = stops["freq"].gt(0) & stops["mode"].isin(list(params.max_walk))
    if exclude_route_types:
        keep &= ~stops["route_type"].isin({int(item) for item in exclude_route_types})
    if exclude_routes:
        keep &= ~stops["route_id"].astype(str).isin({str(item) for item in exclude_routes})
    stops = stops.loc[keep].copy()
    # A route is identified by its ID within its feed.
    stops["route"] = stops["route_id"].astype(str)
    if "feed" in stops.columns:
        stops["route"] = stops["feed"].astype(str) + ":" + stops["route"]
    if "direction_id" in stops.columns:
        stops["direction"] = stops["direction_id"].fillna("0").astype(str)
    else:
        stops["direction"] = "0"
    return stops


def compute_ptal(
    nodes_gdf: gpd.GeoDataFrame,
    edges_gdf: gpd.GeoDataFrame,
    points_gdf: gpd.GeoDataFrame,
    stops_gdf: gpd.GeoDataFrame,
    params: PTALParams | None = None,
    *,
    exclude_route_types: Iterable[int] | None = None,
    exclude_routes: Iterable[str] | None = None,
    diagnostics: bool = False,
    node_id: str = "nodeID",
    snap: str = "street",
) -> gpd.GeoDataFrame:
    """Compute the access index and the PTAL of each point (or grid cell), in total and by mode.

    Parameters
    ----------
    nodes_gdf, edges_gdf:
        The walking network, in a projected CRS, in metres. When the edges do not have
        ``u``/``v``, they are matched to the nearest nodes. Their length is obtained from the
        geometry.
    points_gdf:
        The locations for which PTAL is computed. They can be points or polygons, such as the
        cells of :func:`create_square_grid`; in the latter case, their centroids are used.
    stops_gdf:
        The stops by route, as returned by :func:`load_feeds`, with ``stop_id``, ``route_id``,
        ``route_type``, ``freq`` (services per hour, e.g. with ``time_window=PTAL_AM_PEAK``) and,
        when available, ``direction_id``.
    params:
        The parameters, as :class:`PTALParams`. By default, the ones used by TfL.
    exclude_route_types, exclude_routes:
        The route types or the IDs of the routes that should not be considered.
    diagnostics:
        When ``True``, the function also returns, for each mode, the number of routes considered
        (``n_routes_<mode>``) and the walk time to the nearest of their stops, in minutes
        (``walk_<mode>``).
    snap:
        It indicates how points and stops are connected to the network. With ``"street"``, they
        are placed on the nearest street, and the walk includes the way to the street and along
        it, to either end, as in :func:`travel_time_matrix`. The small disconnected parts of the
        network are not considered. With ``"node"``, they are connected to the nearest node in a
        straight line, as in the versions before 0.7. In London, ``"street"`` is closer to TfL's
        2015 grid: the correlation is 0.89 rather than 0.88, and the band is the same at 56% of
        the points rather than 54%.

    Returns
    -------
    geopandas.GeoDataFrame
        A copy of ``points_gdf`` with ``ai`` (access index), ``ptal`` (band), ``ai_<mode>`` for
        each mode in ``params``, ``share_<mode>`` (its share of the Access Index) and
        ``dominant_mode``.

    Notes ----- The walk distance is computed along the network, from the street nearest to the
    point to the street nearest to the stop, and includes the straight-line distances to those
    streets. The function differs from TfL's approach in two aspects. First, TfL groups the stops
    that are very close to each other into one access point. Second, TfL only considers the rail
    services that call at two or more stations in London.
    """
    params = params or PTALParams()
    if nodes_gdf.crs is None or not nodes_gdf.crs.is_projected:
        raise ValueError("the walking network must be in a projected CRS (metres)")
    stops = _prepare_stops(
        stops_gdf.to_crs(nodes_gdf.crs), params, exclude_route_types, exclude_routes
    )
    modes = list(params.max_walk)

    out = points_gdf.copy()
    if snap not in ("node", "street"):
        raise ValueError("snap must be 'node' or 'street'")
    per_origin = pd.DataFrame(columns=["origin", "mode", "ai", "n_routes", "walk"])
    if not stops.empty and snap == "street":
        edges = _with_endpoints(nodes_gdf, edges_gdf, node_id=node_id)
        streets = _mainland(nodes_gdf, edges, node_id)
        stops = stops.reset_index(drop=True)
        walks = _walks(
            nodes_gdf,
            edges,
            _snap(points_gdf, nodes_gdf, streets, node_id),
            _snap(stops, nodes_gdf, streets, node_id),
            max(params.max_walk.values()),
            node_id,
        )
        pairs = walks.rename(columns={"a": "origin", "metres": "walk_distance"}).merge(
            pd.DataFrame(stops[["route", "direction", "mode", "freq"]]),
            left_on="b",
            right_index=True,
        )
    elif not stops.empty:
        origins = gpd.GeoDataFrame(
            geometry=points_gdf.to_crs(nodes_gdf.crs).geometry.centroid.values, crs=nodes_gdf.crs
        )
        origins["origin"] = np.arange(len(origins))
        origins = assign_nearest_node(
            origins, nodes_gdf, node_id=node_id, output_column="node", distance_column="snap"
        )
        stops = assign_nearest_node(
            stops, nodes_gdf, node_id=node_id, output_column="node", distance_column="stop_snap"
        )
        reach = network_distances(
            nodes_gdf,
            edges_gdf,
            stops["node"].unique(),
            cutoff=max(params.max_walk.values()),
            targets=origins["node"].unique(),
            node_id=node_id,
            oneway=None,  # on foot: both ways
        ).rename(columns={"source": "node", "target": "origin_node"})
        pairs = reach.merge(
            pd.DataFrame(stops[["node", "stop_snap", "route", "direction", "mode", "freq"]]),
            on="node",
        ).merge(
            pd.DataFrame(origins[["origin", "node", "snap"]]).rename(
                columns={"node": "origin_node"}
            ),
            on="origin_node",
        )
        pairs["walk_distance"] = pairs["distance"] + pairs["snap"] + pairs["stop_snap"]
    if not stops.empty:
        # with no stop within reach, pairs is empty and its columns may not be numbers
        walk_distance = pairs["walk_distance"].astype(float)
        pairs = pairs.loc[walk_distance <= pairs["mode"].map(params.max_walk).astype(float)]
        if not pairs.empty:
            # Each route counts once: in its most frequent direction, from the nearest stop.
            nearest = pairs.sort_values(["walk_distance", "freq"], ascending=[True, False])
            nearest = nearest.drop_duplicates(["origin", "mode", "route", "direction"])
            routes = nearest.sort_values(["freq", "walk_distance"], ascending=[False, True])
            routes = routes.drop_duplicates(["origin", "mode", "route"]).reset_index(drop=True)
            walk = params.walk_minutes(routes["walk_distance"])
            waiting = 0.5 * 60.0 / routes["freq"] + routes["mode"].map(params.reliability)
            routes["edf"] = 0.5 * 60.0 / (walk + waiting)
            routes["walk"] = walk
            per_origin = routes.groupby(["origin", "mode"], as_index=False).agg(
                best=("edf", "max"),
                total=("edf", "sum"),
                n_routes=("route", "nunique"),
                walk=("walk", "min"),
            )
            per_origin["ai"] = per_origin["best"] + 0.5 * (per_origin["total"] - per_origin["best"])

    by_mode = per_origin.pivot_table(index="origin", columns="mode", values="ai", aggfunc="sum")
    by_mode = by_mode.reindex(index=range(len(out)), columns=modes).fillna(0.0)
    ai = by_mode.sum(axis=1)
    out["ai"] = ai.to_numpy()
    out["ptal"] = ptal_band(ai).to_numpy()
    for mode in modes:
        out[f"ai_{mode}"] = by_mode[mode].to_numpy()
    for mode in modes:
        out[f"share_{mode}"] = (by_mode[mode] / ai.replace(0.0, np.nan)).to_numpy()
    out["dominant_mode"] = by_mode.idxmax(axis=1).where(ai.gt(0)).to_numpy()

    if diagnostics:
        for column, fill in (("n_routes", 0), ("walk", np.nan)):
            table = per_origin.pivot_table(
                index="origin", columns="mode", values=column, aggfunc="first"
            )
            table = table.reindex(index=range(len(out)), columns=modes)
            for mode in modes:
                values = table[mode].fillna(fill) if fill == 0 else table[mode]
                out[f"{column}_{mode}"] = values.to_numpy()
    return out
