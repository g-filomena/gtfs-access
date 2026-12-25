"""Command line interface: ``gtfs-access <command>`` or ``python -m gtfs_access <command>``."""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd


def _feed_path(name: str, folder: str | None) -> Path:
    from .sources import SOURCES, fetch

    path = Path(name)
    # a file may be named as a feed id: fetch itself writes mdb-1055.zip
    if name in SOURCES or (name.startswith(("mdb-", "f-")) and not path.exists()):
        return fetch(name, folder)
    if not path.exists():
        raise SystemExit(
            f"{name}: neither a source key (gtfs-access sources), a feed id (gtfs-access feeds) "
            "nor a file"
        )
    return path


def _date(text: str | None) -> dt.date | None:
    return dt.date.fromisoformat(text) if text else None


def _print(frame: pd.DataFrame) -> None:
    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(frame.to_string())


def _sources(args) -> None:
    from .sources import sources_table

    _print(sources_table()[["title", "licence", "coverage"]])


def _feeds(args) -> None:
    from .sources import find_feeds

    if args.place:
        from .osm import osm_boundary

        where = {"area": osm_boundary(args.place)}
    elif args.point:
        where = {"point": _point(args.point)}
    elif args.bbox:
        where = {"bbox": tuple(args.bbox)}
    else:
        raise SystemExit("give --place, --point or --bbox")
    found = find_feeds(**where, country=args.country, catalog=args.catalog, folder=args.folder)
    found["provider"] = found["provider"].astype(str).str.slice(0, 50)
    if args.catalog == "transitland":
        columns = ["feed", "provider", "licence", "fetched"]
    else:
        columns = ["feed", "provider", "municipality", "country", "status", "official"]
    _print(found[columns])


def _fetch(args) -> None:
    for key in args.keys:
        print(_feed_path(key, args.folder))


def _validate(args) -> None:
    from .checks import validate_feed

    table = validate_feed(_feed_path(args.feed, args.folder))
    if table.empty:
        print("No problems found.")
    else:
        _print(table)
    if args.strict and table["severity"].eq("error").any():
        raise SystemExit(1)


def _profile(args) -> None:
    from .supply import service_profile, service_span

    path = _feed_path(args.feed, args.folder)
    if args.span:
        _print(service_span(path, _date(args.date)))
    else:
        _print(service_profile(path, _date(args.date), bin_minutes=args.bin, by=args.by))


def _ptal(args) -> None:
    from .grid import create_square_grid
    from .gtfs import common_service_date, load_feeds
    from .osm import osm_boundary, walk_network
    from .ptal import compute_ptal

    boundary = osm_boundary(args.place)
    crs = args.crs or boundary.estimate_utm_crs()
    boundary = boundary.to_crs(crs)
    feeds = [_feed_path(name, args.folder) for name in args.feeds]
    date = _date(args.date) or common_service_date(feeds, "wednesday")
    print(f"Service date {date}, window {args.window[0]}-{args.window[1]}", file=sys.stderr)
    nodes, edges = walk_network(boundary, crs, buffer=args.buffer)
    _, stops = load_feeds(
        feeds, crs=crs, time_window=tuple(args.window), date=date, use_shapes=False
    )
    grid = create_square_grid(nodes, side_length=args.cell, study_area=boundary.union_all())
    ptal = compute_ptal(nodes, edges, grid, stops)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ptal.to_file(out, layer="ptal", driver="GPKG")
    print(ptal["ptal"].value_counts().sort_index().to_string(), file=sys.stderr)
    if args.map:
        from .plot import plot_ptal_surface
        from .sources import OSM_ATTRIBUTION

        fig, _ = plot_ptal_surface(ptal, boundary=boundary, attribution=OSM_ATTRIBUTION)
        fig.savefig(args.map, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(out)


def _point(lat_lon) -> tuple[float, float]:
    lat, lon = (float(value) for value in lat_lon)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise SystemExit(f"{lat} {lon}: give latitude then longitude, in degrees")
    return lat, lon


def _projected(points: list[tuple[float, float]], crs):
    """Project the points (lat, lon) to ``crs`` (by default, the local UTM zone); return both."""
    import geopandas as gpd
    from shapely.geometry import Point

    located = gpd.GeoSeries([Point(lon, lat) for lat, lon in points], crs="EPSG:4326")
    crs = crs or located.estimate_utm_crs()
    return located.to_crs(crs), crs


def _timetable(args, feeds, nodes, edges, extra: float):
    """Prepare the timetable from the departure time to ``extra`` minutes after the window."""
    from .gtfs import common_service_date, minutes_to_gtfs_time
    from .timetable import _minutes, prepare_timetable

    date = _date(args.date) or common_service_date(feeds, "wednesday")
    start = _minutes(args.departure)
    end = start + getattr(args, "window", 0.0) + extra
    print(
        f"Service date {date}, trips from {args.departure} to {minutes_to_gtfs_time(end)}",
        file=sys.stderr,
    )
    return prepare_timetable(
        feeds,
        nodes,
        edges,
        date=date,
        start=args.departure,
        end=minutes_to_gtfs_time(end),
        wheelchair=args.wheelchair,
    )


def _destinations(args, area, crs):
    import geopandas as gpd

    if args.osm:
        from .osm import osm_features

        tags: dict = {}
        for tag in args.osm:  # key=value, or key alone for any value
            key, _, value = tag.partition("=")
            if not value:
                tags[key] = True
            elif tags.get(key) is not True:
                tags[key] = [*tags.get(key, []), value]
        return osm_features(area, tags, crs)
    path = Path(args.destinations)
    if path.suffix.lower() == ".csv":
        table = pd.read_csv(path)
        if not {"lat", "lon"} <= set(table.columns):
            raise SystemExit(f"{path}: a CSV of destinations needs lat and lon columns")
        points = gpd.points_from_xy(table["lon"], table["lat"], crs="EPSG:4326")
        return gpd.GeoDataFrame(table, geometry=points).to_crs(crs)
    return gpd.read_file(path).to_crs(crs)


def _access(args) -> None:
    from .accessibility import cumulative_opportunities, gravity_accessibility, nearest_opportunity
    from .grid import create_square_grid
    from .osm import osm_boundary, walk_network
    from .timetable import timetable_travel_time_matrix

    if bool(args.osm) == bool(args.destinations):
        raise SystemExit("give --destinations or --osm")
    args.thresholds = sorted(args.thresholds)
    if args.max_time is None:
        args.max_time = args.thresholds[-1]
    elif args.thresholds[-1] > args.max_time:
        raise SystemExit(
            f"--thresholds go to {args.thresholds[-1]:g} minutes, past --max-time "
            f"{args.max_time:g}: the travel times stop there"
        )
    boundary = osm_boundary(args.place)
    crs = args.crs or boundary.estimate_utm_crs()
    boundary = boundary.to_crs(crs)
    feeds = [_feed_path(name, args.folder) for name in args.feeds]
    nodes, edges = walk_network(boundary, crs, buffer=args.buffer)
    destinations = _destinations(args, boundary, crs).reset_index(drop=True)
    if args.opportunities and args.opportunities not in destinations.columns:
        raise SystemExit(f"the destinations have no column {args.opportunities!r}")
    print(f"{len(destinations)} destinations", file=sys.stderr)
    cells = create_square_grid(nodes, side_length=args.cell, study_area=boundary.union_all())
    timetable = _timetable(args, feeds, nodes, edges, args.max_time)
    matrix = timetable_travel_time_matrix(
        timetable,
        None,
        None,
        cells,
        destinations,
        departure=args.departure,
        window=args.window,
        step=args.step,
        max_time=args.max_time,
        n_jobs=args.n_jobs,
    )
    counts = {"destinations": destinations, "opportunities": args.opportunities, "origins": cells}
    result = (
        cells.join(cumulative_opportunities(matrix, thresholds=args.thresholds, **counts))
        .join(gravity_accessibility(matrix, half_life=args.half_life, **counts))
        .join(nearest_opportunity(matrix, **counts))
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_file(out, layer="access", driver="GPKG")
    if args.matrix:
        matrix.to_csv(args.matrix, index=False)
    _print(result.drop(columns="geometry").describe().round(2))
    if args.map:
        from .plot import plot_surface
        from .sources import OSM_ATTRIBUTION

        column = f"within_{args.thresholds[-1]:g}"
        top = max(float(result[column].max()), 1.0)
        levels = sorted({round(top * share, 6) for share in (0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1)})
        fig, _ = plot_surface(
            result,
            column,
            levels,
            boundary=boundary,
            cmap="viridis",
            label=column,
            attribution=OSM_ATTRIBUTION,
        )
        fig.savefig(args.map, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(out)


def _isochrone(args) -> None:
    from .osm import walk_network
    from .timetable import timetable_isochrone_grid

    origin, crs = _projected([_point(args.origin)], args.crs)
    feeds = [_feed_path(name, args.folder) for name in args.feeds]
    nodes, edges = walk_network(point=_point(args.origin), dist=args.radius, crs=crs)
    timetable = _timetable(args, feeds, nodes, edges, args.max_time)
    grid = timetable_isochrone_grid(
        timetable,
        origin,
        side_length=args.cell,
        departure=args.departure,
        window=args.window,
        step=args.step,
        max_time=args.max_time,
        n_jobs=args.n_jobs,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.to_file(out, layer="isochrone", driver="GPKG")
    print(grid["time"].describe().round(1).to_string(), file=sys.stderr)
    if args.map:
        from .plot import plot_isochrones
        from .sources import OSM_ATTRIBUTION

        fig, _ = plot_isochrones(grid, attribution=OSM_ATTRIBUTION)
        fig.savefig(args.map, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(out)


def _itinerary(args) -> None:
    import geopandas as gpd

    from .osm import walk_network
    from .timetable import timetable_itinerary

    ends, crs = _projected([_point(args.origin), _point(args.destination)], args.crs)
    distance = ends.iloc[0].distance(ends.iloc[1])
    centre = gpd.GeoSeries([ends.union_all().centroid], crs=crs).to_crs("EPSG:4326").iloc[0]
    feeds = [_feed_path(name, args.folder) for name in args.feeds]
    nodes, edges = walk_network(
        point=(centre.y, centre.x), dist=distance / 2 + args.margin, crs=crs
    )
    args.window = 0.0
    timetable = _timetable(args, feeds, nodes, edges, args.max_time)
    legs = timetable_itinerary(
        timetable, ends.iloc[0], ends.iloc[1], args.departure, max_time=args.max_time
    )
    if legs.empty:
        print(f"No journey within {args.max_time:g} minutes.")
    else:
        _print(legs.round(1))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="gtfs-access", description="Public transport accessibility from GTFS feeds."
    )
    parser.add_argument("--folder", help="data folder (default $GTFS_ACCESS_DATA or ./data)")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("sources", help="list the open data sources").set_defaults(run=_sources)

    feeds = commands.add_parser("feeds", help="GTFS feeds that cover a place (Mobility Database)")
    feeds.add_argument("--place", help='a place for OpenStreetMap, e.g. "Grenoble, France"')
    feeds.add_argument("--point", nargs=2, type=float, metavar=("LAT", "LON"))
    feeds.add_argument("--bbox", nargs=4, type=float, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    feeds.add_argument("--country", help="ISO code of a country, e.g. FR")
    feeds.add_argument(
        "--catalog",
        choices=["mobility_database", "transitland"],
        default="mobility_database",
        help="transitland needs TRANSITLAND_API_KEY",
    )
    feeds.set_defaults(run=_feeds)

    fetch = commands.add_parser("fetch", help="download sources, once")
    fetch.add_argument("keys", nargs="+")
    fetch.set_defaults(run=_fetch)

    validate = commands.add_parser("validate", help="check a feed for problems")
    validate.add_argument("feed", help="a GTFS zip or folder, or a source key")
    validate.add_argument("--strict", action="store_true", help="exit with 1 on errors")
    validate.set_defaults(run=_validate)

    profile = commands.add_parser("profile", help="trips through the day, or the span by route")
    profile.add_argument("feed")
    profile.add_argument("--date", help="YYYY-MM-DD (default: the busiest Wednesday)")
    profile.add_argument("--bin", type=int, default=60, help="minutes per bin")
    profile.add_argument("--by", default="mode", help="mode, route_id or route_short_name")
    profile.add_argument("--span", action="store_true", help="first and last trip by route")
    profile.set_defaults(run=_profile)

    ptal = commands.add_parser("ptal", help="PTAL of a place, from OpenStreetMap and GTFS")
    ptal.add_argument("--place", required=True, help='e.g. "Milano, Lombardia, Italia"')
    ptal.add_argument("--feeds", nargs="+", required=True, help="source keys or GTFS paths")
    ptal.add_argument("--out", required=True, help="GeoPackage to write")
    ptal.add_argument("--map", help="PNG of the PTAL surface")
    ptal.add_argument("--crs", help="projected CRS (default: the local UTM zone)")
    ptal.add_argument("--date", help="YYYY-MM-DD (default: a Wednesday all feeds run)")
    ptal.add_argument(
        "--window", nargs=2, default=("08:15:00", "09:15:00"), metavar=("START", "END")
    )
    ptal.add_argument("--cell", type=float, default=100.0, help="grid cell side, metres")
    ptal.add_argument("--buffer", type=float, default=1000.0, help="metres of streets outside")
    ptal.set_defaults(run=_ptal)

    def timetable_options(command, window: bool = True) -> None:
        command.add_argument("--feeds", nargs="+", required=True, help="source keys or GTFS paths")
        command.add_argument("--date", help="YYYY-MM-DD (default: a Wednesday all feeds run)")
        command.add_argument("--departure", default="08:00:00", help="HH:MM:SS")
        if window:
            command.add_argument("--window", type=float, default=60.0, help="minutes of departures")
            command.add_argument("--step", type=float, default=5.0, help="minutes between them")
            command.add_argument("--n-jobs", type=int, default=1, help="threads")
        command.add_argument(
            "--max-time",
            type=float,
            default=None if command is access else 45.0,
            help="minutes (access: the widest of --thresholds)" if command is access else "minutes",
        )
        command.add_argument("--wheelchair", action="store_true", help="step-free journeys")
        command.add_argument("--crs", help="projected CRS (default: the local UTM zone)")

    access = commands.add_parser(
        "access", help="opportunities within reach of a place, on the timetable"
    )
    access.add_argument("--place", required=True, help='e.g. "Liverpool, UK"')
    access.add_argument("--destinations", help="a GeoPackage, GeoJSON, or CSV with lat, lon")
    access.add_argument("--osm", nargs="+", help="OpenStreetMap tags instead: amenity=school")
    access.add_argument("--opportunities", help="a column of counts (jobs) at each destination")
    access.add_argument("--out", required=True, help="GeoPackage of the cells to write")
    access.add_argument("--matrix", help="CSV of the travel times to write")
    access.add_argument("--map", help="PNG of the widest threshold")
    access.add_argument("--cell", type=float, default=250.0, help="grid cell side, metres")
    access.add_argument("--buffer", type=float, default=2000.0, help="metres of streets outside")
    access.add_argument("--thresholds", type=float, nargs="+", default=(15.0, 30.0, 45.0))
    access.add_argument("--half-life", type=float, default=15.0, help="minutes, for gravity")
    timetable_options(access)
    access.set_defaults(run=_access)

    isochrone = commands.add_parser("isochrone", help="travel times from a point, on the timetable")
    isochrone.add_argument("--from", dest="origin", nargs=2, required=True, metavar=("LAT", "LON"))
    isochrone.add_argument("--radius", type=float, default=8000.0, help="metres of streets")
    isochrone.add_argument("--cell", type=float, default=100.0, help="grid cell side, metres")
    isochrone.add_argument("--out", required=True, help="GeoPackage to write")
    isochrone.add_argument("--map", help="PNG of the isochrones")
    timetable_options(isochrone)
    isochrone.set_defaults(run=_isochrone)

    itinerary = commands.add_parser("itinerary", help="the fastest journey, leg by leg")
    itinerary.add_argument("--from", dest="origin", nargs=2, required=True, metavar=("LAT", "LON"))
    itinerary.add_argument(
        "--to", dest="destination", nargs=2, required=True, metavar=("LAT", "LON")
    )
    itinerary.add_argument("--margin", type=float, default=2000.0, help="metres of streets around")
    timetable_options(itinerary, window=False)
    itinerary.set_defaults(run=_itinerary)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
