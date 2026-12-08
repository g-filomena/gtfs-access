"""Command line: ``gtfs-access <command>`` (or ``python -m gtfs_access <command>``)."""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd


def _feed_path(name: str, folder: str | None) -> Path:
    from .sources import SOURCES, fetch

    if name in SOURCES:
        return fetch(name, folder)
    path = Path(name)
    if not path.exists():
        raise SystemExit(f"{name}: neither a source key (gtfs-access sources) nor a file")
    return path


def _date(text: str | None) -> dt.date | None:
    return dt.date.fromisoformat(text) if text else None


def _print(frame: pd.DataFrame) -> None:
    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(frame.to_string())


def _sources(args) -> None:
    from .sources import sources_table

    _print(sources_table()[["title", "licence", "coverage"]])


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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="gtfs-access", description="Public transport accessibility from GTFS feeds."
    )
    parser.add_argument("--folder", help="data folder (default $GTFS_ACCESS_DATA or ./data)")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("sources", help="list the open data sources").set_defaults(run=_sources)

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

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
