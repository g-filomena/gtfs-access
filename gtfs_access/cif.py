"""Conversion of National Rail timetables, in the Common Interface File (CIF) format, to GTFS.

The National Rail timetable is provided by the National Rail Data Portal or by Network Rail as a
zip file that contains the full CIF extract (``.MCA``). It includes every passenger train in
Great Britain: National Rail operators, London Overground, the Elizabeth line, Merseyrail and
Heathrow Express. The function ``cif_to_gtfs`` writes the trains that run on the given dates as a
GTFS feed. The location of the stations is obtained from NaPTAN (``rail_stations_from_naptan``).

The conversion is based on the following simplifications:

- Associations (trains that divide or join) are ignored, and each portion keeps its own schedule.
- Half minutes (``H``) are dropped.
- A route corresponds to the service of an operator between two terminal stations, in both
  directions.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import os
import warnings
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# Train status (BS record): P passenger and parcels, 1 its short-term (STP) version; B and 5
# are buses.
RAIL_STATUSES = frozenset({"P", "1"})
BUS_STATUSES = frozenset({"B", "5"})
# Train categories that carry no passengers in public: unadvertised trains and empty stock.
NON_PUBLIC_CATEGORIES = frozenset({"OU", "EE", "EL", "ES"})
# Activities of an intermediate location at which passengers can get on or off.
PASSENGER_ACTIVITIES = frozenset({"T ", "D ", "U ", "R "})
# Cancellations first, then overlays and new STP schedules, then permanent schedules.
STP_PRIORITY = {"C": 0, "O": 1, "N": 1, "P": 2}

OPERATORS = {
    "AW": "Transport for Wales",
    "CC": "c2c",
    "CH": "Chiltern Railways",
    "CS": "Caledonian Sleeper",
    "EM": "East Midlands Railway",
    "ES": "Eurostar",
    "GC": "Grand Central",
    "GN": "Great Northern",
    "GR": "London North Eastern Railway",
    "GW": "Great Western Railway",
    "GX": "Gatwick Express",
    "HC": "Heathrow Connect",
    "HT": "Hull Trains",
    "HX": "Heathrow Express",
    "IL": "Island Line",
    "LD": "Lumo",
    "LE": "Greater Anglia",
    "LM": "West Midlands Trains",
    "LO": "London Overground",
    "ME": "Merseyrail",
    "NT": "Northern",
    "SE": "Southeastern",
    "SN": "Southern",
    "SR": "ScotRail",
    "SW": "South Western Railway",
    "TL": "Thameslink",
    "TP": "TransPennine Express",
    "VT": "Avanti West Coast",
    "XC": "CrossCountry",
    "XR": "Elizabeth line",
}


@dataclass
class _Schedule:
    uid: str
    start: dt.date
    end: dt.date
    days: str
    stp: str
    status: str
    category: str
    headcode: str
    atoc: str = ""
    calls: list[tuple[str, int, int]] = field(default_factory=list)

    def runs_on(self, date: dt.date) -> bool:
        return self.start <= date <= self.end and self.days[date.weekday()] == "1"


def _date(text: str) -> dt.date:
    return dt.datetime.strptime(text, "%y%m%d").date()


def _minutes(hhmm: str) -> int | None:
    hhmm = hhmm.strip()
    if len(hhmm) < 4 or not hhmm[:4].isdigit():
        return None
    return int(hhmm[:2]) * 60 + int(hhmm[2:4])


def _time(public: str, scheduled: str) -> int | None:
    """Return the public time when it is available, otherwise the working time."""
    if public.strip() and public != "0000":
        return _minutes(public)
    return _minutes(scheduled)


def _cif_lines(cif: str | os.PathLike) -> Iterator[str]:
    path = Path(cif)
    if zipfile.is_zipfile(path):
        archive = zipfile.ZipFile(path)
        names = [n for n in archive.namelist() if n.upper().endswith((".MCA", ".CIF"))]
        if not names:
            raise ValueError(f"no .MCA or .CIF file in {path}")
        with archive.open(names[0]) as raw:
            yield from io.TextIOWrapper(raw, encoding="latin-1", newline="")
    else:
        with open(path, encoding="latin-1", newline="") as handle:
            yield from handle


def read_cif(cif: str | os.PathLike, dates: Iterable[dt.date], *, include_buses: bool = False):
    """Read the schedules of a CIF timetable that may run on ``dates``, and the TIPLOC names."""
    dates = sorted(set(dates))
    first, last = dates[0], dates[-1]
    statuses = RAIL_STATUSES | (BUS_STATUSES if include_buses else frozenset())
    schedules: list[_Schedule] = []
    names: dict[str, str] = {}
    current: _Schedule | None = None
    for line in _cif_lines(cif):
        record = line[:2]
        if record == "TI":
            names[line[2:9].strip()] = line[18:44].strip().title()
        elif record == "BS":
            current = None
            if line[2] == "D":
                continue
            start, end = _date(line[9:15]), _date(line[15:21])
            if end < first or start > last:
                continue
            stp = line[79]
            status, category = line[29], line[30:32]
            if stp != "C" and (status not in statuses or category in NON_PUBLIC_CATEGORIES):
                continue
            current = _Schedule(
                uid=line[3:9],
                start=start,
                end=end,
                days=line[21:28],
                stp=stp,
                status=status,
                category=category,
                headcode=line[32:36].strip(),
            )
            schedules.append(current)
        elif current is None:
            continue
        elif record == "BX":
            current.atoc = line[11:13].strip()
        elif record == "LO":
            minute = _time(line[15:19], line[10:14])
            if minute is not None:
                current.calls.append((line[2:9].strip(), minute, minute))
        elif record == "LI":
            activities = {line[42 + i : 44 + i] for i in range(0, 12, 2)}
            if activities & PASSENGER_ACTIVITIES:
                arrival = _time(line[25:29], line[10:14])
                departure = _time(line[29:33], line[15:19])
                if arrival is None:
                    arrival = departure
                if departure is None:
                    departure = arrival
                if arrival is not None:
                    current.calls.append((line[2:9].strip(), arrival, departure))
        elif record == "LT":
            minute = _time(line[15:19], line[10:14])
            if minute is not None:
                current.calls.append((line[2:9].strip(), minute, minute))
            current = None
    return schedules, names


def _running(schedules: list[_Schedule], dates: list[dt.date]) -> dict[int, list[dt.date]]:
    """Return the dates on which each schedule (by position) runs, after applying the STP rules."""
    by_uid: dict[str, list[int]] = defaultdict(list)
    for index, schedule in enumerate(schedules):
        by_uid[schedule.uid].append(index)
    runs: dict[int, list[dt.date]] = defaultdict(list)
    for indices in by_uid.values():
        for date in dates:
            valid = [i for i in indices if schedules[i].runs_on(date)]
            if not valid:
                continue
            chosen = min(
                valid,
                key=lambda i: (
                    STP_PRIORITY.get(schedules[i].stp, 3),
                    -schedules[i].start.toordinal(),
                ),
            )
            if schedules[chosen].stp != "C":
                runs[chosen].append(date)
    return runs


def rail_stations_from_naptan(naptan: str | os.PathLike) -> pd.DataFrame:
    """Read the rail stations from the CSV of the NaPTAN stops (``fetch("naptan")``).

    Returns a DataFrame with ``tiploc``, ``stop_name``, ``stop_lat`` and ``stop_lon``.
    """
    stops = pd.read_csv(
        naptan,
        usecols=["ATCOCode", "CommonName", "Latitude", "Longitude", "StopType", "Status"],
        dtype=str,
        low_memory=False,
    )
    rail = stops.loc[
        stops["StopType"].eq("RLY")
        & stops["ATCOCode"].str.startswith("9100")
        & stops["Status"].ne("inactive")
    ]
    stations = pd.DataFrame(
        {
            "tiploc": rail["ATCOCode"].str[4:],
            "stop_name": rail["CommonName"].str.replace(r"\s+Rail Station$", "", regex=True),
            "stop_lat": pd.to_numeric(rail["Latitude"]),
            "stop_lon": pd.to_numeric(rail["Longitude"]),
        }
    )
    return stations.dropna(subset=["stop_lat", "stop_lon"]).drop_duplicates("tiploc")


def _clock(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}:00"


def cif_to_gtfs(
    cif: str | os.PathLike,
    out: str | os.PathLike,
    dates: dt.date | Iterable[dt.date],
    *,
    stations: pd.DataFrame | str | os.PathLike,
    include_buses: bool = False,
) -> Path:
    """Convert the passenger trains of a CIF timetable that run on ``dates`` into a GTFS zip file.

    This function is experimental and was only tested on synthetic timetables. When a Transitland
    API key is available, it is preferable to use the National Rail GTFS from Transitland
    (``fetch("uk_rail")``), which was tested.

    Parameters
    ----------
    cif
        The timetable: the zip file provided by the National Rail Data Portal or by Network Rail,
        or the ``.MCA`` / ``.CIF`` file that it contains.
    out
        The GTFS zip file to write.
    dates
        The service dates to include. Each trip is assigned to the dates on which its schedule
        runs, after considering short-term cancellations and overlays (``calendar_dates.txt``).
    stations
        The stations, with ``tiploc``, ``stop_name``, ``stop_lat`` and ``stop_lon``, or the path
        of the CSV of the NaPTAN stops. The calls at any other location are dropped.
    include_buses
        When ``True``, the rail replacement buses and the connecting buses of the timetable are
        included (route type 3).

    Returns
    -------
    Path
        The path of the file (``out``).
    """
    dates = [dates] if isinstance(dates, dt.date) else sorted(set(dates))
    if not isinstance(stations, pd.DataFrame):
        stations = rail_stations_from_naptan(stations)
    known = stations.set_index("tiploc")
    schedules, names = read_cif(cif, dates, include_buses=include_buses)
    runs = _running(schedules, dates)

    trips, stop_times, calendar, routes, used = [], [], [], {}, set()
    unplaced: set[str] = set()
    for index, run_dates in runs.items():
        schedule = schedules[index]
        calls = []
        for tiploc, arrival, departure in schedule.calls:
            if tiploc in known.index:
                calls.append((tiploc, arrival, departure))
            else:
                unplaced.add(tiploc)
        if len(calls) < 2:
            continue
        origin, destination = calls[0][0], calls[-1][0]
        ends = tuple(sorted((origin, destination)))
        route_id = f"{schedule.atoc or 'ZZ'}_{ends[0]}_{ends[1]}"
        if route_id not in routes:
            first, second = (known.loc[t, "stop_name"] for t in ends)
            routes[route_id] = {
                "route_id": route_id,
                "agency_id": schedule.atoc or "ZZ",
                "route_short_name": "",
                "route_long_name": f"{first} - {second}",
                "route_type": 3 if schedule.status in BUS_STATUSES else 2,
            }
        service_id = f"{schedule.uid}_{schedule.start:%Y%m%d}_{schedule.stp}"
        trip_id = service_id
        trips.append(
            {
                "route_id": route_id,
                "service_id": service_id,
                "trip_id": trip_id,
                "trip_headsign": known.loc[destination, "stop_name"],
                "trip_short_name": schedule.headcode,
                "direction_id": 0 if origin == ends[0] else 1,
            }
        )
        calendar.extend(
            {"service_id": service_id, "date": f"{date:%Y%m%d}", "exception_type": 1}
            for date in run_dates
        )
        offset, previous = 0, -1
        for sequence, (tiploc, arrival, departure) in enumerate(calls, start=1):
            arrival += offset
            if arrival < previous:  # past midnight
                offset += 1440
                arrival += 1440
            departure += offset
            if departure < arrival:
                offset += 1440
                departure += 1440
            previous = departure
            stop_times.append(
                {
                    "trip_id": trip_id,
                    "arrival_time": _clock(arrival),
                    "departure_time": _clock(departure),
                    "stop_id": tiploc,
                    "stop_sequence": sequence,
                }
            )
            used.add(tiploc)
    if unplaced:
        warnings.warn(
            f"{len(unplaced)} timetable locations are not among the stations and were dropped",
            stacklevel=2,
        )

    agencies = sorted({route["agency_id"] for route in routes.values()})
    tables = {
        "agency.txt": [
            {
                "agency_id": code,
                "agency_name": OPERATORS.get(code, code),
                "agency_url": "https://www.nationalrail.co.uk/",
                "agency_timezone": "Europe/London",
            }
            for code in agencies
        ],
        "stops.txt": [
            {
                "stop_id": tiploc,
                "stop_name": known.loc[tiploc, "stop_name"] or names.get(tiploc, tiploc),
                "stop_lat": known.loc[tiploc, "stop_lat"],
                "stop_lon": known.loc[tiploc, "stop_lon"],
            }
            for tiploc in sorted(used)
        ],
        "routes.txt": list(routes.values()),
        "trips.txt": trips,
        "stop_times.txt": stop_times,
        "calendar_dates.txt": calendar,
        "feed_info.txt": [
            {
                "feed_publisher_name": "National Rail timetable (Rail Delivery Group), converted by gtfs-access",
                "feed_publisher_url": "https://opendata.nationalrail.co.uk/",
                "feed_lang": "en",
                "feed_start_date": f"{dates[0]:%Y%m%d}",
                "feed_end_date": f"{dates[-1]:%Y%m%d}",
            }
        ],
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, rows in tables.items():
            buffer = io.StringIO()
            if rows:
                writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            archive.writestr(name, buffer.getvalue())
    return out
