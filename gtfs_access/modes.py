"""GTFS route types and the corresponding transport modes."""

from __future__ import annotations

ROUTE_TYPE_MODES: dict[int, str] = {
    0: "tram",
    1: "metro",
    2: "rail",
    3: "bus",
    4: "ferry",
    5: "cable_tram",
    6: "aerial_lift",
    7: "funicular",
    11: "trolleybus",
    12: "monorail",
}

# Extended (Hierarchical Vehicle Type) route types, as half-open ranges of codes.
EXTENDED_ROUTE_TYPE_RANGES: tuple[tuple[int, int, int], ...] = (
    (100, 200, 2),  # railway services
    (200, 300, 3),  # coach services
    (400, 500, 1),  # urban railway (metro, underground)
    (700, 800, 3),  # bus services
    (800, 900, 11),  # trolleybus
    (900, 1000, 0),  # tram services
    (1000, 1100, 4),  # water transport
    (1300, 1400, 6),  # aerial lift
    (1400, 1500, 7),  # funicular
)


def basic_route_type(route_type) -> int | None:
    """Return the basic code (0-12) of a GTFS ``route_type``, basic or extended (e.g. 700, 900).

    The function returns ``None`` when the code is neither basic nor within a known extended
    range.
    """
    try:
        code = int(route_type)
    except (TypeError, ValueError):
        return None
    if code in ROUTE_TYPE_MODES:
        return code
    for low, high, basic in EXTENDED_ROUTE_TYPE_RANGES:
        if low <= code < high:
            return basic
    return None


def route_type_to_mode(route_type) -> str:
    """Return the mode of a GTFS ``route_type``, basic or extended (``route_<code>`` if unknown)."""
    basic = basic_route_type(route_type)
    if basic is None:
        return f"route_{route_type}"
    return ROUTE_TYPE_MODES[basic]
