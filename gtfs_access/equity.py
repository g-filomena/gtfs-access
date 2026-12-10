"""How evenly accessibility is shared: summaries by zone, Lorenz curves, Gini and Palma.

Grid values (PTAL, opportunities reachable) say little about people until they are
weighted by who lives in each cell. These functions take optional weights, such as the
population of each cell or zone.
"""

from __future__ import annotations

from collections.abc import Sequence

import geopandas as gpd
import numpy as np
import pandas as pd


def _clean(values, weights) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    weights = np.ones_like(values) if weights is None else np.asarray(weights, dtype=float)
    if values.shape != weights.shape:
        raise ValueError("values and weights must have the same length")
    keep = ~np.isnan(values) & ~np.isnan(weights) & (weights > 0)
    if (values[keep] < 0).any():
        raise ValueError("values must not be negative")
    return values[keep], weights[keep]


def lorenz_curve(values, weights=None) -> pd.DataFrame:
    """The Lorenz curve of ``values`` among the population ``weights`` (1 each by default).

    Returns
    -------
    pandas.DataFrame
        ``population`` (cumulative share of the weights, from the least served) and
        ``value`` (cumulative share of the total value), from (0, 0) to (1, 1).
    """
    values, weights = _clean(values, weights)
    if not len(values) or (values * weights).sum() == 0:
        raise ValueError("no positive values to share")
    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    population = np.concatenate([[0.0], np.cumsum(weights) / weights.sum()])
    share = np.concatenate([[0.0], np.cumsum(values * weights) / (values * weights).sum()])
    return pd.DataFrame({"population": population, "value": share})


def gini(values, weights=None) -> float:
    """Gini coefficient of ``values`` among the population ``weights``: 0 when everyone has
    the same, towards 1 when a few have everything."""
    curve = lorenz_curve(values, weights)
    x, y = curve["population"].to_numpy(), curve["value"].to_numpy()
    area = np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2)
    return float(1 - 2 * area)


def palma_ratio(values, weights=None, *, rank_by=None) -> float:
    """Mean of ``values`` in the top 10% of the population over the mean in the bottom 40%.

    As in transport equity studies (Pereira et al., 2019), the population is ranked by
    ``rank_by`` (e.g. income) when given, otherwise by the values themselves. A ratio of
    1 means the two groups are served alike.
    """
    values = np.asarray(values, dtype=float)
    rank = values if rank_by is None else np.asarray(rank_by, dtype=float)
    weights = np.ones_like(values) if weights is None else np.asarray(weights, dtype=float)
    keep = ~np.isnan(values) & ~np.isnan(rank) & ~np.isnan(weights) & (weights > 0)
    values, rank, weights = values[keep], rank[keep], weights[keep]
    order = np.argsort(rank, kind="stable")
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights) / weights.sum()
    previous = np.concatenate([[0.0], cumulative[:-1]])

    def group_mean(low: float, high: float) -> float:
        # the weight of each person inside [low, high] of the population
        share = np.clip(np.minimum(cumulative, high) - np.maximum(previous, low), 0, None)
        share = share / np.where(cumulative > previous, cumulative - previous, 1) * weights
        return float((values * share).sum() / share.sum())

    bottom = group_mean(0.0, 0.4)
    return float(group_mean(0.9, 1.0) / bottom) if bottom > 0 else np.inf


def zonal_summary(
    grid: gpd.GeoDataFrame,
    zones: gpd.GeoDataFrame,
    columns: str | Sequence[str],
    *,
    weights: str | None = None,
    zone_id: str | None = None,
) -> pd.DataFrame:
    """Mean of grid values over each zone (wards, census areas, neighbourhoods).

    Each cell counts with the share of its area inside the zone, times its ``weights``
    column (e.g. its population) if given; points count whole in the zone that contains
    them. Returns one row per zone (by ``zone_id`` or the index of ``zones``), with the
    weighted mean of each column and ``weight``, the total weight in the zone.
    """
    columns = [columns] if isinstance(columns, str) else list(columns)
    zones = zones.to_crs(grid.crs)
    labels = zones[zone_id] if zone_id is not None else pd.Series(zones.index, index=zones.index)
    zones = gpd.GeoDataFrame(
        {"_zone": labels.to_numpy()}, geometry=zones.geometry.values, crs=grid.crs
    )
    cells = grid[[*columns, *([weights] if weights else []), "geometry"]].copy()
    cells["_cell_area"] = cells.geometry.area
    if (cells["_cell_area"] > 0).all():
        pieces = gpd.overlay(cells, zones, how="intersection", keep_geom_type=True)
        share = pieces.geometry.area / pieces["_cell_area"]
    else:
        pieces = gpd.sjoin(cells, zones, how="inner", predicate="within")
        share = pd.Series(1.0, index=pieces.index)
    weight = share * (pd.to_numeric(pieces[weights], errors="coerce").fillna(0) if weights else 1.0)
    if not weights and (cells["_cell_area"] > 0).all():
        weight = pieces.geometry.area  # an area-weighted mean
    pieces = pd.DataFrame(pieces[["_zone", *columns]]).assign(_w=weight.to_numpy())
    out = {}
    for column in columns:
        values = pd.to_numeric(pieces[column], errors="coerce")
        valid = values.notna()
        weighted = (values * pieces["_w"]).where(valid, 0.0).groupby(pieces["_zone"]).sum()
        total = pieces["_w"].where(valid, 0.0).groupby(pieces["_zone"]).sum()
        out[column] = weighted / total.replace(0, np.nan)
    result = pd.DataFrame(out)
    result["weight"] = pieces.groupby("_zone")["_w"].sum()
    result.index.name = zone_id or "zone"
    return result


def areal_interpolation(
    source: gpd.GeoDataFrame,
    target: gpd.GeoDataFrame,
    columns: str | Sequence[str] = "population",
) -> pd.DataFrame:
    """Counts of ``source`` areas moved to ``target`` cells, in proportion to their overlap.

    Each source area gives a cell the share of its count that the cell covers of its area:
    people are taken as spread evenly within each area. That is closest to the truth when
    the areas are small (census sections, Output Areas, 100 m cells). Returns the
    ``columns`` for each row of ``target`` (0 where no area overlaps it).
    """
    columns = [columns] if isinstance(columns, str) else list(columns)
    source = source.to_crs(target.crs)
    if not source.crs or not source.crs.is_projected:
        raise ValueError("use a projected CRS, in metres, for the areas to be right")
    pieces = gpd.overlay(
        source[[*columns, "geometry"]].assign(_source_area=source.geometry.area),
        gpd.GeoDataFrame(
            {"_target": np.arange(len(target))}, geometry=target.geometry.values, crs=target.crs
        ),
        how="intersection",
        keep_geom_type=True,
    )
    share = pieces.geometry.area / pieces["_source_area"]
    moved = pd.DataFrame(
        {
            column: pd.to_numeric(pieces[column], errors="coerce").fillna(0) * share
            for column in columns
        }
    )
    totals = moved.groupby(pieces["_target"].to_numpy()).sum()
    out = totals.reindex(np.arange(len(target)), fill_value=0.0)
    out.index = target.index
    return out


__all__ = ["areal_interpolation", "gini", "lorenz_curve", "palma_ratio", "zonal_summary"]
