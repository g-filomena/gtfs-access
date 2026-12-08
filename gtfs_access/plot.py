"""Plotting utilities."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


def plot_multiplex_network(
    multiplex_nodes,
    multiplex_edges,
    layers,
    nodes_sizes,
    edges_widths,
    colors,
    *,
    stretch: float = 2000,
    standard_theme: bool = False,
):
    """Plot a multiplex network in 3D and return the Matplotlib figure."""
    style = {
        layer: {"node_size": nodes_sizes[i], "edge_width": edges_widths[i], "color": colors[i]}
        for i, layer in enumerate(layers)
    }

    west, south, east, north = multiplex_edges.total_bounds
    bottom = multiplex_nodes["z"].min() * stretch
    top = multiplex_nodes["z"].max() * stretch

    fig = plt.figure(figsize=(15, 15))
    ax = fig.add_subplot(projection="3d")

    nodes = multiplex_nodes.copy()
    node_x = [geom.coords[0][0] for geom in nodes.geometry]
    node_y = [geom.coords[0][1] for geom in nodes.geometry]
    node_z = [geom.coords[0][2] * stretch for geom in nodes.geometry]
    node_sizes = [style.get(layer, {"node_size": 1})["node_size"] for layer in nodes["layer"]]
    node_colors = [style.get(layer, {"color": "gray"})["color"] for layer in nodes["layer"]]
    ax.scatter(node_x, node_y, node_z, s=node_sizes, c=node_colors, zorder=0)

    for layer, group in multiplex_edges.groupby("layer", dropna=False):
        layer_style = style.get(layer, {"edge_width": 0.1, "color": "gray"})
        lines = []
        for geom in group.geometry:
            lines.append(
                [
                    (coord[0], coord[1], coord[2] * stretch if len(coord) > 2 else 0)
                    for coord in geom.coords
                ]
            )
        ax.add_collection3d(
            Line3DCollection(
                lines,
                linewidths=[layer_style["edge_width"]] * len(lines),
                alpha=1.0,
                color=layer_style["color"],
            )
        )

    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_zlim(bottom, top)
    ax.margins(0)
    ax.tick_params(which="both", direction="in")
    ax.axis("off")
    if not standard_theme:
        ax.set_facecolor("black")
        ax.set_aspect("equal")
    fig.canvas.draw()
    return fig


# Lower edges of the PTAL bands 1a ... 6b; the surface starts at 0.5, below which a point
# has almost no service.
PTAL_LEVELS = (0.5, 2.5, 5.0, 10.0, 15.0, 20.0, 25.0, 40.0)
ISOCHRONE_LEVELS = (0, 5, 10, 15, 20, 30, 45, 60)
BOUNDARY_COLOR = "#b22222"


def _cell_size(grid) -> float:
    """The side of a grid's cells, or the spacing of a regular grid of points."""
    area = float(np.median(grid.geometry.area))
    if area > 0:
        return float(np.sqrt(area))
    # points: the median distance to the nearest other point (TfL's grid is not exact)
    coords = np.column_stack([grid.geometry.x.to_numpy(), grid.geometry.y.to_numpy()])
    if len(coords) < 2:
        raise ValueError("cannot tell the grid spacing: give cell_size")
    distances, _ = cKDTree(coords).query(coords, k=2)
    return float(np.median(distances[:, 1]))


def _raster(grid, column: str, fill_value: float | None, cell: float | None = None):
    """Cell values on a regular raster, and the raster's step.

    A square grid (or a regular grid of points) maps one cell to one pixel. Other grids,
    such as the hexagons of ``isochrone_grid``, are sampled at half their cell size: each
    pixel takes the value of the nearest cell centre, within the cell.
    """
    centroids = grid.geometry.centroid
    cell = cell or _cell_size(grid)
    cx, cy = centroids.x.to_numpy(), centroids.y.to_numpy()
    x0, y0 = cx.min(), cy.min()
    fx, fy = (cx - x0) / cell, (cy - y0) / cell
    data = grid[column].to_numpy(dtype=float)
    on_lattice = max(np.abs(fx - np.rint(fx)).max(), np.abs(fy - np.rint(fy)).max()) < 0.25
    if on_lattice:
        cols, rows = np.rint(fx).astype(int), np.rint(fy).astype(int)
        values = np.full((rows.max() + 1, cols.max() + 1), np.nan)
        values[rows, cols] = data
        covered = np.zeros(values.shape, dtype=bool)
        covered[rows, cols] = True
        step = cell
    else:
        step = cell / 2
        west, south, east, north = grid.total_bounds
        xs = np.arange(west + step / 2, east, step)
        ys = np.arange(south + step / 2, north, step)
        px, py = np.meshgrid(xs, ys)
        # within a cell: half the side of a square, the circumradius of a hexagon
        distance, nearest = cKDTree(np.column_stack([cx, cy])).query(
            np.column_stack([px.ravel(), py.ravel()]), distance_upper_bound=0.65 * cell
        )
        covered = np.isfinite(distance).reshape(px.shape)
        values = np.full(px.size, np.nan)
        values[covered.ravel()] = data[nearest[covered.ravel()]]
        values = values.reshape(px.shape)
        x0, y0 = xs[0], ys[0]
    if fill_value is not None:
        values = np.where(np.isnan(values), fill_value, values)
    xs = x0 + np.arange(values.shape[1]) * step
    ys = y0 + np.arange(values.shape[0]) * step
    return xs, ys, values, covered, step


def plot_surface(
    grid,
    column: str,
    levels,
    *,
    ax=None,
    boundary=None,
    streets=None,
    overlays=(),
    sigma: float = 1.0,
    fill_value: float | None = None,
    cell_size: float | None = None,
    cmap="RdYlBu_r",
    dark: bool = True,
    extend: str = "max",
    label: str | None = None,
    attribution: str | None = None,
    figsize=(8, 8),
):
    """A grid's values as a smoothed surface with filled contours.

    The cell values are smoothed with a Gaussian filter of ``sigma`` cells and drawn in the
    bands between ``levels``. With ``fill_value`` the empty cells count as that value (0 for
    an access index, so the surface fades at the edge of the served area); without it they
    are left out of the smoothing.

    Parameters
    ----------
    grid
        Grid cells with ``column``: squares (``create_square_grid``), hexagons
        (``create_hex_grid``, the default of ``isochrone_grid``), or the points of a regular
        grid, such as TfL's PTAL grid.
    levels
        Band edges, increasing. Values below the first are not drawn; values above the last
        are drawn with the colour of the last band if ``extend`` is ``"max"`` or ``"both"``.
    cell_size
        The side of the cells or the spacing of the points; by default from the grid.
    boundary
        Polygons drawn as outlines, e.g. the study area.
    streets
        Lines drawn thin under the surface, e.g. the walking network.
    overlays
        ``(GeoDataFrame, kwargs)`` pairs drawn over the surface with ``GeoDataFrame.plot``,
        e.g. the rail lines.
    dark
        Black page with white text (the default), or white page with black text.
    attribution
        Text written small in the bottom left corner, e.g. ``OSM_ATTRIBUTION``.

    Returns
    -------
    fig, ax
    """
    page, text = ("black", "white") if dark else ("white", "black")
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, facecolor=page)
    else:
        fig = ax.figure
    ax.set_facecolor(page)

    xs, ys, values, covered, step = _raster(grid, column, fill_value, cell_size)
    sigma = sigma * (cell_size or _cell_size(grid)) / step  # sigma counts cells, not pixels
    known = ~np.isnan(values)
    weight = gaussian_filter(known.astype(float), sigma)
    smooth = gaussian_filter(np.where(known, values, 0.0), sigma)
    if fill_value is None:
        smooth = np.divide(smooth, weight, out=np.full_like(smooth, np.nan), where=weight > 1e-6)
    footprint = gaussian_filter(covered.astype(float), sigma) > 0.15
    hidden = ~footprint | np.isnan(smooth) | (smooth < levels[0])
    if extend not in ("max", "both"):
        hidden |= smooth > levels[-1]
    smooth = np.ma.masked_where(hidden, smooth)

    bounds = list(levels)
    if extend in ("max", "both"):
        bounds.append(
            max(np.nanmax(smooth.filled(np.nan)) if smooth.count() else levels[-1], levels[-1]) + 1
        )
    colormap = plt.get_cmap(cmap, len(bounds) - 1)
    norm = BoundaryNorm(bounds, colormap.N)

    if streets is not None:
        streets.plot(ax=ax, color="#555555" if dark else "#bbbbbb", linewidth=0.15, zorder=0)
    surface = ax.contourf(
        xs,
        ys,
        smooth,
        levels=bounds,
        cmap=colormap,
        norm=norm,
        alpha=0.9 if streets is not None else 1,
        zorder=1,
    )
    for layer, style in overlays:
        layer.plot(ax=ax, **{"zorder": 2, **style})
    if boundary is not None:
        boundary.boundary.plot(ax=ax, color=BOUNDARY_COLOR, linewidth=0.6, zorder=3)

    west, south, east, north = grid.total_bounds
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_aspect("equal")
    ax.set_axis_off()

    colorbar = fig.colorbar(surface, ax=ax, shrink=0.5, pad=0.03, ticks=list(levels))
    colorbar.ax.set_yticklabels([f"{level:g}" for level in levels])
    colorbar.outline.set_edgecolor(text)
    colorbar.ax.yaxis.set_tick_params(color=text, labelcolor=text)
    if label:
        colorbar.set_label(label, color=text)
    if attribution:
        ax.text(
            0.0,
            0.0,
            attribution,
            transform=ax.transAxes,
            fontsize=6,
            color=text,
            alpha=0.7,
            va="bottom",
        )
    return fig, ax


def plot_ptal_surface(
    ptal, column: str = "ai", *, levels=PTAL_LEVELS, label="PTAL access index", **kwargs
):
    """The access index of ``compute_ptal`` as a smoothed surface, in the PTAL bands.

    Cells without service count as 0, so the surface fades at the edge of the served area.
    Takes the keyword arguments of ``plot_surface``.
    """
    kwargs.setdefault("fill_value", 0.0)
    return plot_surface(ptal, column, levels, label=label, **kwargs)


def plot_isochrones(
    grid, column: str = "time", *, levels=ISOCHRONE_LEVELS, label="Minutes", **kwargs
):
    """Travel times of ``isochrone_grid`` as smoothed isochrone bands.

    Short times are red and long times blue; cells beyond the last level are not drawn.
    Takes the keyword arguments of ``plot_surface``.
    """
    kwargs.setdefault("cmap", "RdYlBu")
    kwargs.setdefault("extend", "neither")
    return plot_surface(grid, column, levels, label=label, **kwargs)
