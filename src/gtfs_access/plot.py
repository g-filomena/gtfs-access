"""Plotting utilities."""

from __future__ import annotations

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection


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
