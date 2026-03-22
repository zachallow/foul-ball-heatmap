"""
Static PNG heatmap rendering using matplotlib.

Draws the baseball field outline (via sportypy or a built-in fallback),
then overlays section polygons colored by foul ball probability.
"""

import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np

logger = logging.getLogger(__name__)

# Field green background
FIELD_COLOR = "#3a7a3a"
DIRT_COLOR = "#c8a87a"
WARNING_TRACK_COLOR = "#9c7a5a"


def _draw_field_outline(ax: plt.Axes, stadium) -> None:
    """
    Draw a simplified baseball field outline on the axes.

    Falls back to a hand-drawn approximation if sportypy is unavailable.
    """
    try:
        import sportypy.surfaces.baseball as bb
        field = bb.MLBField()
        field.draw(ax=ax, display_range="full")
        return
    except Exception:
        pass

    # Fallback: draw basic field geometry
    ax.set_facecolor(FIELD_COLOR)

    # Get foul pole positions from stadium
    lf = stadium.foul_poles.get("left", {})
    rf = stadium.foul_poles.get("right", {})
    lf_x, lf_y = lf.get("x", -220), lf.get("y", 220)
    rf_x, rf_y = rf.get("x", 220), rf.get("y", 220)

    # Foul lines
    ax.plot([0, lf_x], [0, lf_y], color="white", linewidth=1.5, alpha=0.8)
    ax.plot([0, rf_x], [0, rf_y], color="white", linewidth=1.5, alpha=0.8)

    # Infield diamond
    diamond_x = [0, 63.6, 0, -63.6, 0]
    diamond_y = [0, 63.6, 127.3, 63.6, 0]
    ax.plot(diamond_x, diamond_y, color="white", linewidth=1.2, alpha=0.7)

    # Pitcher's mound
    circle = plt.Circle((0, 60.5), 9, color=DIRT_COLOR, alpha=0.6)
    ax.add_patch(circle)

    # Foul poles
    ax.plot(lf_x, lf_y, "|", color="yellow", markersize=12, markeredgewidth=2)
    ax.plot(rf_x, rf_y, "|", color="yellow", markersize=12, markeredgewidth=2)

    # Home plate marker
    ax.plot(0, 0, "s", color="white", markersize=6)


def render_heatmap(
    heatmap: dict[str, float],
    stadium,
    title: Optional[str] = None,
    figsize: tuple[float, float] = (14, 12),
    colormap: str = "YlOrRd",
    output_path: Optional[Path] = None,
    confidence_intervals: Optional[dict[str, dict[str, float]]] = None,
    show_section_labels: bool = False,
) -> plt.Figure:
    """
    Render a static heatmap PNG for a stadium.

    Parameters
    ----------
    heatmap : Dict mapping section_id → probability.
    stadium : Stadium object.
    title : Plot title (e.g. "Fenway Park — Red Sox vs Yankees — June 15, 2025").
    figsize : Figure size in inches.
    colormap : Matplotlib colormap name.
    output_path : If provided, save PNG to this path.
    confidence_intervals : Optional CI dict from confidence.py.
    show_section_labels : If True, annotate sections with their IDs.

    Returns
    -------
    matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=figsize, facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    # Draw field
    _draw_field_outline(ax, stadium)

    # Normalize probability values for color mapping
    probs = list(heatmap.values()) if heatmap else [0.0]
    vmin, vmax = 0.0, max(probs) if probs else 0.01
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(colormap)

    patches = []
    colors = []

    for section in stadium.sections:
        prob = heatmap.get(section.section_id, 0.0)
        if len(section.polygon) < 3:
            continue

        poly_arr = np.array(section.polygon)
        patch = MplPolygon(poly_arr, closed=True)
        patches.append(patch)
        colors.append(prob)

    if patches:
        pc = PatchCollection(
            patches,
            cmap=cmap,
            norm=norm,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.5,
        )
        pc.set_array(np.array(colors))
        ax.add_collection(pc)

        # Colorbar
        sm = ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.04)
        cbar.set_label("Foul Ball Probability", color="white", fontsize=11)
        cbar.ax.yaxis.set_tick_params(color="white")
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    # Section labels
    if show_section_labels:
        for section in stadium.sections:
            if len(section.polygon) < 3:
                continue
            cx = np.mean([p[0] for p in section.polygon])
            cy = np.mean([p[1] for p in section.polygon])
            prob = heatmap.get(section.section_id, 0.0)
            ax.text(
                cx, cy, f"{section.section_id}\n{prob:.1%}",
                ha="center", va="center",
                fontsize=6, color="white", alpha=0.9,
            )

    # Axes formatting
    ax.set_aspect("equal")
    ax.set_xlabel("← 3B side    Home Plate    1B side →", color="white", fontsize=10)
    ax.set_ylabel("Distance from Home Plate (ft)", color="white", fontsize=10)
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#444466")

    # Auto-size to content
    all_x = [p[0] for s in stadium.sections for p in s.polygon]
    all_y = [p[1] for s in stadium.sections for p in s.polygon]
    if all_x and all_y:
        pad = 20
        ax.set_xlim(min(all_x) - pad, max(all_x) + pad)
        ax.set_ylim(min(all_y) - pad, max(all_y) + pad)

    if title:
        fig.suptitle(title, color="white", fontsize=14, fontweight="bold", y=0.98)

    plt.tight_layout()

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        logger.info(f"Saved heatmap PNG to {output_path}")

    return fig
