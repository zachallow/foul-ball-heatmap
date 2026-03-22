"""
Interactive HTML heatmap rendering using Plotly.

Generates a web-embeddable interactive visualization with hover tooltips
showing section name, probability, and confidence interval.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def render_interactive(
    heatmap: dict[str, float],
    stadium,
    title: Optional[str] = None,
    output_path: Optional[Path] = None,
    confidence_intervals: Optional[dict[str, dict[str, float]]] = None,
    colorscale: str = "YlOrRd",
) -> str:
    """
    Render an interactive Plotly heatmap.

    Parameters
    ----------
    heatmap : Dict mapping section_id → probability.
    stadium : Stadium object.
    title : Chart title.
    output_path : If provided, write HTML to this file.
    confidence_intervals : Optional per-section CI dicts.
    colorscale : Plotly colorscale name.

    Returns
    -------
    HTML string of the interactive chart.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError("plotly is required: pip install plotly")

    traces = []
    section_map = {s.section_id: s for s in stadium.sections}

    for section in stadium.sections:
        if len(section.polygon) < 3:
            continue

        prob = heatmap.get(section.section_id, 0.0)
        poly = section.polygon
        xs = [p[0] for p in poly] + [poly[0][0]]  # close polygon
        ys = [p[1] for p in poly] + [poly[0][1]]

        # Hover text
        ci_text = ""
        if confidence_intervals and section.section_id in confidence_intervals:
            ci = confidence_intervals[section.section_id]
            ci_text = (
                f"<br>90% CI: [{ci['lo']:.1%}, {ci['hi']:.1%}]"
            )

        hover = (
            f"<b>{section.name}</b><br>"
            f"Section: {section.section_id}<br>"
            f"Tier: {section.tier}<br>"
            f"Probability: {prob:.1%}"
            f"{ci_text}"
            f"<extra></extra>"
        )

        traces.append(
            go.Scatter(
                x=xs,
                y=ys,
                fill="toself",
                fillcolor=_prob_to_color(prob, colorscale),
                line=dict(color="rgba(255,255,255,0.4)", width=1),
                hovertemplate=hover,
                name=section.name,
                showlegend=False,
            )
        )

    # Add field outline elements
    traces.extend(_field_traces(stadium))

    layout = go.Layout(
        title=dict(
            text=title or f"{stadium.name} — Foul Ball Heatmap",
            font=dict(color="white", size=16),
        ),
        paper_bgcolor="#1a1a2e",
        plot_bgcolor="#1a1a2e",
        xaxis=dict(
            title="← 3B Side | Home Plate | 1B Side →",
            color="white",
            showgrid=False,
            zeroline=True,
            zerolinecolor="rgba(255,255,255,0.3)",
        ),
        yaxis=dict(
            title="Distance from Home Plate (ft)",
            color="white",
            showgrid=False,
            scaleanchor="x",
            scaleratio=1,
        ),
        hoverlabel=dict(bgcolor="#2a2a4e", font_color="white"),
        margin=dict(l=60, r=60, t=60, b=60),
    )

    # Add colorbar as a heatmap trace (hack for colorscale display)
    z_vals = [heatmap.get(s.section_id, 0.0) for s in stadium.sections]
    if z_vals:
        vmax = max(z_vals)
        colorbar_trace = go.Scatter(
            x=[None], y=[None],
            mode="markers",
            marker=dict(
                colorscale=colorscale,
                cmin=0,
                cmax=vmax,
                colorbar=dict(
                    title="Probability",
                    tickformat=".0%",
                    titlefont=dict(color="white"),
                    tickfont=dict(color="white"),
                ),
                showscale=True,
                color=[0],
            ),
            showlegend=False,
            hoverinfo="none",
        )
        traces.append(colorbar_trace)

    fig = go.Figure(data=traces, layout=layout)
    html = fig.to_html(include_plotlyjs="cdn", full_html=True)

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html, encoding="utf-8")
        logger.info(f"Saved interactive heatmap to {output_path}")

    return html


def _prob_to_color(prob: float, colorscale: str = "YlOrRd") -> str:
    """Map a probability [0,1] to a hex color from the colorscale."""
    # Simple mapping using matplotlib for color lookup
    try:
        import matplotlib.pyplot as plt
        cmap = plt.get_cmap(colorscale)
        r, g, b, a = cmap(prob)
        return f"rgba({int(r*255)},{int(g*255)},{int(b*255)},{max(0.15, a * 0.8)})"
    except Exception:
        return f"rgba(255,{int(200*(1-prob))},0,0.5)"


def _field_traces(stadium) -> list:
    """Draw basic field geometry as Plotly traces."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        return []

    traces = []

    # Foul lines
    lf = stadium.foul_poles.get("left", {})
    rf = stadium.foul_poles.get("right", {})

    for pole in [lf, rf]:
        if pole:
            traces.append(go.Scatter(
                x=[0, pole.get("x", 0)],
                y=[0, pole.get("y", 0)],
                mode="lines",
                line=dict(color="rgba(255,255,255,0.5)", width=1.5, dash="solid"),
                showlegend=False,
                hoverinfo="none",
            ))

    # Infield diamond
    traces.append(go.Scatter(
        x=[0, 63.6, 0, -63.6, 0],
        y=[0, 63.6, 127.3, 63.6, 0],
        mode="lines",
        line=dict(color="rgba(255,255,255,0.4)", width=1),
        showlegend=False,
        hoverinfo="none",
    ))

    # Home plate
    traces.append(go.Scatter(
        x=[0], y=[0],
        mode="markers",
        marker=dict(color="white", size=8, symbol="square"),
        showlegend=False,
        hoverinfo="none",
    ))

    return traces
