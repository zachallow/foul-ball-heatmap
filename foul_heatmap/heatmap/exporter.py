"""
Export heatmap results to various formats.
"""

import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def export_json(
    heatmap: dict[str, float],
    stadium,
    metadata: Optional[dict] = None,
    confidence_intervals: Optional[dict[str, dict[str, float]]] = None,
    output_path: Optional[Path] = None,
) -> dict:
    """
    Export heatmap to structured JSON.

    Returns the dict and optionally writes it to output_path.
    """
    section_map = {s.section_id: s for s in stadium.sections}

    sections_out = []
    for sid, prob in sorted(heatmap.items(), key=lambda x: x[1], reverse=True):
        sec = section_map.get(sid)
        entry = {
            "section_id": sid,
            "name": sec.name if sec else sid,
            "tier": sec.tier if sec else None,
            "probability": round(prob, 6),
            "probability_pct": f"{prob*100:.2f}%",
        }
        if confidence_intervals and sid in confidence_intervals:
            ci = confidence_intervals[sid]
            entry["ci_90"] = {
                "lo": round(ci["lo"], 6),
                "hi": round(ci["hi"], 6),
                "lo_pct": f"{ci['lo']*100:.2f}%",
                "hi_pct": f"{ci['hi']*100:.2f}%",
            }
        sections_out.append(entry)

    result = {
        "stadium_id": stadium.stadium_id,
        "stadium_name": stadium.name,
        "sections": sections_out,
        "metadata": metadata or {},
    }

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2))
        logger.info(f"Saved heatmap JSON to {output_path}")

    return result


def export_png(
    heatmap: dict[str, float],
    stadium,
    output_path: Path,
    title: Optional[str] = None,
    confidence_intervals: Optional[dict] = None,
    show_labels: bool = False,
) -> None:
    """Save a static PNG heatmap."""
    from foul_heatmap.heatmap.renderer_static import render_heatmap
    fig = render_heatmap(
        heatmap=heatmap,
        stadium=stadium,
        title=title,
        output_path=output_path,
        confidence_intervals=confidence_intervals,
        show_section_labels=show_labels,
    )
    import matplotlib.pyplot as plt
    plt.close(fig)


def export_html(
    heatmap: dict[str, float],
    stadium,
    output_path: Path,
    title: Optional[str] = None,
    confidence_intervals: Optional[dict] = None,
) -> None:
    """Save an interactive HTML heatmap."""
    from foul_heatmap.heatmap.renderer_interactive import render_interactive
    render_interactive(
        heatmap=heatmap,
        stadium=stadium,
        title=title,
        output_path=output_path,
        confidence_intervals=confidence_intervals,
    )
