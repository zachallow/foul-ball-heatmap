"""
Aggregate predicted landing point samples into per-section probabilities.

Takes (x, y) sample arrays from prediction/game.py and assigns each
sample to a stadium section using the spatial index, then normalizes
to produce a probability distribution over sections.
"""

import logging
from collections import defaultdict
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def build_section_heatmap(
    x_samples: np.ndarray,
    y_samples: np.ndarray,
    stadium,
    z_ft: float = 0.0,
    smoothing_floor: float = 0.0,
) -> dict[str, float]:
    """
    Assign landing samples to stadium sections and compute probabilities.

    Parameters
    ----------
    x_samples, y_samples : arrays of predicted landing coordinates in feet.
    stadium : Stadium object with spatial index.
    z_ft : Ball height at landing (used for multi-tier assignment).
    smoothing_floor : Optional Laplace floor — ensures every section gets
                      at least this much probability mass. Set to 0 to
                      assign 0 to unseen sections.

    Returns
    -------
    Dict mapping section_id → probability (values sum to 1.0).
    """
    if len(x_samples) == 0:
        return {}

    counts: dict[str, int] = defaultdict(int)
    unassigned = 0

    for x, y in zip(x_samples, y_samples):
        section = stadium.assign_section(float(x), float(y), z_ft)
        if section:
            counts[section] += 1
        else:
            unassigned += 1

    if unassigned > 0:
        logger.debug(
            f"{unassigned}/{len(x_samples)} samples ({100*unassigned/len(x_samples):.1f}%) "
            f"fell outside all sections"
        )

    if not counts:
        return {}

    # Apply smoothing floor
    all_sections = [s.section_id for s in stadium.sections]
    for sec in all_sections:
        if sec not in counts:
            counts[sec] = 0

    # Add Laplace smoothing if requested
    if smoothing_floor > 0:
        n_sections = len(all_sections)
        alpha = smoothing_floor * len(x_samples)
        for sec in all_sections:
            counts[sec] += alpha

    total = sum(counts.values())
    if total <= 0:
        return {}

    return {sec: count / total for sec, count in counts.items() if count > 0}


def top_sections(
    heatmap: dict[str, float],
    n: int = 5,
) -> list[tuple[str, float]]:
    """Return the top N sections by probability."""
    return sorted(heatmap.items(), key=lambda x: x[1], reverse=True)[:n]


def heatmap_summary(heatmap: dict[str, float], stadium) -> dict:
    """Build a human-readable summary of the heatmap."""
    if not heatmap:
        return {}

    section_map = {s.section_id: s for s in stadium.sections}
    top = top_sections(heatmap)

    return {
        "top_sections": [
            {
                "section_id": sid,
                "name": section_map.get(sid, type("", (), {"name": sid})()).name,
                "probability": round(prob, 4),
                "probability_pct": f"{prob*100:.1f}%",
            }
            for sid, prob in top
        ],
        "n_sections_with_probability": len(heatmap),
        "max_section_probability": round(max(heatmap.values()), 4),
    }
