"""
Bootstrap confidence intervals for section-level probabilities.

Resamples the landing point array N times to estimate the 90% credible
interval for each section's probability.
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def bootstrap_heatmap(
    x_samples: np.ndarray,
    y_samples: np.ndarray,
    stadium,
    n_boot: int = 200,
    ci_level: float = 0.90,
    rng: Optional[np.random.Generator] = None,
) -> dict[str, dict[str, float]]:
    """
    Compute bootstrap confidence intervals for each section's probability.

    Parameters
    ----------
    x_samples, y_samples : arrays of predicted landing coordinates.
    stadium : Stadium object with spatial index.
    n_boot : Number of bootstrap resamples.
    ci_level : Confidence level (e.g. 0.90 → 5th/95th percentile).
    rng : Random number generator.

    Returns
    -------
    Dict mapping section_id → {"mean": float, "lo": float, "hi": float}
    """
    from foul_heatmap.heatmap.aggregator import build_section_heatmap

    if rng is None:
        rng = np.random.default_rng()

    n = len(x_samples)
    if n == 0:
        return {}

    alpha = (1.0 - ci_level) / 2.0
    lo_pct = alpha * 100
    hi_pct = (1.0 - alpha) * 100

    # Collect per-section probability across bootstrap runs
    boot_probs: dict[str, list[float]] = {}
    all_sections = [s.section_id for s in stadium.sections]
    for sec in all_sections:
        boot_probs[sec] = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_x = x_samples[idx]
        boot_y = y_samples[idx]
        hm = build_section_heatmap(boot_x, boot_y, stadium)
        for sec in all_sections:
            boot_probs[sec].append(hm.get(sec, 0.0))

    results = {}
    for sec in all_sections:
        probs = np.array(boot_probs[sec])
        results[sec] = {
            "mean": float(np.mean(probs)),
            "lo": float(np.percentile(probs, lo_pct)),
            "hi": float(np.percentile(probs, hi_pct)),
        }

    return results
