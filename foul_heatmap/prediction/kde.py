"""
2D Kernel Density Estimation over foul ball landing points.

Given a weighted set of historical landing points (x, y in feet),
fit a 2D KDE and sample from it to generate predicted landing locations
for a given at-bat.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

logger = logging.getLogger(__name__)


def fit_kde(
    x: np.ndarray,
    y: np.ndarray,
    weights: Optional[np.ndarray] = None,
    bandwidth: Optional[float] = None,
) -> Optional[gaussian_kde]:
    """
    Fit a 2D Gaussian KDE over (x, y) landing points.

    Parameters
    ----------
    x, y : arrays of landing coordinates in feet.
    weights : optional array of sample weights (must sum to 1 or will be
              normalized). If None, all points weighted equally.
    bandwidth : KDE bandwidth. If None, uses Scott's rule (scipy default).

    Returns
    -------
    A scipy gaussian_kde object, or None if not enough unique points.
    """
    if len(x) < 5:
        logger.warning(f"Too few points for KDE ({len(x)}); returning None")
        return None

    data = np.vstack([x, y])

    # Normalize weights
    if weights is not None and len(weights) == len(x):
        w = np.asarray(weights, dtype=float)
        w = w / w.sum()
    else:
        w = None

    try:
        kde = gaussian_kde(data, bw_method=bandwidth, weights=w)
        return kde
    except Exception as e:
        logger.warning(f"KDE fitting failed: {e}")
        return None


def sample_kde(
    kde: gaussian_kde,
    n_samples: int = 500,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Draw n_samples (x, y) points from a fitted KDE.

    Returns (x_samples, y_samples).
    """
    if rng is None:
        rng = np.random.default_rng()

    samples = kde.resample(n_samples, seed=rng)
    return samples[0], samples[1]


def landing_points_from_events(
    events: pd.DataFrame,
    landing_estimates: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Join events with pre-computed landing estimates to get (x, y) arrays.

    Parameters
    ----------
    events : DataFrame with column 'event_id'
    landing_estimates : DataFrame with columns 'event_id', 'landing_x_ft',
                        'landing_y_ft', 'out_of_bounds'

    Returns
    -------
    (x, y) arrays of valid (in-bounds) landing coordinates.
    """
    import pandas as pd

    merged = events[["event_id"]].merge(
        landing_estimates[["event_id", "landing_x_ft", "landing_y_ft", "out_of_bounds"]],
        on="event_id",
        how="inner",
    )
    # Filter out balls that went out of bounds
    valid = merged[~merged["out_of_bounds"]]

    if valid.empty:
        return np.array([]), np.array([])

    return valid["landing_x_ft"].values, valid["landing_y_ft"].values
