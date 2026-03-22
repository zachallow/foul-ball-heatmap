"""
Game-level prediction orchestration.

Wires together:
  matchup stratification → event pool
  weighting (recency, pitch type, count)
  landing point extraction
  KDE fitting + sampling
  → list of predicted landing points for the full game
"""

import logging
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from foul_heatmap.config import settings
from foul_heatmap.data.store import load_foul_events, load_landing_estimates
from foul_heatmap.prediction.matchup import get_event_pool
from foul_heatmap.prediction.weighting import (
    combined_weights,
    DEFAULT_COUNT_DISTRIBUTION,
)
from foul_heatmap.prediction.kde import fit_kde, sample_kde, landing_points_from_events
from foul_heatmap.prediction.rotation import RotationPlan, project_at_bats

logger = logging.getLogger(__name__)

# Expected fouls per plate appearance (MLB average)
AVG_FOULS_PER_PA = 0.9


def predict_game(
    batting_order: list[dict],
    rotation: RotationPlan,
    current_season: Optional[int] = None,
    samples_per_pa: int = 100,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """
    Generate predicted foul ball landing coordinates for a full game.

    Parameters
    ----------
    batting_order : list of {batter_id, stand} dicts (9 batters).
    rotation : RotationPlan for the opposing team's pitchers.
    current_season : Season year for recency weighting. Defaults to current year.
    samples_per_pa : Number of landing point samples per projected plate appearance.
    rng : Random number generator for reproducibility.

    Returns
    -------
    (x_samples, y_samples, pa_metadata)
      x_samples, y_samples : numpy arrays of predicted landing coordinates (feet)
      pa_metadata : list of dicts with info about each PA and its stratification level
    """
    if current_season is None:
        current_season = date.today().year

    if rng is None:
        rng = np.random.default_rng()

    # Load pre-computed data
    try:
        foul_events = load_foul_events()
        landing_estimates = load_landing_estimates()
    except FileNotFoundError as e:
        logger.error(f"Cannot predict: {e}")
        return np.array([]), np.array([]), []

    # Project at-bats for the game
    projected_pas = project_at_bats(batting_order, rotation)

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    pa_metadata: list[dict] = []

    for pa in projected_pas:
        pool = get_event_pool(
            batter_id=pa["batter_id"],
            pitcher_id=pa["pitcher_id"],
            stand=pa["stand"],
            p_throws=pa["p_throws"],
        )

        if pool.events.empty:
            logger.warning(f"No events for batter {pa['batter_id']}, skipping PA")
            continue

        # Get landing points for this pool
        x, y = landing_points_from_events(pool.events, landing_estimates)

        if len(x) < 5:
            logger.debug(f"Too few landing points for PA {pa['pa_number']}, skipping")
            continue

        # Compute combined weights
        w = combined_weights(
            events=pool.events[pool.events["event_id"].isin(
                landing_estimates[~landing_estimates["out_of_bounds"]]["event_id"]
            )],
            current_season=current_season,
            target_pitch_types=pa.get("pitch_types"),
            count_distribution=DEFAULT_COUNT_DISTRIBUTION,
        )

        # Fit KDE and sample
        kde = fit_kde(x, y, weights=w if len(w) == len(x) else None)
        if kde is None:
            continue

        # Scale samples by expected fouls this PA
        n = max(1, round(samples_per_pa * AVG_FOULS_PER_PA))
        sx, sy = sample_kde(kde, n_samples=n, rng=rng)

        all_x.append(sx)
        all_y.append(sy)
        pa_metadata.append({
            "pa_number": pa["pa_number"],
            "inning": pa["inning"],
            "batter_id": pa["batter_id"],
            "pitcher_id": pa["pitcher_id"],
            "strat_level": pool.level.name,
            "n_events": pool.n_events,
            "n_samples": n,
        })

    if not all_x:
        return np.array([]), np.array([]), pa_metadata

    return np.concatenate(all_x), np.concatenate(all_y), pa_metadata


def predict_game_demo(
    stadium_id: str = "fenway_park",
    n_samples: int = 3000,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic foul ball landing samples for demo/testing purposes.
    Does not require any Statcast data.

    Landing distribution is modeled as a mixture of Gaussians reflecting
    known foul ball tendencies (heavy near home plate foul territory,
    lighter in outfield foul regions).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # Component mixture: (x_mean, y_mean, x_std, y_std, weight)
    components = [
        (  0,  -20, 25, 30, 0.30),   # Behind home plate
        ( 80,   60, 50, 60, 0.20),   # 1B side foul territory
        (-80,   60, 50, 60, 0.20),   # 3B side foul territory
        (160,  140, 35, 45, 0.10),   # RF stands
        (-160, 140, 35, 45, 0.10),   # LF stands
        (  0,  200, 80, 30, 0.10),   # CF bleachers
    ]

    weights = np.array([c[4] for c in components])
    weights /= weights.sum()

    all_x, all_y = [], []
    for i, (mx, my, sx, sy, _) in enumerate(components):
        n = round(n_samples * weights[i])
        all_x.append(rng.normal(mx, sx, n))
        all_y.append(rng.normal(my, sy, n))

    return np.concatenate(all_x), np.concatenate(all_y)
