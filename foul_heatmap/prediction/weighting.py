"""
Event weighting for the prediction model.

Weights are multiplied together and normalized to sum to 1.
Three factors:
  1. Recency — more recent events get higher weight
  2. Pitch type similarity — match the pitcher's arsenal
  3. Count situation — different counts produce different foul distributions
"""

import math
from typing import Optional

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# Recency weighting
# --------------------------------------------------------------------------

def recency_weights(
    events: pd.DataFrame,
    current_season: int,
    half_life_seasons: float = 2.0,
) -> np.ndarray:
    """
    Exponential decay based on how many seasons ago the event occurred.

    weight = 2^(-age / half_life_seasons)

    Events from the current season get weight=1.0; events from 2 seasons ago
    get weight=0.5 (with default half_life_seasons=2).
    """
    if "season" not in events.columns:
        return np.ones(len(events))

    age = current_season - events["season"].values.astype(float)
    age = np.maximum(age, 0.0)
    return np.power(2.0, -age / half_life_seasons)


# --------------------------------------------------------------------------
# Pitch type weighting
# --------------------------------------------------------------------------

# Broad pitch families for similarity grouping
_PITCH_FAMILIES: dict[str, str] = {
    "FF": "fastball", "SI": "fastball", "FC": "fastball",
    "SL": "breaking", "CU": "breaking", "KC": "breaking", "SV": "breaking",
    "CH": "offspeed", "FS": "offspeed", "FO": "offspeed",
    "KN": "other",    "UN": "other",    "EP": "other",
}

def _pitch_family(pitch_type: str) -> str:
    return _PITCH_FAMILIES.get(pitch_type, "other")


def pitch_type_weights(
    events: pd.DataFrame,
    target_pitch_types: Optional[list[str]] = None,
) -> np.ndarray:
    """
    Upweight events whose pitch type matches the target pitcher's arsenal.

    target_pitch_types: list of pitch type codes expected from today's pitcher
      (e.g. ["FF", "SL", "CH"]). If None, all events get weight=1.0.
    """
    if "pitch_type" not in events.columns or not target_pitch_types:
        return np.ones(len(events))

    target_families = {_pitch_family(pt) for pt in target_pitch_types}

    weights = np.where(
        events["pitch_type"].map(_pitch_family).isin(target_families),
        1.5,   # 50% upweight for matching pitch family
        1.0,
    )
    return weights.astype(float)


# --------------------------------------------------------------------------
# Count situation weighting
# --------------------------------------------------------------------------

def count_weights(
    events: pd.DataFrame,
    expected_count_distribution: Optional[dict[tuple[int, int], float]] = None,
) -> np.ndarray:
    """
    Weight events by how likely each count situation is in an at-bat.

    expected_count_distribution: {(balls, strikes): probability}
      E.g. {(0,0): 0.25, (1,0): 0.15, ...}
      If None, all events get weight=1.0.

    Fouls on 2-strike counts are more "defensive" and tend to go to different
    areas than fouls on hitter's counts (0-2 vs 3-0 produces very different
    spray distributions).
    """
    if (
        "balls" not in events.columns
        or "strikes" not in events.columns
        or not expected_count_distribution
    ):
        return np.ones(len(events))

    count_tuples = list(zip(events["balls"], events["strikes"]))
    weights = np.array([
        expected_count_distribution.get((b, s), 0.1)
        for b, s in count_tuples
    ])
    return weights


# --------------------------------------------------------------------------
# Combined weights
# --------------------------------------------------------------------------

def combined_weights(
    events: pd.DataFrame,
    current_season: int,
    recency_half_life: float = 2.0,
    target_pitch_types: Optional[list[str]] = None,
    count_distribution: Optional[dict[tuple[int, int], float]] = None,
) -> np.ndarray:
    """
    Compute normalized combined weights for a pool of events.

    Returns a 1-D array of weights summing to 1.0.
    """
    if events.empty:
        return np.array([])

    w = (
        recency_weights(events, current_season, recency_half_life)
        * pitch_type_weights(events, target_pitch_types)
        * count_weights(events, count_distribution)
    )

    total = w.sum()
    if total <= 0:
        return np.ones(len(events)) / len(events)

    return w / total


# --------------------------------------------------------------------------
# Default count distribution (MLB average)
# --------------------------------------------------------------------------

# Approximate MLB average PA count distribution (balls, strikes) → probability
# Based on public analysis of count frequencies in 2019-2023 seasons
DEFAULT_COUNT_DISTRIBUTION: dict[tuple[int, int], float] = {
    (0, 0): 0.220, (0, 1): 0.130, (0, 2): 0.062,
    (1, 0): 0.115, (1, 1): 0.120, (1, 2): 0.095,
    (2, 0): 0.055, (2, 1): 0.080, (2, 2): 0.088,
    (3, 0): 0.018, (3, 1): 0.042, (3, 2): 0.075,
}
