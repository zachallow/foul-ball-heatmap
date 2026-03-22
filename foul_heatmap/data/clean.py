"""
Clean and transform raw Statcast data into FoulEvent records.

Critical: The Statcast hc_x / hc_y coordinate transform must be correct.
  x_ft = (hc_x - 125.42) / 2.4   → positive = right field (1B side)
  y_ft = (198.27 - hc_y) / 2.4   → positive = toward center field

This transform is derived from the known Statcast image coordinate system
where pixels map to feet using a scale of ~2.4 px/ft with origin offset.
"""

import math
from typing import Optional

import numpy as np
import pandas as pd

from foul_heatmap.data.schema import (
    FOUL_DESCRIPTIONS,
    MIN_CONTACT_DISTANCE_FT,
    MIN_EXIT_VELOCITY_MPH,
    STATCAST_COLUMNS,
)


# --------------------------------------------------------------------------
# Coordinate transforms
# --------------------------------------------------------------------------

def statcast_to_field_ft(hc_x: float, hc_y: float) -> tuple[float, float]:
    """
    Convert Statcast pixel coordinates to field coordinates in feet.

    Returns (x_ft, y_ft) where:
      x_ft > 0  →  right field / first base side
      y_ft > 0  →  toward center field (away from home plate)
    """
    x_ft = (hc_x - 125.42) / 2.4
    y_ft = (198.27 - hc_y) / 2.4
    return x_ft, y_ft


def contact_distance_ft(x_ft: float, y_ft: float) -> float:
    """Euclidean distance of contact point from home plate."""
    return math.sqrt(x_ft**2 + y_ft**2)


# --------------------------------------------------------------------------
# Main cleaning pipeline
# --------------------------------------------------------------------------

def filter_fouls(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter a raw Statcast DataFrame to foul ball events only.
    Drops events with missing critical fields or below quality thresholds.
    """
    # 1. Keep only foul descriptions
    df = df[df["description"].isin(FOUL_DESCRIPTIONS)].copy()

    # 2. Drop rows with missing coordinate or velocity data
    df = df.dropna(subset=["hc_x", "hc_y", "launch_speed", "launch_angle"])

    # 3. Convert pixel coords to feet
    df["contact_x_ft"], df["contact_y_ft"] = zip(
        *df.apply(lambda r: statcast_to_field_ft(r["hc_x"], r["hc_y"]), axis=1)
    )

    # 4. Drop near-catcher events (foul tips, bunts that barely travel)
    df["contact_dist_ft"] = np.sqrt(df["contact_x_ft"]**2 + df["contact_y_ft"]**2)
    df = df[
        (df["launch_speed"] >= MIN_EXIT_VELOCITY_MPH) &
        (df["contact_dist_ft"] >= MIN_CONTACT_DISTANCE_FT)
    ]

    # 5. Fill missing spray_angle with estimate from contact direction
    mask_no_spray = df["spray_angle"].isna()
    if mask_no_spray.any():
        # Estimate horizontal angle from contact point direction
        # angle from y-axis (toward CF) in degrees
        estimated = np.degrees(
            np.arctan2(df.loc[mask_no_spray, "contact_x_ft"],
                       df.loc[mask_no_spray, "contact_y_ft"])
        )
        df.loc[mask_no_spray, "spray_angle"] = estimated

    return df


def build_event_id(row: pd.Series) -> str:
    return f"{int(row['game_pk'])}_{int(row['at_bat_number'])}_{int(row['pitch_number'])}"


def transform_to_clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all transforms and return a clean DataFrame of foul events.
    The output is ready for Parquet storage and trajectory estimation.
    """
    df = filter_fouls(df)

    # Rename Statcast columns to cleaner names
    df = df.rename(columns={
        "launch_speed": "exit_velocity",
        "batter": "batter_id",
        "pitcher": "pitcher_id",
    })

    # Build a stable event ID
    df["event_id"] = df.apply(build_event_id, axis=1)

    # Derive season from game_date
    df["season"] = pd.to_datetime(df["game_date"]).dt.year

    # Fill missing pitch type
    df["pitch_type"] = df["pitch_type"].fillna("UN")

    # Fill missing release_speed
    df["release_speed"] = df["release_speed"].fillna(df["release_speed"].median())

    # Select and reorder output columns
    out_cols = [
        "event_id", "game_pk", "game_date", "home_team",
        "batter_id", "pitcher_id", "stand", "p_throws",
        "pitch_type", "release_speed",
        "exit_velocity", "launch_angle", "spray_angle",
        "contact_x_ft", "contact_y_ft",
        "description", "inning", "balls", "strikes", "season",
    ]
    return df[out_cols].drop_duplicates("event_id").reset_index(drop=True)
