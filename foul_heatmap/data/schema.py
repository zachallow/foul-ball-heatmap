"""
Data schema for foul ball events pulled from Statcast.
"""

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd


# Statcast description values that indicate a foul ball event
FOUL_DESCRIPTIONS = {"foul", "foul_tip", "foul_bunt", "foul_pitchout"}

# Minimum thresholds to filter out foul tips and near-catcher fouls
MIN_EXIT_VELOCITY_MPH = 50.0
MIN_CONTACT_DISTANCE_FT = 30.0


@dataclass
class FoulEvent:
    """A single foul ball event pulled and cleaned from Statcast."""

    event_id: str           # Unique: f"{game_pk}_{at_bat_number}_{pitch_number}"
    game_pk: int
    game_date: str          # "YYYY-MM-DD"
    home_team: str          # e.g. "BOS"
    batter_id: int
    pitcher_id: int
    stand: str              # Batter handedness: "L" or "R"
    p_throws: str           # Pitcher handedness: "L" or "R"
    pitch_type: str         # e.g. "FF", "SL", "CH"
    release_speed: float    # Pitch speed in mph
    exit_velocity: float    # Ball exit velocity in mph
    launch_angle: float     # Vertical angle from horizontal, degrees
    spray_angle: float      # Horizontal angle from center field, degrees
    contact_x_ft: float     # Converted contact x in feet (pos = 1B side)
    contact_y_ft: float     # Converted contact y in feet (pos = toward CF)
    description: str        # "foul", "foul_tip", etc.
    inning: int
    balls: int
    strikes: int
    season: int             # Derived from game_date


# Statcast columns needed for ingestion
STATCAST_COLUMNS = [
    "game_pk", "game_date", "home_team",
    "batter", "pitcher",
    "stand", "p_throws",
    "pitch_type", "release_speed",
    "launch_speed",      # = exit_velocity
    "launch_angle",
    "spray_angle",
    "hc_x", "hc_y",     # Statcast pixel coordinates
    "description",
    "inning",
    "balls", "strikes",
    "at_bat_number", "pitch_number",
]
