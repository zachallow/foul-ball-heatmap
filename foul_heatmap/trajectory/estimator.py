"""
High-level trajectory estimation API.

Takes a foul event (from Statcast) and returns an estimated landing point.
This is the primary public interface for the trajectory module.
"""

import logging
from typing import Optional

import pandas as pd

from foul_heatmap.config import settings
from foul_heatmap.trajectory.atmosphere import (
    air_density_kg_m3,
    STADIUM_ALTITUDES_FT,
)
from foul_heatmap.trajectory.integrator import integrate_trajectory, TrajectoryResult
from foul_heatmap.trajectory.physics import DRAG_COEFFICIENT

logger = logging.getLogger(__name__)


def estimate_landing(
    contact_x_ft: float,
    contact_y_ft: float,
    exit_velocity_mph: float,
    launch_angle_deg: float,
    spray_angle_deg: float,
    stadium_id: str = "fenway_park",
    temp_f: float = 72.0,
    C_d: Optional[float] = None,
) -> TrajectoryResult:
    """
    Estimate where a foul ball lands given contact-point data from Statcast.

    Parameters
    ----------
    contact_{x,y}_ft : float
        Contact point in field coordinates (feet from home plate).
        x positive = right/1B side; y positive = toward CF.
    exit_velocity_mph : float
        Ball speed off the bat in mph.
    launch_angle_deg : float
        Vertical angle in degrees (0 = level, 45 = steep up).
    spray_angle_deg : float
        Horizontal angle in degrees (0 = toward CF, ±90 = foul lines,
        >90 = behind plate toward backstop).
    stadium_id : str
        Stadium identifier for altitude lookup.
    temp_f : float
        Game-day temperature in Fahrenheit.
    C_d : float, optional
        Override drag coefficient. Defaults to settings.drag_coefficient.

    Returns
    -------
    TrajectoryResult with landing coordinates in feet.
    """
    altitude_ft = STADIUM_ALTITUDES_FT.get(stadium_id, 0.0)
    rho = air_density_kg_m3(altitude_ft=altitude_ft, temp_f=temp_f)
    drag = C_d if C_d is not None else settings.drag_coefficient

    return integrate_trajectory(
        contact_x_ft=contact_x_ft,
        contact_y_ft=contact_y_ft,
        contact_z_ft=settings.contact_height_ft,
        exit_velocity_mph=exit_velocity_mph,
        launch_angle_deg=launch_angle_deg,
        spray_angle_deg=spray_angle_deg,
        rho=rho,
        C_d=drag,
    )


def estimate_landing_from_row(row: pd.Series, stadium_id: str) -> Optional[dict]:
    """
    Estimate landing for a single foul event row from the cleaned DataFrame.
    Returns a dict suitable for building a results DataFrame, or None if estimation fails.
    """
    try:
        result = estimate_landing(
            contact_x_ft=row["contact_x_ft"],
            contact_y_ft=row["contact_y_ft"],
            exit_velocity_mph=row["exit_velocity"],
            launch_angle_deg=row["launch_angle"],
            spray_angle_deg=row["spray_angle"],
            stadium_id=stadium_id,
        )
        return {
            "event_id": row["event_id"],
            "landing_x_ft": result.landing_x_ft,
            "landing_y_ft": result.landing_y_ft,
            "landing_z_ft": result.landing_z_ft,
            "flight_time_s": result.flight_time_s,
            "max_height_ft": result.max_height_ft,
            "out_of_bounds": result.out_of_bounds,
            "landed": result.landed,
        }
    except Exception as e:
        logger.debug(f"Trajectory estimation failed for event {row.get('event_id')}: {e}")
        return None
