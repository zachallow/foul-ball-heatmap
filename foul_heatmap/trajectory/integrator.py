"""
Numerical integration of baseball flight ODE.

Uses scipy solve_ivp with RK45 (adaptive step size), which is accurate
and fast enough for our use case (~5ms per trajectory).
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.integrate import solve_ivp

from foul_heatmap.trajectory.physics import (
    FT_TO_M,
    M_TO_FT,
    GRAVITY_M_S2,
    ode_rhs,
    initial_velocity_ms,
)


@dataclass
class TrajectoryResult:
    """Result of a single trajectory integration."""
    landed: bool            # True if ball reached z <= 0 within the stadium
    landing_x_ft: float     # Landing x coordinate in feet
    landing_y_ft: float     # Landing y coordinate in feet
    landing_z_ft: float     # Landing z coordinate in feet (> 0 if hit a wall/seat)
    flight_time_s: float    # Time of flight in seconds
    max_height_ft: float    # Peak height above ground in feet
    out_of_bounds: bool     # True if ball exited the stadium bounding box


def integrate_trajectory(
    contact_x_ft: float,
    contact_y_ft: float,
    contact_z_ft: float,
    exit_velocity_mph: float,
    launch_angle_deg: float,
    spray_angle_deg: float,
    rho: float,
    C_d: float,
    max_time_s: float = 8.0,
    stadium_bounds_ft: Optional[tuple[float, float, float, float]] = None,
) -> TrajectoryResult:
    """
    Integrate a baseball trajectory from contact point to landing.

    Parameters
    ----------
    contact_{x,y,z}_ft : float
        Contact point in field coordinates (feet).
    exit_velocity_mph : float
        Ball speed off the bat in mph.
    launch_angle_deg : float
        Vertical launch angle in degrees.
    spray_angle_deg : float
        Horizontal spray angle in degrees (0=CF, ±90=foul lines, >90=backstop).
    rho : float
        Air density in kg/m³.
    C_d : float
        Drag coefficient.
    max_time_s : float
        Maximum integration time before declaring "out of bounds".
    stadium_bounds_ft : tuple (x_min, x_max, y_min, y_max)
        Optional bounding box; ball outside is flagged as out_of_bounds.

    Returns
    -------
    TrajectoryResult
    """
    # Convert to SI
    x0 = contact_x_ft * FT_TO_M
    y0 = contact_y_ft * FT_TO_M
    z0 = contact_z_ft * FT_TO_M

    vx0, vy0, vz0 = initial_velocity_ms(exit_velocity_mph, launch_angle_deg, spray_angle_deg)

    state0 = [x0, y0, z0, vx0, vy0, vz0]

    # Event: ball hits ground (z = 0)
    def hit_ground(t, state, rho, C_d):
        return state[2]  # z coordinate
    hit_ground.terminal = True
    hit_ground.direction = -1  # only trigger on downward crossing

    sol = solve_ivp(
        fun=ode_rhs,
        t_span=(0.0, max_time_s),
        y0=state0,
        args=(rho, C_d),
        method="RK45",
        events=hit_ground,
        rtol=1e-4,
        atol=1e-6,
        dense_output=False,
    )

    # Extract landing point
    if sol.t_events[0].size > 0:
        # Ball hit the ground
        t_land = sol.t_events[0][0]
        x_land, y_land, z_land = (
            sol.y_events[0][0][0],
            sol.y_events[0][0][1],
            sol.y_events[0][0][2],
        )
        landed = True
        out_of_bounds = False
    else:
        # Integration ended without hitting ground (max_time reached)
        x_land = sol.y[0, -1]
        y_land = sol.y[1, -1]
        z_land = sol.y[2, -1]
        t_land = sol.t[-1]
        landed = False
        out_of_bounds = True

    # Convert back to feet
    lx_ft = x_land * M_TO_FT
    ly_ft = y_land * M_TO_FT
    lz_ft = z_land * M_TO_FT

    # Check stadium bounds
    if stadium_bounds_ft is not None:
        x_min, x_max, y_min, y_max = stadium_bounds_ft
        if not (x_min <= lx_ft <= x_max and y_min <= ly_ft <= y_max):
            out_of_bounds = True

    # Peak height
    max_height_m = float(np.max(sol.y[2]))
    max_height_ft = max_height_m * M_TO_FT

    return TrajectoryResult(
        landed=landed,
        landing_x_ft=lx_ft,
        landing_y_ft=ly_ft,
        landing_z_ft=lz_ft,
        flight_time_s=t_land,
        max_height_ft=max_height_ft,
        out_of_bounds=out_of_bounds,
    )
