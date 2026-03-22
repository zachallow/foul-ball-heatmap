"""
Baseball flight physics: projectile motion with aerodynamic drag.

Reference: Alan Nathan, "The Physics of Baseball" (UIUC)
           https://baseball.physics.illinois.edu/

Coordinate system (all in METERS, SI units internally):
  x  →  positive toward right field / first base side
  y  →  positive toward center field (away from home plate)
  z  →  positive upward

All public-facing functions accept/return feet and mph for convenience.
"""

import math
import numpy as np

# Baseball physical constants (SI)
BASEBALL_MASS_KG = 0.14515       # 5.125 oz
BASEBALL_RADIUS_M = 0.03683      # 2.9 inch diameter / 2
BASEBALL_AREA_M2 = math.pi * BASEBALL_RADIUS_M ** 2
DRAG_COEFFICIENT = 0.35          # Typical value per Nathan; tune via calibration
GRAVITY_M_S2 = 9.80665

# Conversion factors
MPH_TO_M_S = 0.44704
FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M


def initial_velocity_ms(
    exit_velocity_mph: float,
    launch_angle_deg: float,
    spray_angle_deg: float,
) -> tuple[float, float, float]:
    """
    Convert exit velocity + angles into (vx, vy, vz) in m/s.

    Spray angle convention (matching Statcast):
      0°   = straight toward center field
      +45° = toward right field (pull for LHB, oppo for RHB)
      -45° = toward left field  (pull for RHB, oppo for LHB)
      ±90° = along the foul lines
      >90° = behind the plate (backward fouls to backstop)

    Launch angle:
      0°  = ball hit level (parallel to ground)
      45° = 45° upward
      -10° = ground ball / chop
    """
    v_ms = exit_velocity_mph * MPH_TO_M_S
    la_rad = math.radians(launch_angle_deg)
    sa_rad = math.radians(spray_angle_deg)

    v_horizontal = v_ms * math.cos(la_rad)
    vx = v_horizontal * math.sin(sa_rad)
    vy = v_horizontal * math.cos(sa_rad)
    vz = v_ms * math.sin(la_rad)

    return vx, vy, vz


def drag_deceleration_m_s2(
    vx: float, vy: float, vz: float,
    rho: float,
    C_d: float = DRAG_COEFFICIENT,
) -> tuple[float, float, float]:
    """
    Compute aerodynamic drag deceleration vector in m/s².
    Drag acts opposite to velocity direction.
    """
    v_sq = vx**2 + vy**2 + vz**2
    if v_sq < 1e-9:
        return 0.0, 0.0, 0.0

    v = math.sqrt(v_sq)
    a_drag_mag = 0.5 * rho * C_d * BASEBALL_AREA_M2 * v_sq / BASEBALL_MASS_KG

    ax = -a_drag_mag * vx / v
    ay = -a_drag_mag * vy / v
    az = -a_drag_mag * vz / v

    return ax, ay, az


def ode_rhs(t: float, state: list[float], rho: float, C_d: float) -> list[float]:
    """
    ODE right-hand side for baseball flight.

    state = [x, y, z, vx, vy, vz]  (all SI: meters, m/s)
    returns d/dt(state) = [vx, vy, vz, ax, ay, az]
    """
    x, y, z, vx, vy, vz = state
    ax_drag, ay_drag, az_drag = drag_deceleration_m_s2(vx, vy, vz, rho, C_d)

    ax = ax_drag
    ay = ay_drag
    az = az_drag - GRAVITY_M_S2

    return [vx, vy, vz, ax, ay, az]
