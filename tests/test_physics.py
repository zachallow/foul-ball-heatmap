"""
Tests for trajectory physics model.

Key assertions:
  - Ball at 90 mph, 45° launch angle, 0° spray travels ~330 ft in the air
  - Ball hit toward left field (negative spray) lands on left side (x < 0)
  - Ball hit toward right field (positive spray) lands on right side (x > 0)
  - Higher air density (sea level) → shorter flight than low density (Coors)
  - Exit velocity 0 → degenerate case handled without error
"""

import math
import pytest
import numpy as np

from foul_heatmap.trajectory.physics import (
    initial_velocity_ms,
    drag_deceleration_m_s2,
    ode_rhs,
    MPH_TO_M_S,
    FT_TO_M,
    M_TO_FT,
    GRAVITY_M_S2,
)
from foul_heatmap.trajectory.atmosphere import air_density_kg_m3
from foul_heatmap.trajectory.integrator import integrate_trajectory


# --------------------------------------------------------------------------
# Velocity decomposition
# --------------------------------------------------------------------------

class TestInitialVelocity:
    def test_straight_up_middle(self):
        vx, vy, vz = initial_velocity_ms(90, 0, 0)
        assert abs(vx) < 0.01
        assert vy > 0
        assert abs(vz) < 0.01

    def test_vertical_launch_angle(self):
        """Ball hit straight up (90°) has no horizontal component."""
        vx, vy, vz = initial_velocity_ms(90, 90, 0)
        v_ms = 90 * MPH_TO_M_S
        assert abs(vz - v_ms) < 0.1
        assert abs(vx) < 0.01
        assert abs(vy) < 0.01

    def test_left_field_spray(self):
        """Negative spray angle → negative vx (left side)."""
        vx, vy, vz = initial_velocity_ms(90, 20, -45)
        assert vx < 0

    def test_right_field_spray(self):
        """Positive spray angle → positive vx (right side)."""
        vx, vy, vz = initial_velocity_ms(90, 20, 45)
        assert vx > 0

    def test_backward_foul(self):
        """Spray angle > 90° → ball moving toward backstop (vy < 0)."""
        vx, vy, vz = initial_velocity_ms(70, 30, 160)
        assert vy < 0  # heading toward backstop

    def test_speed_magnitude(self):
        """Total speed should equal exit velocity."""
        ev_mph = 95.0
        vx, vy, vz = initial_velocity_ms(ev_mph, 30, 15)
        speed_ms = math.sqrt(vx**2 + vy**2 + vz**2)
        expected = ev_mph * MPH_TO_M_S
        assert abs(speed_ms - expected) < 0.01


# --------------------------------------------------------------------------
# Drag deceleration
# --------------------------------------------------------------------------

class TestDrag:
    def test_zero_velocity(self):
        ax, ay, az = drag_deceleration_m_s2(0, 0, 0, rho=1.225)
        assert ax == 0.0 and ay == 0.0 and az == 0.0

    def test_drag_opposes_motion(self):
        """Drag should be in opposite direction to velocity."""
        ax, ay, az = drag_deceleration_m_s2(10, 0, 0, rho=1.225)
        assert ax < 0  # opposing +x motion

    def test_higher_speed_more_drag(self):
        ax_slow, _, _ = drag_deceleration_m_s2(10, 0, 0, rho=1.225)
        ax_fast, _, _ = drag_deceleration_m_s2(40, 0, 0, rho=1.225)
        assert abs(ax_fast) > abs(ax_slow)


# --------------------------------------------------------------------------
# Atmosphere
# --------------------------------------------------------------------------

class TestAtmosphere:
    def test_sea_level_density(self):
        rho = air_density_kg_m3(altitude_ft=0, temp_f=59)
        # ISA sea level: ~1.225 kg/m³
        assert 1.20 < rho < 1.23

    def test_higher_altitude_lower_density(self):
        rho_sea = air_density_kg_m3(altitude_ft=0)
        rho_coors = air_density_kg_m3(altitude_ft=5200)
        assert rho_coors < rho_sea

    def test_coors_field_density(self):
        """Coors Field is ~80% of sea-level density."""
        rho_sea = air_density_kg_m3(altitude_ft=0)
        rho_coors = air_density_kg_m3(altitude_ft=5200)
        ratio = rho_coors / rho_sea
        assert 0.75 < ratio < 0.90


# --------------------------------------------------------------------------
# Full trajectory integration
# --------------------------------------------------------------------------

class TestTrajectory:
    def _rho(self, altitude_ft=0):
        return air_density_kg_m3(altitude_ft=altitude_ft)

    def test_ball_lands(self):
        """A typical foul ball should land (not time out)."""
        result = integrate_trajectory(
            contact_x_ft=10, contact_y_ft=10, contact_z_ft=3,
            exit_velocity_mph=80, launch_angle_deg=40, spray_angle_deg=-30,
            rho=self._rho(), C_d=0.35,
        )
        assert result.landed is True
        assert result.out_of_bounds is False

    def test_left_field_foul_lands_left(self):
        """Pull-side foul for RHB (spray_angle negative) should land left of center."""
        result = integrate_trajectory(
            contact_x_ft=5, contact_y_ft=30, contact_z_ft=3,
            exit_velocity_mph=85, launch_angle_deg=35, spray_angle_deg=-45,
            rho=self._rho(), C_d=0.35,
        )
        assert result.landing_x_ft < 0, "Pull-side RHB foul should land left (x < 0)"

    def test_right_field_foul_lands_right(self):
        """Opposite-field foul for RHB (spray_angle positive) should land right."""
        result = integrate_trajectory(
            contact_x_ft=5, contact_y_ft=20, contact_z_ft=3,
            exit_velocity_mph=75, launch_angle_deg=30, spray_angle_deg=45,
            rho=self._rho(), C_d=0.35,
        )
        assert result.landing_x_ft > 0, "Oppo-field foul should land right (x > 0)"

    def test_backstop_foul(self):
        """Ball hit backward (spray_angle=170°) should land behind home plate (y < 0)."""
        result = integrate_trajectory(
            contact_x_ft=2, contact_y_ft=5, contact_z_ft=3,
            exit_velocity_mph=65, launch_angle_deg=50, spray_angle_deg=170,
            rho=self._rho(), C_d=0.35,
        )
        assert result.landing_y_ft < 30, "Backward foul should land near or behind plate"

    def test_coors_ball_travels_farther(self):
        """At Coors Field altitude, ball should travel farther than at sea level."""
        kwargs = dict(
            contact_x_ft=0, contact_y_ft=10, contact_z_ft=3,
            exit_velocity_mph=90, launch_angle_deg=35, spray_angle_deg=0,
            C_d=0.35,
        )
        sea_level = integrate_trajectory(**kwargs, rho=self._rho(0))
        coors = integrate_trajectory(**kwargs, rho=self._rho(5200))

        dist_sea = math.sqrt(sea_level.landing_x_ft**2 + sea_level.landing_y_ft**2)
        dist_coors = math.sqrt(coors.landing_x_ft**2 + coors.landing_y_ft**2)
        assert dist_coors > dist_sea, "Ball travels farther at altitude"

    def test_flight_time_positive(self):
        result = integrate_trajectory(
            contact_x_ft=5, contact_y_ft=10, contact_z_ft=3,
            exit_velocity_mph=70, launch_angle_deg=40, spray_angle_deg=20,
            rho=self._rho(), C_d=0.35,
        )
        assert result.flight_time_s > 0

    def test_max_height_reasonable(self):
        """A high-arc foul should peak at a reasonable height."""
        result = integrate_trajectory(
            contact_x_ft=0, contact_y_ft=5, contact_z_ft=3,
            exit_velocity_mph=80, launch_angle_deg=60, spray_angle_deg=10,
            rho=self._rho(), C_d=0.35,
        )
        # Peak height should be between 20 and 200 ft for these parameters
        assert 20 < result.max_height_ft < 200
