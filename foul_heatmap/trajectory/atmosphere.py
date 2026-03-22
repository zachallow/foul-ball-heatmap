"""
Atmospheric properties for trajectory simulation.

Air density affects drag force. At altitude (Coors Field = 5200 ft,
Chase Field = 1082 ft) air is thinner and balls travel farther.
"""

import math


# Standard sea-level constants
_SEA_LEVEL_PRESSURE_PA = 101325.0  # Pascals
_SEA_LEVEL_TEMP_K = 288.15         # Kelvin (15°C)
_LAPSE_RATE = 0.0065               # K/m
_GAS_CONSTANT = 287.058            # J/(kg·K) dry air
_GRAVITY = 9.80665                 # m/s²
_FT_TO_M = 0.3048


def air_density_kg_m3(altitude_ft: float = 0.0, temp_f: float = 72.0) -> float:
    """
    Return air density in kg/m³ given altitude (feet) and temperature (°F).

    Uses the International Standard Atmosphere barometric formula.
    Default temperature of 72°F is a typical game-day condition.
    """
    altitude_m = altitude_ft * _FT_TO_M
    temp_k = (temp_f - 32.0) * 5.0 / 9.0 + 273.15

    # Barometric pressure at altitude (ISA formula)
    pressure_pa = _SEA_LEVEL_PRESSURE_PA * (
        1.0 - _LAPSE_RATE * altitude_m / _SEA_LEVEL_TEMP_K
    ) ** (_GRAVITY / (_GAS_CONSTANT * _LAPSE_RATE))

    return pressure_pa / (_GAS_CONSTANT * temp_k)


# Pre-computed densities for all 30 MLB stadiums at typical game conditions
STADIUM_ALTITUDES_FT: dict[str, float] = {
    "fenway_park": 20,
    "yankee_stadium": 55,
    "dodger_stadium": 515,
    "oracle_park": 0,
    "wrigley_field": 595,
    "guaranteed_rate_field": 595,
    "great_american_ball_park": 490,
    "progressive_field": 610,
    "comerica_park": 585,
    "minute_maid_park": 43,
    "kauffman_stadium": 910,
    "angel_stadium": 160,
    "petco_park": 62,
    "t_mobile_park": 0,
    "globe_life_field": 551,
    "coors_field": 5200,    # Significant! Much lower air density
    "chase_field": 1082,
    "busch_stadium": 465,
    "american_family_field": 635,
    "pnc_park": 730,
    "citizens_bank_park": 20,
    "nationals_park": 25,
    "camden_yards": 20,
    "tropicana_field": 15,
    "rogers_centre": 300,
    "loanDepot_park": 6,
    "citi_field": 20,
    "truist_park": 1050,
    "american_family_field": 635,
    "oakland_coliseum": 25,
}
