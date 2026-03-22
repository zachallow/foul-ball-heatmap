"""
Pydantic request/response models for the FastAPI service.
"""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------
# Request models
# --------------------------------------------------------------------------

class BatterInput(BaseModel):
    batter_id: int = Field(..., description="Statcast player ID")
    stand: str = Field(..., description="Batting hand: 'L' or 'R'", pattern="^[LR]$")


class PitcherSegmentInput(BaseModel):
    pitcher_id: int = Field(..., description="Statcast player ID")
    p_throws: str = Field(..., description="Pitching hand: 'L' or 'R'", pattern="^[LR]$")
    start_inning: int = Field(..., ge=1, le=18)
    end_inning: int = Field(..., ge=1, le=18)
    pitch_types: list[str] = Field(default_factory=list, description="Expected pitch type codes")


class WeatherInput(BaseModel):
    temp_f: float = Field(default=72.0, ge=20, le=110, description="Temperature in °F")
    wind_speed_mph: float = Field(default=0.0, ge=0, le=60)
    wind_direction_deg: float = Field(default=0.0, description="Wind direction in degrees from home plate")


class HeatmapRequest(BaseModel):
    game_pk: Optional[int] = Field(
        None,
        description="MLB game ID. If provided, lineup and stadium are auto-fetched.",
    )
    stadium_id: str = Field(..., description="Stadium identifier, e.g. 'fenway_park'")
    batting_order: list[BatterInput] = Field(
        default_factory=list,
        description="9-batter lineup (required if game_pk not provided)",
    )
    rotation: list[PitcherSegmentInput] = Field(
        default_factory=list,
        description="Pitching rotation plan (required if game_pk not provided)",
    )
    weather: Optional[WeatherInput] = None
    format: str = Field(
        default="json",
        description="Output format: 'json', 'png', or 'html'",
        pattern="^(json|png|html)$",
    )
    include_confidence_intervals: bool = Field(
        default=False,
        description="Compute 90% bootstrap confidence intervals (slower)",
    )
    current_season: Optional[int] = Field(
        None,
        description="Season year for recency weighting. Defaults to current year.",
    )


# --------------------------------------------------------------------------
# Response models
# --------------------------------------------------------------------------

class SectionProbability(BaseModel):
    section_id: str
    name: str
    tier: str
    probability: float
    probability_pct: str
    ci_90: Optional[dict] = None


class HeatmapResponse(BaseModel):
    stadium_id: str
    stadium_name: str
    sections: list[SectionProbability]
    metadata: dict
    generated_at: datetime = Field(default_factory=datetime.utcnow)


class StadiumSummary(BaseModel):
    stadium_id: str
    name: str
    team: str
    altitude_ft: float
    capacity: int
    n_sections: int


class SectionDetail(BaseModel):
    section_id: str
    name: str
    tier: str
    elevation_ft: float
    capacity: int
    tags: list[str]
    polygon: list[list[float]]
