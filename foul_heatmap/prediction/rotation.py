"""
Pitcher rotation and bullpen modeling.

Maps each projected inning of a game to the expected pitcher,
allowing the at-bat predictor to use the correct pitcher per inning.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PitcherSegment:
    """A single pitcher's expected time span in the game."""
    pitcher_id: int
    p_throws: str           # "L" or "R"
    start_inning: int       # Inclusive
    end_inning: int         # Inclusive
    pitch_types: list[str] = field(default_factory=list)  # Expected pitch types


@dataclass
class RotationPlan:
    """The full pitching plan for one team in a game."""
    segments: list[PitcherSegment]

    def pitcher_for_inning(self, inning: int) -> Optional[PitcherSegment]:
        """Return the pitcher segment active in the given inning."""
        for seg in self.segments:
            if seg.start_inning <= inning <= seg.end_inning:
                return seg
        # Fall back to last segment if inning exceeds plan
        return self.segments[-1] if self.segments else None

    @classmethod
    def starter_only(
        cls,
        pitcher_id: int,
        p_throws: str,
        pitch_types: Optional[list[str]] = None,
        innings: int = 9,
    ) -> "RotationPlan":
        """Simple plan: one starter goes the full game."""
        return cls(
            segments=[
                PitcherSegment(
                    pitcher_id=pitcher_id,
                    p_throws=p_throws,
                    start_inning=1,
                    end_inning=innings,
                    pitch_types=pitch_types or [],
                )
            ]
        )

    @classmethod
    def from_list(cls, segments: list[dict]) -> "RotationPlan":
        """
        Build from a list of segment dicts (for API input).

        Each dict should have: pitcher_id, p_throws, start_inning,
        end_inning, and optionally pitch_types.
        """
        return cls(
            segments=[
                PitcherSegment(
                    pitcher_id=s["pitcher_id"],
                    p_throws=s["p_throws"],
                    start_inning=s["start_inning"],
                    end_inning=s["end_inning"],
                    pitch_types=s.get("pitch_types", []),
                )
                for s in segments
            ]
        )


# --------------------------------------------------------------------------
# Projected at-bat distribution
# --------------------------------------------------------------------------

def project_at_bats(
    batting_order: list[dict],
    rotation: RotationPlan,
    total_innings: int = 9,
    avg_pa_per_inning: float = 3.5,
) -> list[dict]:
    """
    Generate a projected list of plate appearances for a game.

    Each PA dict has: batter_id, stand, pitcher_id, p_throws,
    pitch_types, inning, pa_number.

    Parameters
    ----------
    batting_order : list of {batter_id, stand} dicts (9 batters).
    rotation : RotationPlan for the opposing pitcher.
    total_innings : Total innings to project (default 9).
    avg_pa_per_inning : Average plate appearances per inning.

    Returns
    -------
    List of PA dicts, one per projected plate appearance.
    """
    plate_appearances = []
    pa_num = 0
    order_idx = 0

    for inning in range(1, total_innings + 1):
        n_pa_this_inning = round(avg_pa_per_inning)
        pitcher = rotation.pitcher_for_inning(inning)

        for _ in range(n_pa_this_inning):
            batter = batting_order[order_idx % len(batting_order)]
            plate_appearances.append({
                "pa_number": pa_num,
                "inning": inning,
                "batter_id": batter["batter_id"],
                "stand": batter.get("stand", "R"),
                "pitcher_id": pitcher.pitcher_id if pitcher else 0,
                "p_throws": pitcher.p_throws if pitcher else "R",
                "pitch_types": pitcher.pitch_types if pitcher else [],
            })
            order_idx += 1
            pa_num += 1

    return plate_appearances
