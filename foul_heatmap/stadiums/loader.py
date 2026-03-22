"""
Load stadium geometry from JSON files into Stadium objects.
"""

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Optional

from foul_heatmap.config import settings

logger = logging.getLogger(__name__)


class StadiumSection:
    """A single seat section with its 2D ground polygon and elevation."""

    def __init__(self, data: dict):
        self.section_id: str = data["section_id"]
        self.name: str = data.get("name", self.section_id)
        self.tier: str = data.get("tier", "field_level")
        self.elevation_ft: float = data.get("elevation_ft", 0.0)
        self.capacity: int = data.get("capacity", 0)
        self.tags: list[str] = data.get("tags", [])
        # Polygon as list of (x, y) tuples in feet
        self.polygon: list[tuple[float, float]] = [
            tuple(pt) for pt in data["polygon"]
        ]


class Stadium:
    """A complete stadium with all seat sections."""

    def __init__(self, data: dict):
        self.stadium_id: str = data["stadium_id"]
        self.name: str = data["name"]
        self.team: str = data["team"]
        self.altitude_ft: float = data.get("altitude_ft", 0.0)
        self.capacity: int = data.get("capacity", 0)
        self.foul_poles: dict = data.get("foul_poles", {})
        self.sections: list[StadiumSection] = [
            StadiumSection(s) for s in data.get("sections", [])
        ]
        self._geometry = None  # lazy-loaded StadiumGeometry

    @property
    def geometry(self):
        """Lazy-load the StadiumGeometry (shapely index) for this stadium."""
        if self._geometry is None:
            from foul_heatmap.stadiums.geometry import StadiumGeometry
            self._geometry = StadiumGeometry(self)
        return self._geometry

    def assign_section(
        self, x_ft: float, y_ft: float, z_ft: float = 0.0
    ) -> Optional[str]:
        """Return the section_id for the given landing point, or None."""
        return self.geometry.assign_section(x_ft, y_ft, z_ft)


def load_stadium(stadium_id: str) -> Stadium:
    """Load a stadium by ID from the stadiums/data/ directory."""
    path = settings.stadiums_dir / f"{stadium_id}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Stadium data not found: {path}\n"
            f"Available stadiums: {list_available_stadiums()}"
        )
    with open(path) as f:
        data = json.load(f)
    return Stadium(data)


@lru_cache(maxsize=30)
def load_stadium_cached(stadium_id: str) -> Stadium:
    """Cached version of load_stadium for repeated use during a session."""
    return load_stadium(stadium_id)


def list_available_stadiums() -> list[str]:
    """Return IDs of all stadiums with JSON data files."""
    return sorted(
        p.stem for p in settings.stadiums_dir.glob("*.json")
    )
