"""
Spatial indexing and point-in-polygon assignment for stadium sections.

Uses shapely for polygon operations and STRtree for fast spatial queries.

Coordinate system (all in feet, origin at home plate):
  x positive  →  right field / first base side
  y positive  →  toward center field (away from home plate)
  z positive  →  upward (elevation)
"""

import logging
from typing import Optional, TYPE_CHECKING

from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree

if TYPE_CHECKING:
    from foul_heatmap.stadiums.loader import Stadium, StadiumSection

logger = logging.getLogger(__name__)


class StadiumGeometry:
    """
    Pre-built spatial index for a stadium's seat sections.

    The index is built once and held in memory for repeated point-in-polygon
    queries during heatmap generation.
    """

    def __init__(self, stadium: "Stadium"):
        self.stadium_id = stadium.stadium_id
        self.sections = stadium.sections

        # Build shapely polygons for each section
        self._polygons: list[Polygon] = []
        self._section_ids: list[str] = []
        self._elevations: list[float] = []

        for sec in stadium.sections:
            if len(sec.polygon) < 3:
                logger.warning(
                    f"Section {sec.section_id} has < 3 vertices, skipping"
                )
                continue
            try:
                poly = Polygon(sec.polygon)
                if not poly.is_valid:
                    poly = poly.buffer(0)  # fix self-intersections
                self._polygons.append(poly)
                self._section_ids.append(sec.section_id)
                self._elevations.append(sec.elevation_ft)
            except Exception as e:
                logger.warning(f"Could not build polygon for {sec.section_id}: {e}")

        # Build STRtree for O(log n) spatial queries
        if self._polygons:
            self._tree = STRtree(self._polygons)
        else:
            self._tree = None
            logger.warning(f"No valid polygons for stadium {self.stadium_id}")

        # Map section_id → StadiumSection for quick lookup
        self._section_map: dict[str, "StadiumSection"] = {
            s.section_id: s for s in stadium.sections
        }

    def assign_section(
        self, x_ft: float, y_ft: float, z_ft: float = 0.0
    ) -> Optional[str]:
        """
        Return the section_id of the section containing (x_ft, y_ft).

        For tiered stadiums, if the ball's z_ft is below a section's
        elevation_ft, that section is excluded (the ball landed lower).

        Returns None if the point does not fall in any section.
        """
        if self._tree is None:
            return None

        pt = Point(x_ft, y_ft)

        # Query candidates from spatial index
        candidate_indices = self._tree.query(pt)

        best_section: Optional[str] = None
        best_elev: float = -1.0

        for idx in candidate_indices:
            if idx >= len(self._polygons):
                continue
            poly = self._polygons[idx]
            elev = self._elevations[idx]

            # Check if ball's z could have reached this tier.
            # Use a 30 ft tolerance so that z=0 (unknown/ground default)
            # still allows field-level and lower-deck sections.
            if z_ft < elev - 30.0:
                # Ball landed too low to plausibly reach this tier
                continue

            if poly.contains(pt) or poly.touches(pt):
                # Among candidates, pick the section at the LOWEST elevation
                # that the ball could have reached (prefer field level over upper).
                # This avoids upper-deck sections "stealing" points when
                # the trajectory doesn't have reliable z data.
                if best_section is None or elev < best_elev:
                    best_elev = elev
                    best_section = self._section_ids[idx]

        return best_section

    def section_polygon(self, section_id: str) -> Optional[Polygon]:
        """Return the shapely Polygon for a section by ID."""
        try:
            idx = self._section_ids.index(section_id)
            return self._polygons[idx]
        except ValueError:
            return None

    def all_section_ids(self) -> list[str]:
        return list(self._section_ids)

    def validate_anchor(
        self, x_ft: float, y_ft: float, expected_section_id: str
    ) -> bool:
        """
        Assert that a known anchor point falls in the expected section.
        Used for geometry validation tests.
        """
        assigned = self.assign_section(x_ft, y_ft)
        if assigned != expected_section_id:
            logger.error(
                f"Anchor ({x_ft}, {y_ft}) → '{assigned}', expected '{expected_section_id}'"
            )
            return False
        return True
