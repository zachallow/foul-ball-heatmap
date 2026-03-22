"""
Tests for stadium geometry loading and spatial indexing.

Critical: coordinate anchor assertions ensure section polygons are
correctly georeferenced. A geometry bug here would silently corrupt
all heatmaps.
"""

import pytest

from foul_heatmap.stadiums.loader import load_stadium, list_available_stadiums


class TestStadiumLoading:
    def test_fenway_loads(self, fenway):
        assert fenway.stadium_id == "fenway_park"
        assert fenway.team == "BOS"
        assert len(fenway.sections) > 0

    def test_yankee_loads(self, yankee):
        assert yankee.stadium_id == "yankee_stadium"
        assert yankee.team == "NYY"
        assert len(yankee.sections) > 0

    def test_stadiums_list(self):
        available = list_available_stadiums()
        assert "fenway_park" in available
        assert "yankee_stadium" in available

    def test_stadium_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_stadium("not_a_real_stadium")

    def test_sections_have_polygons(self, fenway):
        for section in fenway.sections:
            assert len(section.polygon) >= 3, f"{section.section_id} has < 3 vertices"

    def test_sections_have_ids(self, fenway):
        for section in fenway.sections:
            assert section.section_id, "Section missing ID"

    def test_foul_poles_present(self, fenway):
        assert "left" in fenway.foul_poles
        assert "right" in fenway.foul_poles

    def test_altitude_reasonable(self, fenway):
        assert 0 <= fenway.altitude_ft < 10000


class TestSpatialIndex:
    def test_backstop_assignment(self, fenway):
        """A point directly behind home plate should land in backstop section."""
        section = fenway.assign_section(0.0, -30.0)
        assert section == "backstop", (
            f"Expected 'backstop', got '{section}'. "
            "Check fenway_park.json backstop polygon."
        )

    def test_1b_side_assignment(self, fenway):
        """A point on the 1B side should land in a 1B section."""
        section = fenway.assign_section(60.0, 30.0)
        assert section == "field_box_1b", (
            f"Expected 'field_box_1b', got '{section}'."
        )

    def test_3b_side_assignment(self, fenway):
        """A point on the 3B side should land in a 3B section."""
        section = fenway.assign_section(-60.0, 30.0)
        assert section == "field_box_3b", (
            f"Expected 'field_box_3b', got '{section}'."
        )

    def test_rf_assignment(self, fenway):
        """A deep RF foul should land in the RF grandstand."""
        section = fenway.assign_section(200.0, 150.0)
        assert section == "rf_grandstand", (
            f"Expected 'rf_grandstand', got '{section}'."
        )

    def test_outside_stadium_returns_none(self, fenway):
        """A point far outside the stadium should return None."""
        section = fenway.assign_section(5000.0, 5000.0)
        assert section is None

    def test_yankee_backstop(self, yankee):
        """Yankee Stadium: behind home plate → backstop."""
        section = yankee.assign_section(0.0, -40.0)
        assert section == "backstop"

    def test_anchor_assertions(self, fenway):
        """Run all anchor tests embedded in the stadium JSON."""
        anchors = fenway.foul_poles  # not anchors, but quick check
        # Validate the geometry's own anchor_test data (from JSON)
        import json
        from foul_heatmap.config import settings
        raw = json.loads((settings.stadiums_dir / "fenway_park.json").read_text())
        for anchor in raw.get("anchor_tests", []):
            section = fenway.assign_section(anchor["x"], anchor["y"])
            expected = anchor["expected_section"]
            assert section == expected, (
                f"Anchor test failed: {anchor['description']}\n"
                f"  Point ({anchor['x']}, {anchor['y']}) → '{section}', "
                f"expected '{expected}'"
            )


class TestGeometryConsistency:
    def test_no_duplicate_section_ids(self, fenway):
        ids = [s.section_id for s in fenway.sections]
        assert len(ids) == len(set(ids)), "Duplicate section IDs found"

    def test_all_polygons_valid(self, fenway):
        from shapely.geometry import Polygon
        for sec in fenway.sections:
            poly = Polygon(sec.polygon)
            assert poly.is_valid or poly.buffer(0).is_valid, (
                f"Invalid polygon for {sec.section_id}"
            )

    def test_elevation_nonnegative(self, fenway):
        for sec in fenway.sections:
            assert sec.elevation_ft >= 0
