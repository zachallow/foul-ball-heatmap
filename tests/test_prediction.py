"""
Tests for prediction model (matchup stratification, weighting, KDE, game-level).
"""

import numpy as np
import pytest

from foul_heatmap.prediction.weighting import (
    recency_weights,
    pitch_type_weights,
    combined_weights,
    DEFAULT_COUNT_DISTRIBUTION,
)
from foul_heatmap.prediction.kde import fit_kde, sample_kde
from foul_heatmap.prediction.rotation import RotationPlan, project_at_bats
from foul_heatmap.prediction.game import predict_game_demo
from foul_heatmap.heatmap.aggregator import build_section_heatmap


# --------------------------------------------------------------------------
# Weighting
# --------------------------------------------------------------------------

class TestRecencyWeights:
    def _make_events(self, seasons):
        import pandas as pd
        return pd.DataFrame({"season": seasons})

    def test_current_season_gets_max_weight(self):
        events = self._make_events([2025, 2024, 2023])
        w = recency_weights(events, current_season=2025, half_life_seasons=2.0)
        assert w[0] > w[1] > w[2], "More recent events should weigh more"

    def test_weight_at_half_life(self):
        """Event from 2 seasons ago should have weight ~0.5 (half-life=2)."""
        events = self._make_events([2023])
        w = recency_weights(events, current_season=2025, half_life_seasons=2.0)
        assert abs(w[0] - 0.5) < 0.01

    def test_no_season_column(self):
        import pandas as pd
        events = pd.DataFrame({"other_col": [1, 2, 3]})
        w = recency_weights(events, current_season=2025)
        assert np.all(w == 1.0)


class TestPitchTypeWeights:
    def _make_events(self, pitch_types):
        import pandas as pd
        return pd.DataFrame({"pitch_type": pitch_types})

    def test_matching_pitch_family_upweighted(self):
        events = self._make_events(["FF", "SL"])
        w = pitch_type_weights(events, target_pitch_types=["FF", "SI"])
        assert w[0] > w[1], "Fastball event should weigh more when targeting fastball"

    def test_no_target_all_equal(self):
        events = self._make_events(["FF", "SL", "CH"])
        w = pitch_type_weights(events, target_pitch_types=None)
        assert np.all(w == 1.0)


class TestCombinedWeights:
    def _make_events(self, n=10):
        import pandas as pd
        return pd.DataFrame({
            "season": [2025] * n,
            "pitch_type": ["FF"] * n,
            "balls": [0] * n,
            "strikes": [0] * n,
        })

    def test_weights_sum_to_one(self):
        events = self._make_events(10)
        w = combined_weights(events, current_season=2025)
        assert abs(w.sum() - 1.0) < 1e-9

    def test_empty_events(self):
        import pandas as pd
        events = pd.DataFrame()
        w = combined_weights(events, current_season=2025)
        assert len(w) == 0


# --------------------------------------------------------------------------
# KDE
# --------------------------------------------------------------------------

class TestKDE:
    def test_fit_returns_kde(self, rng):
        x = rng.normal(50, 30, 100)
        y = rng.normal(-20, 25, 100)
        kde = fit_kde(x, y)
        assert kde is not None

    def test_too_few_points(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([1.0, 2.0, 3.0])
        kde = fit_kde(x, y)
        assert kde is None

    def test_sample_shape(self, rng):
        x = rng.normal(50, 30, 100)
        y = rng.normal(-20, 25, 100)
        kde = fit_kde(x, y)
        sx, sy = sample_kde(kde, n_samples=200, rng=rng)
        assert len(sx) == 200
        assert len(sy) == 200

    def test_samples_near_source(self, rng):
        """Samples should be centered near the input distribution."""
        x = rng.normal(100, 5, 500)
        y = rng.normal(50, 5, 500)
        kde = fit_kde(x, y)
        sx, sy = sample_kde(kde, n_samples=1000, rng=rng)
        assert 70 < np.mean(sx) < 130, "Sample x center should be near 100"
        assert 20 < np.mean(sy) < 80, "Sample y center should be near 50"

    def test_weighted_kde(self, rng):
        """Weighted KDE should shift distribution toward upweighted points."""
        x = np.concatenate([rng.normal(0, 10, 200), rng.normal(200, 10, 50)])
        y = np.concatenate([rng.normal(0, 10, 200), rng.normal(0, 10, 50)])  # non-degenerate y
        # Heavily upweight the second cluster (x~200)
        weights = np.array([0.01] * 200 + [1.0] * 50)
        kde = fit_kde(x, y, weights=weights)
        assert kde is not None, "KDE fitting should succeed with non-degenerate data"
        sx, _ = sample_kde(kde, n_samples=500, rng=rng)
        # Mean should be pulled toward the upweighted cluster
        assert np.mean(sx) > 50, "Weighted KDE should shift toward x=200 cluster"


# --------------------------------------------------------------------------
# Rotation plan
# --------------------------------------------------------------------------

class TestRotation:
    def test_single_pitcher(self):
        plan = RotationPlan.starter_only(477132, "R", innings=9)
        for inning in range(1, 10):
            seg = plan.pitcher_for_inning(inning)
            assert seg is not None
            assert seg.pitcher_id == 477132

    def test_multiple_segments(self):
        plan = RotationPlan.from_list([
            {"pitcher_id": 1001, "p_throws": "R", "start_inning": 1, "end_inning": 5},
            {"pitcher_id": 1002, "p_throws": "L", "start_inning": 6, "end_inning": 9},
        ])
        assert plan.pitcher_for_inning(3).pitcher_id == 1001
        assert plan.pitcher_for_inning(7).pitcher_id == 1002

    def test_project_at_bats_count(self):
        batting_order = [{"batter_id": i, "stand": "R"} for i in range(9)]
        plan = RotationPlan.starter_only(1001, "R")
        pas = project_at_bats(batting_order, plan, total_innings=9)
        # ~3.5 PA/inning * 9 innings = ~31
        assert 27 <= len(pas) <= 36

    def test_project_at_bats_coverage(self):
        batting_order = [{"batter_id": i, "stand": "R"} for i in range(9)]
        plan = RotationPlan.starter_only(1001, "R")
        pas = project_at_bats(batting_order, plan)
        # All batters appear at least once
        batter_ids = {pa["batter_id"] for pa in pas}
        assert batter_ids == set(range(9))


# --------------------------------------------------------------------------
# Demo prediction + heatmap
# --------------------------------------------------------------------------

class TestDemoPrediction:
    def test_demo_returns_samples(self, rng):
        x, y = predict_game_demo(rng=rng)
        assert len(x) > 0
        assert len(y) == len(x)

    def test_demo_heatmap_sums_to_one(self, fenway, rng):
        x, y = predict_game_demo(stadium_id="fenway_park", rng=rng)
        heatmap = build_section_heatmap(x, y, fenway)
        assert abs(sum(heatmap.values()) - 1.0) < 0.01

    def test_demo_all_probabilities_valid(self, fenway, rng):
        x, y = predict_game_demo(stadium_id="fenway_park", rng=rng)
        heatmap = build_section_heatmap(x, y, fenway)
        for sid, prob in heatmap.items():
            assert 0.0 <= prob <= 1.0, f"Invalid probability {prob} for {sid}"

    def test_backstop_high_probability(self, fenway, rng):
        """The backstop section should receive the highest probability in the demo."""
        x, y = predict_game_demo(stadium_id="fenway_park", n_samples=10000, rng=rng)
        heatmap = build_section_heatmap(x, y, fenway)
        top_section = max(heatmap, key=heatmap.get)
        # Backstop or nearby sections should dominate
        assert top_section in {"backstop", "field_box_1b", "field_box_3b"}, (
            f"Expected backstop or nearby, got '{top_section}'"
        )
