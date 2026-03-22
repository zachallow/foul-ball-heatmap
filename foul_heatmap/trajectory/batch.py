"""
Batch trajectory estimation for all historical foul events.

Run this once to pre-compute landing estimates for all events in the
foul_events.parquet store. Results are cached in landing_estimates.parquet.

Usage:
    python scripts/backfill_trajectories.py
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm

from foul_heatmap.config import settings
from foul_heatmap.data.store import load_foul_events, save_landing_estimates
from foul_heatmap.trajectory.estimator import estimate_landing_from_row

logger = logging.getLogger(__name__)


def batch_estimate(
    foul_events: pd.DataFrame,
    stadium_id: str = "fenway_park",
    resume: bool = True,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Estimate landing locations for all events in foul_events.

    Parameters
    ----------
    foul_events : DataFrame
        Cleaned foul events (from foul_events.parquet).
    stadium_id : str
        Stadium for altitude lookup. For a global backfill, this is used as
        the default; events with home_team can be mapped to stadium later.
    resume : bool
        If True and output_path exists, skip already-computed events.
    output_path : Path, optional
        Where to save results. Defaults to settings.landing_estimates_path.

    Returns
    -------
    DataFrame with columns: event_id, landing_x_ft, landing_y_ft, landing_z_ft,
    flight_time_s, max_height_ft, out_of_bounds, landed
    """
    output_path = output_path or settings.landing_estimates_path

    # Resume: skip events already computed
    if resume and output_path.exists():
        existing = pd.read_parquet(output_path)
        done_ids = set(existing["event_id"])
        todo = foul_events[~foul_events["event_id"].isin(done_ids)]
        logger.info(
            f"Resuming: {len(done_ids):,} already done, {len(todo):,} remaining"
        )
    else:
        existing = pd.DataFrame()
        todo = foul_events

    if todo.empty:
        logger.info("All events already estimated.")
        return existing if not existing.empty else pd.DataFrame()

    results = []
    failed = 0

    for _, row in tqdm(todo.iterrows(), total=len(todo), desc="Estimating trajectories"):
        # Use the home_team to look up stadium if available
        sid = _team_to_stadium(row.get("home_team", "")) or stadium_id
        result = estimate_landing_from_row(row, sid)
        if result is not None:
            results.append(result)
        else:
            failed += 1

    logger.info(f"Completed: {len(results):,} estimated, {failed:,} failed/skipped")

    if not results:
        return existing if not existing.empty else pd.DataFrame()

    new_df = pd.DataFrame(results)

    # Merge with existing if resuming
    if not existing.empty:
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    save_landing_estimates(combined, output_path)
    return combined


# --------------------------------------------------------------------------
# Team → stadium mapping
# --------------------------------------------------------------------------

_TEAM_TO_STADIUM: dict[str, str] = {
    "BOS": "fenway_park",
    "NYY": "yankee_stadium",
    "LAD": "dodger_stadium",
    "SF":  "oracle_park",
    "CHC": "wrigley_field",
    "CWS": "guaranteed_rate_field",
    "CIN": "great_american_ball_park",
    "CLE": "progressive_field",
    "DET": "comerica_park",
    "HOU": "minute_maid_park",
    "KC":  "kauffman_stadium",
    "LAA": "angel_stadium",
    "SD":  "petco_park",
    "SEA": "t_mobile_park",
    "TEX": "globe_life_field",
    "COL": "coors_field",
    "ARI": "chase_field",
    "STL": "busch_stadium",
    "MIL": "american_family_field",
    "PIT": "pnc_park",
    "PHI": "citizens_bank_park",
    "WSH": "nationals_park",
    "BAL": "camden_yards",
    "TB":  "tropicana_field",
    "TOR": "rogers_centre",
    "MIA": "loanDepot_park",
    "NYM": "citi_field",
    "ATL": "truist_park",
    "MIN": "target_field",
    "OAK": "oakland_coliseum",
}


def _team_to_stadium(home_team: str) -> Optional[str]:
    return _TEAM_TO_STADIUM.get(home_team.upper() if home_team else "")
