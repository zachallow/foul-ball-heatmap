"""
Stratification hierarchy for selecting historical foul events per matchup.

Fallback levels (most specific to least):
  1. Exact batter_id + pitcher_id
  2. batter_id + pitcher handedness (p_throws)
  3. batter_id only
  4. Batter handedness bucket (stand + p_throws)
  5. League-average for batter/pitcher handedness combo
"""

import logging
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

import pandas as pd

from foul_heatmap.config import settings
from foul_heatmap.data.store import (
    get_batter_events,
    get_handedness_pool,
    get_matchup_events,
    load_foul_events,
)

logger = logging.getLogger(__name__)


class StratLevel(IntEnum):
    EXACT_MATCHUP = 1
    BATTER_VS_HAND = 2
    BATTER_ONLY = 3
    HANDEDNESS_BUCKET = 4
    LEAGUE_AVERAGE = 5


@dataclass
class MatchupPool:
    events: pd.DataFrame
    level: StratLevel
    batter_id: int
    pitcher_id: Optional[int]
    n_events: int


def get_event_pool(
    batter_id: int,
    pitcher_id: int,
    stand: str,
    p_throws: str,
    min_events: Optional[int] = None,
) -> MatchupPool:
    """
    Return the most specific event pool available for a batter-pitcher matchup.

    Falls through the stratification hierarchy until enough events are found.

    Parameters
    ----------
    batter_id : int
        Statcast batter player ID.
    pitcher_id : int
        Statcast pitcher player ID.
    stand : str
        Batter handedness ("L" or "R").
    p_throws : str
        Pitcher handedness ("L" or "R").
    min_events : int
        Minimum events required before accepting a pool. Defaults to
        settings.min_events_for_matchup.

    Returns
    -------
    MatchupPool with the selected events and level used.
    """
    min_n = min_events if min_events is not None else settings.min_events_for_matchup

    # Level 1: Exact matchup
    try:
        df = get_matchup_events(batter_id, pitcher_id)
        if len(df) >= min_n:
            logger.debug(f"Matchup pool L1: {len(df)} events")
            return MatchupPool(df, StratLevel.EXACT_MATCHUP, batter_id, pitcher_id, len(df))
    except FileNotFoundError:
        pass

    # Level 2: Batter vs pitcher handedness
    try:
        df = get_batter_events(batter_id, p_throws=p_throws)
        if len(df) >= min_n:
            logger.debug(f"Matchup pool L2: {len(df)} events (batter vs {p_throws})")
            return MatchupPool(df, StratLevel.BATTER_VS_HAND, batter_id, None, len(df))
    except FileNotFoundError:
        pass

    # Level 3: Batter only
    try:
        df = get_batter_events(batter_id)
        if len(df) >= min_n:
            logger.debug(f"Matchup pool L3: {len(df)} events (batter only)")
            return MatchupPool(df, StratLevel.BATTER_ONLY, batter_id, None, len(df))
    except FileNotFoundError:
        pass

    # Level 4: Handedness bucket
    try:
        df = get_handedness_pool(stand, p_throws)
        if len(df) >= min_n:
            logger.debug(f"Matchup pool L4: {len(df)} events (hand bucket {stand} vs {p_throws})")
            return MatchupPool(df, StratLevel.HANDEDNESS_BUCKET, batter_id, None, len(df))
    except FileNotFoundError:
        pass

    # Level 5: League average (all events)
    try:
        df = load_foul_events()
        logger.debug(f"Matchup pool L5: {len(df)} events (league average)")
        return MatchupPool(df, StratLevel.LEAGUE_AVERAGE, batter_id, None, len(df))
    except FileNotFoundError:
        logger.error("No foul events found. Run: python scripts/backfill_trajectories.py")
        return MatchupPool(pd.DataFrame(), StratLevel.LEAGUE_AVERAGE, batter_id, None, 0)
