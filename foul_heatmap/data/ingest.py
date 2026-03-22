"""
Pull foul ball data from Statcast via pybaseball.

Strategy:
  - Full historical pull: 2015-present (run once, takes several hours)
  - Incremental pull: append recent days during the season
  - The output is raw DataFrames, cleaning is handled by clean.py
"""

import logging
from datetime import date, timedelta
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Statcast data availability starts mid-2015
STATCAST_START_DATE = date(2015, 4, 5)


def pull_statcast_range(
    start_dt: str,
    end_dt: str,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Pull all Statcast pitches between start_dt and end_dt.
    Dates are strings "YYYY-MM-DD".

    Note: pybaseball pulls are slow for long date ranges.
    For a full historical pull, use pull_full_history() which
    chunks by season to avoid timeouts.
    """
    try:
        import pybaseball as pb
        pb.cache.enable()
    except ImportError:
        raise ImportError("pybaseball is required: pip install pybaseball")

    if verbose:
        logger.info(f"Pulling Statcast data from {start_dt} to {end_dt}")

    df = pb.statcast(start_dt=start_dt, end_dt=end_dt, verbose=verbose)

    if df is None or df.empty:
        logger.warning(f"No data returned for {start_dt} to {end_dt}")
        return pd.DataFrame()

    return df


def pull_season(year: int, verbose: bool = True) -> pd.DataFrame:
    """Pull all Statcast data for a single MLB season."""
    start = f"{year}-03-20"
    end = f"{year}-11-05"
    logger.info(f"Pulling season {year}")
    return pull_statcast_range(start, end, verbose=verbose)


def pull_full_history(
    start_year: int = 2015,
    end_year: Optional[int] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Pull all Statcast data from start_year to end_year (inclusive).
    Chunks by season to manage memory and avoid timeouts.
    """
    if end_year is None:
        end_year = date.today().year

    frames = []
    for year in range(start_year, end_year + 1):
        try:
            df = pull_season(year, verbose=verbose)
            if not df.empty:
                frames.append(df)
                logger.info(f"  Season {year}: {len(df):,} pitches")
        except Exception as e:
            logger.error(f"  Season {year} failed: {e}")

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def pull_recent_days(days: int = 7, verbose: bool = True) -> pd.DataFrame:
    """Pull the last N days of Statcast data (for incremental updates)."""
    end = date.today()
    start = end - timedelta(days=days)
    return pull_statcast_range(
        start.strftime("%Y-%m-%d"),
        end.strftime("%Y-%m-%d"),
        verbose=verbose,
    )


def pull_game(game_pk: int) -> pd.DataFrame:
    """Pull all pitch data for a specific game by game_pk."""
    try:
        import pybaseball as pb
        return pb.statcast_single_game(game_pk)
    except ImportError:
        raise ImportError("pybaseball is required: pip install pybaseball")


def get_game_lineup(game_pk: int) -> dict:
    """
    Pull lineup and pitcher information for a game from the MLB Stats API.
    Returns dict with keys: 'home_batting_order', 'away_batting_order',
    'home_starter_id', 'away_starter_id'.
    """
    try:
        import statsapi
    except ImportError:
        raise ImportError("MLB-StatsAPI is required: pip install MLB-StatsAPI")

    boxscore = statsapi.boxscore_data(game_pk)

    def extract_lineup(team_data: dict) -> list[int]:
        batters = team_data.get("batters", [])
        return [b for b in batters if b != 0]

    home = boxscore.get("home", {})
    away = boxscore.get("away", {})

    return {
        "home_batting_order": extract_lineup(home),
        "away_batting_order": extract_lineup(away),
        "home_starter_id": home.get("pitchers", [None])[0],
        "away_starter_id": away.get("pitchers", [None])[0],
    }
