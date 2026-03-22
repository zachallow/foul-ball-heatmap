"""
Parquet-based storage for foul events and landing estimates.
DuckDB is used for analytical queries; no server required.
"""

import logging
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from foul_heatmap.config import settings

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Foul events
# --------------------------------------------------------------------------

def save_foul_events(df: pd.DataFrame, path: Optional[Path] = None) -> None:
    """Write cleaned foul events DataFrame to Parquet."""
    path = path or settings.foul_events_path
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow")
    logger.info(f"Saved {len(df):,} foul events to {path}")


def load_foul_events(path: Optional[Path] = None) -> pd.DataFrame:
    """Load cleaned foul events from Parquet."""
    path = path or settings.foul_events_path
    if not path.exists():
        raise FileNotFoundError(
            f"Foul events not found at {path}. "
            "Run: python scripts/backfill_trajectories.py"
        )
    return pd.read_parquet(path, engine="pyarrow")


def append_foul_events(new_df: pd.DataFrame, path: Optional[Path] = None) -> None:
    """Append new foul events to existing Parquet file, deduplicating by event_id."""
    path = path or settings.foul_events_path
    if path.exists():
        existing = load_foul_events(path)
        combined = pd.concat([existing, new_df], ignore_index=True)
        combined = combined.drop_duplicates("event_id")
    else:
        combined = new_df
    save_foul_events(combined, path)
    logger.info(f"Foul events store now has {len(combined):,} records")


# --------------------------------------------------------------------------
# Landing estimates
# --------------------------------------------------------------------------

def save_landing_estimates(df: pd.DataFrame, path: Optional[Path] = None) -> None:
    """Write trajectory landing estimates to Parquet."""
    path = path or settings.landing_estimates_path
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow")
    logger.info(f"Saved {len(df):,} landing estimates to {path}")


def load_landing_estimates(path: Optional[Path] = None) -> pd.DataFrame:
    """Load pre-computed landing estimates from Parquet."""
    path = path or settings.landing_estimates_path
    if not path.exists():
        raise FileNotFoundError(
            f"Landing estimates not found at {path}. "
            "Run: python scripts/backfill_trajectories.py"
        )
    return pd.read_parquet(path, engine="pyarrow")


# --------------------------------------------------------------------------
# DuckDB analytical queries
# --------------------------------------------------------------------------

def query_foul_events(sql: str, path: Optional[Path] = None) -> pd.DataFrame:
    """
    Run a DuckDB SQL query over the foul events Parquet file.

    Example:
        query_foul_events(
            "SELECT * FROM foul_events WHERE batter_id = 545361 LIMIT 100"
        )

    The table is always available as 'foul_events' in the query.
    """
    path = path or settings.foul_events_path
    con = duckdb.connect()
    con.execute(f"CREATE VIEW foul_events AS SELECT * FROM read_parquet('{path}')")
    result = con.execute(sql).df()
    con.close()
    return result


def get_batter_events(batter_id: int, p_throws: Optional[str] = None) -> pd.DataFrame:
    """Return all foul events for a batter, optionally filtered by pitcher handedness."""
    path = settings.foul_events_path
    con = duckdb.connect()
    con.execute(f"CREATE VIEW foul_events AS SELECT * FROM read_parquet('{path}')")

    where = f"batter_id = {batter_id}"
    if p_throws:
        where += f" AND p_throws = '{p_throws}'"

    result = con.execute(f"SELECT * FROM foul_events WHERE {where}").df()
    con.close()
    return result


def get_matchup_events(batter_id: int, pitcher_id: int) -> pd.DataFrame:
    """Return all foul events for a specific batter-pitcher matchup."""
    path = settings.foul_events_path
    con = duckdb.connect()
    con.execute(f"CREATE VIEW foul_events AS SELECT * FROM read_parquet('{path}')")
    result = con.execute(
        f"SELECT * FROM foul_events WHERE batter_id = {batter_id} AND pitcher_id = {pitcher_id}"
    ).df()
    con.close()
    return result


def get_handedness_pool(stand: str, p_throws: str) -> pd.DataFrame:
    """Return all foul events for a handedness matchup (league-average pool)."""
    path = settings.foul_events_path
    con = duckdb.connect()
    con.execute(f"CREATE VIEW foul_events AS SELECT * FROM read_parquet('{path}')")
    result = con.execute(
        f"SELECT * FROM foul_events WHERE stand = '{stand}' AND p_throws = '{p_throws}'"
    ).df()
    con.close()
    return result
