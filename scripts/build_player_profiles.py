#!/usr/bin/env python3
"""
Pre-aggregate per-player foul ball distributions for faster game-day queries.

Run nightly during the season after the daily Statcast pull.

Usage:
    python scripts/build_player_profiles.py
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import click
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@click.command()
@click.option("--output-dir", default=None, help="Output directory for player profile Parquets")
def main(output_dir):
    """Pre-aggregate per-player and per-matchup foul ball distributions."""
    from foul_heatmap.config import settings
    from foul_heatmap.data.store import load_foul_events

    out_dir = Path(output_dir) if output_dir else settings.processed_dir / "player_profiles"
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        events = load_foul_events()
    except FileNotFoundError:
        click.echo("No foul events found. Run backfill_trajectories.py first.")
        sys.exit(1)

    click.echo(f"Building profiles from {len(events):,} foul events...")

    # Per-batter profiles
    batter_groups = events.groupby("batter_id")
    click.echo(f"Building profiles for {len(batter_groups)} unique batters...")
    for batter_id, batter_df in batter_groups:
        path = out_dir / f"batter_{batter_id}.parquet"
        batter_df.to_parquet(path, index=False)

    # Per-matchup profiles (only save if n >= 30)
    matchup_groups = events.groupby(["batter_id", "pitcher_id"])
    eligible = [(k, df) for k, df in matchup_groups if len(df) >= 30]
    click.echo(f"Building {len(eligible)} matchup profiles (n >= 30)...")
    for (batter_id, pitcher_id), matchup_df in eligible:
        path = out_dir / f"matchup_{batter_id}_{pitcher_id}.parquet"
        matchup_df.to_parquet(path, index=False)

    # Handedness pool profiles
    hand_groups = events.groupby(["stand", "p_throws"])
    for (stand, p_throws), hand_df in hand_groups:
        path = out_dir / f"hand_{stand}_{p_throws}.parquet"
        hand_df.to_parquet(path, index=False)

    click.echo(f"\nPlayer profiles saved to {out_dir}")
    click.echo(f"  {len(batter_groups)} batter profiles")
    click.echo(f"  {len(eligible)} matchup profiles")
    click.echo(f"  {len(hand_groups)} handedness pool profiles")


if __name__ == "__main__":
    main()
