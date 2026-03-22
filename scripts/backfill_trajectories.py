#!/usr/bin/env python3
"""
Pull Statcast foul ball data and compute trajectory landing estimates.

Run this once to seed the data store. During the season, run daily
with --days 7 to stay current.

Usage:
    # Full historical pull (2015-present, takes several hours)
    python scripts/backfill_trajectories.py --full

    # Last 30 days only (for testing)
    python scripts/backfill_trajectories.py --days 30

    # Specific season
    python scripts/backfill_trajectories.py --season 2024

    # Trajectories only (skip Statcast pull if already done)
    python scripts/backfill_trajectories.py --trajectories-only
"""

import logging
import sys
from pathlib import Path

# Make sure the project root is on the path
sys.path.insert(0, str(Path(__file__).parent.parent))

import click
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@click.command()
@click.option("--full", is_flag=True, help="Pull full history from 2015 to present")
@click.option("--days", type=int, default=None, help="Pull last N days of data")
@click.option("--season", type=int, default=None, help="Pull a specific season")
@click.option("--trajectories-only", is_flag=True, help="Skip data pull, only compute trajectories")
@click.option("--stadium", default="fenway_park", help="Default stadium for trajectory estimation")
def main(full, days, season, trajectories_only, stadium):
    """Pull Statcast foul ball data and pre-compute trajectory estimates."""
    from foul_heatmap.config import settings

    # Ensure output directories exist
    settings.processed_dir.mkdir(parents=True, exist_ok=True)

    if not trajectories_only:
        # --- Step 1: Pull Statcast data ---
        from foul_heatmap.data.ingest import (
            pull_full_history,
            pull_recent_days,
            pull_season,
        )
        from foul_heatmap.data.clean import transform_to_clean
        from foul_heatmap.data.store import append_foul_events

        if full:
            click.echo("Pulling full Statcast history (2015-present)...")
            click.echo("WARNING: This will take several hours. Consider running overnight.")
            raw = pull_full_history(start_year=2015)
        elif days:
            click.echo(f"Pulling last {days} days of Statcast data...")
            raw = pull_recent_days(days=days)
        elif season:
            click.echo(f"Pulling Statcast data for {season} season...")
            raw = pull_season(season)
        else:
            click.echo("No pull mode specified. Use --full, --days N, or --season YYYY")
            click.echo("Running with --days 7 as default...")
            raw = pull_recent_days(days=7)

        if raw.empty:
            click.echo("No data returned. Check your network connection or date range.")
            sys.exit(1)

        click.echo(f"Pulled {len(raw):,} total pitches. Cleaning foul events...")
        cleaned = transform_to_clean(raw)
        click.echo(f"Cleaned to {len(cleaned):,} valid foul ball events.")

        if cleaned.empty:
            click.echo("No foul events found after filtering.")
            sys.exit(1)

        click.echo(f"Saving to {settings.foul_events_path}...")
        append_foul_events(cleaned)

    # --- Step 2: Compute trajectories ---
    click.echo("\nComputing trajectory landing estimates...")
    from foul_heatmap.data.store import load_foul_events
    from foul_heatmap.trajectory.batch import batch_estimate

    try:
        foul_events = load_foul_events()
        click.echo(f"Loaded {len(foul_events):,} foul events for trajectory estimation")
    except FileNotFoundError:
        click.echo("No foul events found. Run without --trajectories-only first.")
        sys.exit(1)

    click.echo("This will take a while for large datasets (~5ms per event)...")
    results = batch_estimate(foul_events, stadium_id=stadium, resume=True)
    click.echo(f"Trajectory estimation complete: {len(results):,} events processed")
    click.echo(f"Results saved to {settings.landing_estimates_path}")


if __name__ == "__main__":
    main()
