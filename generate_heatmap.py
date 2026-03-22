#!/usr/bin/env python3
"""
CLI entry point for generating foul ball heatmaps.

Usage:
    # Demo mode (no Statcast data needed)
    python generate_heatmap.py --demo --stadium fenway_park

    # Full prediction for a specific game
    python generate_heatmap.py --game-pk 745456 --stadium fenway_park \
        --batter 543257:R --batter 592518:L --batter 596019:R \
        --pitcher 477132:R:1:5 --pitcher 605200:L:6:7 --pitcher 621111:R:8:9

    # Output options
    python generate_heatmap.py --demo --stadium fenway_park --output heatmap.png
    python generate_heatmap.py --demo --stadium fenway_park --output heatmap.html
    python generate_heatmap.py --demo --stadium fenway_park --output heatmap.json
"""

import sys
import logging
from pathlib import Path

import click

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@click.command()
@click.option("--stadium", default="fenway_park", help="Stadium ID (e.g. fenway_park, yankee_stadium)")
@click.option("--demo", is_flag=True, help="Use synthetic data (no Statcast pull needed)")
@click.option("--game-pk", type=int, default=None, help="MLB game_pk for live data")
@click.option(
    "--batter", "batters", multiple=True,
    help="Batter in format 'player_id:stand' (e.g. 543257:R). Repeat for each batter.",
)
@click.option(
    "--pitcher", "pitchers", multiple=True,
    help="Pitcher segment: 'player_id:p_throws:start_inning:end_inning' (e.g. 477132:R:1:5).",
)
@click.option("--output", "-o", default=None, help="Output file path (.png, .html, or .json)")
@click.option("--title", default=None, help="Chart title")
@click.option("--labels", is_flag=True, help="Show section labels on static heatmap")
@click.option("--confidence", is_flag=True, help="Compute 90% confidence intervals (slower)")
@click.option("--season", type=int, default=None, help="Season for recency weighting")
def main(
    stadium, demo, game_pk, batters, pitchers, output, title, labels, confidence, season
):
    """Generate an MLB foul ball landing probability heatmap."""

    # Determine output format
    if output:
        ext = Path(output).suffix.lower()
        fmt = {"png": "png", ".png": "png", ".html": "html", ".json": "json"}.get(ext, "json")
    else:
        fmt = "png"
        output = f"heatmap_{stadium}.png"

    # Load stadium
    try:
        from foul_heatmap.stadiums.loader import load_stadium_cached
        stadium_obj = load_stadium_cached(stadium)
        click.echo(f"Loaded stadium: {stadium_obj.name} ({len(stadium_obj.sections)} sections)")
    except FileNotFoundError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

    # Generate landing samples
    if demo:
        click.echo("Demo mode: generating synthetic foul ball samples...")
        from foul_heatmap.prediction.game import predict_game_demo
        x_samples, y_samples = predict_game_demo(stadium_id=stadium)
        chart_title = title or f"{stadium_obj.name} — Demo Foul Ball Heatmap"
    else:
        if not batters and not game_pk:
            click.echo("Error: --batter or --game-pk required in non-demo mode", err=True)
            sys.exit(1)
        if not pitchers and not game_pk:
            click.echo("Error: --pitcher or --game-pk required in non-demo mode", err=True)
            sys.exit(1)

        # Parse batters: "player_id:stand"
        batting_order = []
        for b in batters:
            parts = b.split(":")
            batting_order.append({
                "batter_id": int(parts[0]),
                "stand": parts[1] if len(parts) > 1 else "R",
            })

        # Parse pitchers: "player_id:p_throws:start_inning:end_inning"
        rotation_segments = []
        for p in pitchers:
            parts = p.split(":")
            rotation_segments.append({
                "pitcher_id": int(parts[0]),
                "p_throws": parts[1] if len(parts) > 1 else "R",
                "start_inning": int(parts[2]) if len(parts) > 2 else 1,
                "end_inning": int(parts[3]) if len(parts) > 3 else 9,
            })

        from foul_heatmap.prediction.rotation import RotationPlan
        from foul_heatmap.prediction.game import predict_game
        from datetime import date

        rotation = RotationPlan.from_list(rotation_segments)
        current_season = season or date.today().year

        click.echo(
            f"Predicting for {len(batting_order)} batters, "
            f"{len(rotation_segments)} pitcher segment(s)..."
        )

        x_samples, y_samples, pa_meta = predict_game(
            batting_order=batting_order,
            rotation=rotation,
            current_season=current_season,
        )

        if len(x_samples) == 0:
            click.echo(
                "No samples generated. Make sure Statcast data is loaded:\n"
                "  python scripts/backfill_trajectories.py --days 30",
                err=True,
            )
            sys.exit(1)

        chart_title = title or f"{stadium_obj.name} — Foul Ball Heatmap"
        click.echo(f"Generated {len(x_samples):,} landing samples")

    # Build heatmap
    from foul_heatmap.heatmap.aggregator import build_section_heatmap, top_sections
    heatmap = build_section_heatmap(x_samples, y_samples, stadium_obj)

    click.echo(f"\nTop landing sections:")
    for sid, prob in top_sections(heatmap, n=5):
        sec_name = next((s.name for s in stadium_obj.sections if s.section_id == sid), sid)
        click.echo(f"  {sec_name}: {prob:.1%}")

    # Confidence intervals
    ci = None
    if confidence:
        click.echo("\nComputing confidence intervals (this may take a moment)...")
        from foul_heatmap.heatmap.confidence import bootstrap_heatmap
        ci = bootstrap_heatmap(x_samples, y_samples, stadium_obj)

    # Export
    output_path = Path(output)
    click.echo(f"\nSaving {fmt.upper()} to {output_path}...")

    if fmt == "png":
        from foul_heatmap.heatmap.exporter import export_png
        export_png(heatmap, stadium_obj, output_path, title=chart_title, show_labels=labels)
    elif fmt == "html":
        from foul_heatmap.heatmap.exporter import export_html
        export_html(heatmap, stadium_obj, output_path, title=chart_title, confidence_intervals=ci)
    elif fmt == "json":
        from foul_heatmap.heatmap.exporter import export_json
        export_json(heatmap, stadium_obj, output_path=output_path, confidence_intervals=ci)

    click.echo(f"Done! Output saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
