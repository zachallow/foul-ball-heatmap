"""
Heatmap generation endpoints.
"""

import logging
from datetime import datetime, date
from typing import Optional

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import HTMLResponse

from foul_heatmap.api.models import (
    HeatmapRequest,
    HeatmapResponse,
    SectionProbability,
)
from foul_heatmap.api.cache import get_cached, set_cached
from foul_heatmap.heatmap.aggregator import build_section_heatmap
from foul_heatmap.heatmap.confidence import bootstrap_heatmap
from foul_heatmap.heatmap.exporter import export_json, export_html
from foul_heatmap.heatmap.renderer_static import render_heatmap
from foul_heatmap.prediction.game import predict_game, predict_game_demo
from foul_heatmap.prediction.rotation import RotationPlan
from foul_heatmap.stadiums.loader import load_stadium_cached

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/heatmap", tags=["heatmap"])


@router.post("/generate")
async def generate_heatmap(req: HeatmapRequest):
    """
    Generate a foul ball heatmap for a game.

    - If game_pk is provided, lineup/stadium are auto-fetched from the MLB API.
    - Otherwise, batting_order and rotation must be supplied manually.
    - Returns JSON by default; use format='png' or format='html' for other outputs.
    """
    # Load stadium
    try:
        stadium = load_stadium_cached(req.stadium_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Stadium '{req.stadium_id}' not found")

    # Check cache
    cached = get_cached(req.game_pk, req.stadium_id, req.rotation)
    if cached and req.format == "json":
        return cached

    # Build rotation plan
    if req.rotation:
        rotation = RotationPlan.from_list([r.model_dump() for r in req.rotation])
    elif req.game_pk:
        # TODO: auto-fetch from MLB API using game_pk
        raise HTTPException(
            status_code=422,
            detail="Auto-fetching rotation from game_pk not yet implemented. Please supply rotation.",
        )
    else:
        raise HTTPException(status_code=422, detail="rotation is required when game_pk is not provided")

    # Build batting order
    if req.batting_order:
        batting_order = [b.model_dump() for b in req.batting_order]
    elif req.game_pk:
        raise HTTPException(
            status_code=422,
            detail="Auto-fetching lineup from game_pk not yet implemented. Please supply batting_order.",
        )
    else:
        raise HTTPException(status_code=422, detail="batting_order is required")

    # Generate predictions
    current_season = req.current_season or date.today().year
    try:
        x_samples, y_samples, pa_meta = predict_game(
            batting_order=batting_order,
            rotation=rotation,
            current_season=current_season,
        )
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    if len(x_samples) == 0:
        raise HTTPException(
            status_code=500,
            detail="No landing samples generated. Ensure Statcast data is loaded.",
        )

    # Build heatmap
    heatmap = build_section_heatmap(x_samples, y_samples, stadium)

    # Confidence intervals
    ci = None
    if req.include_confidence_intervals:
        ci = bootstrap_heatmap(x_samples, y_samples, stadium)

    metadata = {
        "game_pk": req.game_pk,
        "stadium_id": req.stadium_id,
        "n_plate_appearances": len(pa_meta),
        "n_samples": len(x_samples),
        "generated_at": datetime.utcnow().isoformat(),
        "strat_levels_used": list({pa["strat_level"] for pa in pa_meta}),
    }

    if req.format == "png":
        import io
        import matplotlib.pyplot as plt
        fig = render_heatmap(heatmap, stadium, title=f"{stadium.name} — Foul Ball Heatmap")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return Response(content=buf.read(), media_type="image/png")

    if req.format == "html":
        html = export_html(heatmap, stadium, title=f"{stadium.name} — Foul Ball Heatmap")
        from foul_heatmap.heatmap.renderer_interactive import render_interactive
        html = render_interactive(heatmap, stadium, confidence_intervals=ci)
        return HTMLResponse(content=html)

    # Default: JSON
    result = export_json(heatmap, stadium, metadata=metadata, confidence_intervals=ci)

    # Cache result
    set_cached(req.game_pk, req.stadium_id, req.rotation, result)

    return result


@router.get("/{game_pk}")
async def get_cached_heatmap(game_pk: int, stadium_id: str):
    """Return a previously generated and cached heatmap."""
    cached = get_cached(game_pk, stadium_id, [])
    if not cached:
        raise HTTPException(
            status_code=404,
            detail=f"No cached heatmap for game {game_pk} at {stadium_id}",
        )
    return cached


@router.post("/demo")
async def demo_heatmap(stadium_id: str = "fenway_park", format: str = "json"):
    """
    Generate a demo heatmap using synthetic data (no Statcast pull needed).
    Useful for testing the rendering pipeline.
    """
    try:
        stadium = load_stadium_cached(stadium_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Stadium '{stadium_id}' not found")

    x_samples, y_samples = predict_game_demo(stadium_id=stadium_id)
    heatmap = build_section_heatmap(x_samples, y_samples, stadium)

    metadata = {
        "demo": True,
        "n_samples": len(x_samples),
        "generated_at": datetime.utcnow().isoformat(),
    }

    if format == "png":
        import io
        import matplotlib.pyplot as plt
        fig = render_heatmap(heatmap, stadium, title=f"{stadium.name} — Demo Heatmap")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return Response(content=buf.read(), media_type="image/png")

    if format == "html":
        from foul_heatmap.heatmap.renderer_interactive import render_interactive
        html = render_interactive(heatmap, stadium, title=f"{stadium.name} — Demo Heatmap")
        return HTMLResponse(content=html)

    return export_json(heatmap, stadium, metadata=metadata)
