"""
FastAPI application entry point.

Start with:
    uvicorn foul_heatmap.api.main:app --reload
"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from foul_heatmap import __version__
from foul_heatmap.api.routes import heatmap, stadiums

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="MLB Foul Ball Heatmap API",
    description=(
        "Per-game foul ball landing probability heatmaps for every MLB stadium. "
        "Uses Statcast data + physics trajectory modeling to predict where foul balls "
        "will land in the stands for a given game lineup and pitching rotation."
    ),
    version=__version__,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(heatmap.router)
app.include_router(stadiums.router)


@app.get("/")
def root():
    return {
        "service": "MLB Foul Ball Heatmap API",
        "version": __version__,
        "docs": "/docs",
        "endpoints": {
            "generate_heatmap": "POST /v1/heatmap/generate",
            "demo_heatmap": "POST /v1/heatmap/demo",
            "get_cached": "GET /v1/heatmap/{game_pk}",
            "list_stadiums": "GET /v1/stadiums",
            "stadium_sections": "GET /v1/stadiums/{stadium_id}/sections",
        },
    }


@app.get("/health")
def health():
    from foul_heatmap.stadiums.loader import list_available_stadiums
    return {
        "status": "ok",
        "version": __version__,
        "available_stadiums": list_available_stadiums(),
    }
