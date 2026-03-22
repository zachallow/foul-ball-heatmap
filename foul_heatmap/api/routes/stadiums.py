"""
Stadium info endpoints.
"""

from fastapi import APIRouter, HTTPException

from foul_heatmap.api.models import SectionDetail, StadiumSummary
from foul_heatmap.stadiums.loader import list_available_stadiums, load_stadium_cached

router = APIRouter(prefix="/v1/stadiums", tags=["stadiums"])


@router.get("", response_model=list[StadiumSummary])
def list_stadiums():
    """List all stadiums with available geometry data."""
    results = []
    for sid in list_available_stadiums():
        try:
            stadium = load_stadium_cached(sid)
            results.append(StadiumSummary(
                stadium_id=stadium.stadium_id,
                name=stadium.name,
                team=stadium.team,
                altitude_ft=stadium.altitude_ft,
                capacity=stadium.capacity,
                n_sections=len(stadium.sections),
            ))
        except Exception:
            pass
    return results


@router.get("/{stadium_id}", response_model=StadiumSummary)
def get_stadium(stadium_id: str):
    """Get metadata for a specific stadium."""
    try:
        stadium = load_stadium_cached(stadium_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Stadium '{stadium_id}' not found")
    return StadiumSummary(
        stadium_id=stadium.stadium_id,
        name=stadium.name,
        team=stadium.team,
        altitude_ft=stadium.altitude_ft,
        capacity=stadium.capacity,
        n_sections=len(stadium.sections),
    )


@router.get("/{stadium_id}/sections", response_model=list[SectionDetail])
def get_sections(stadium_id: str):
    """Get all seat sections for a stadium, including their polygons."""
    try:
        stadium = load_stadium_cached(stadium_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Stadium '{stadium_id}' not found")
    return [
        SectionDetail(
            section_id=s.section_id,
            name=s.name,
            tier=s.tier,
            elevation_ft=s.elevation_ft,
            capacity=s.capacity,
            tags=s.tags,
            polygon=[[x, y] for x, y in s.polygon],
        )
        for s in stadium.sections
    ]
