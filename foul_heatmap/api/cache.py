"""
Filesystem-based cache for generated heatmaps.

Cache key: {game_pk}_{stadium_id}_{rotation_hash}.json
TTL: Heatmaps are valid for the duration of the game day.
"""

import hashlib
import json
import logging
from datetime import datetime, date
from pathlib import Path
from typing import Optional

from foul_heatmap.config import settings

logger = logging.getLogger(__name__)


def _cache_key(
    game_pk: Optional[int],
    stadium_id: str,
    rotation_hash: str,
) -> str:
    game_str = str(game_pk) if game_pk else "demo"
    return f"{game_str}_{stadium_id}_{rotation_hash}"


def _rotation_hash(rotation: list) -> str:
    """Stable hash of the rotation plan for cache keying."""
    serialized = json.dumps(
        [r if isinstance(r, dict) else r.model_dump() for r in rotation],
        sort_keys=True,
    )
    return hashlib.sha1(serialized.encode()).hexdigest()[:10]


def cache_path(key: str) -> Path:
    path = settings.heatmap_cache_dir
    path.mkdir(parents=True, exist_ok=True)
    return path / f"{key}.json"


def get_cached(
    game_pk: Optional[int],
    stadium_id: str,
    rotation: list,
) -> Optional[dict]:
    """
    Return a cached heatmap result if available and not stale.
    Returns None if cache miss.
    """
    key = _cache_key(game_pk, stadium_id, _rotation_hash(rotation))
    path = cache_path(key)

    if not path.exists():
        return None

    try:
        data = json.loads(path.read_text())
        # Check if cache is from today
        cached_date = data.get("metadata", {}).get("cache_date")
        if cached_date and cached_date != str(date.today()):
            logger.debug(f"Cache stale for {key}")
            return None
        return data
    except Exception as e:
        logger.warning(f"Cache read failed for {key}: {e}")
        return None


def set_cached(
    game_pk: Optional[int],
    stadium_id: str,
    rotation: list,
    result: dict,
) -> None:
    """Write a heatmap result to the filesystem cache."""
    key = _cache_key(game_pk, stadium_id, _rotation_hash(rotation))
    path = cache_path(key)

    result.setdefault("metadata", {})
    result["metadata"]["cache_date"] = str(date.today())
    result["metadata"]["cached_at"] = datetime.utcnow().isoformat()

    try:
        path.write_text(json.dumps(result, indent=2, default=str))
        logger.debug(f"Cached heatmap to {path}")
    except Exception as e:
        logger.warning(f"Cache write failed: {e}")


def invalidate(
    game_pk: Optional[int],
    stadium_id: str,
    rotation: list,
) -> None:
    """Remove a specific cache entry."""
    key = _cache_key(game_pk, stadium_id, _rotation_hash(rotation))
    path = cache_path(key)
    if path.exists():
        path.unlink()
        logger.info(f"Invalidated cache: {key}")
