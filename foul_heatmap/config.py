"""
Central configuration via pydantic-settings.
All values can be overridden with environment variables or a .env file.
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # --- Paths ---
    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    cache_dir: Path = Path("data/cache")

    @property
    def stadiums_dir(self) -> Path:
        return Path(__file__).parent / "stadiums" / "data"

    @property
    def heatmap_cache_dir(self) -> Path:
        return self.cache_dir / "heatmaps"

    @property
    def foul_events_path(self) -> Path:
        return self.processed_dir / "foul_events.parquet"

    @property
    def landing_estimates_path(self) -> Path:
        return self.processed_dir / "landing_estimates.parquet"

    # --- Physics ---
    drag_coefficient: float = 0.35
    contact_height_ft: float = 3.0

    # --- Prediction ---
    min_events_for_matchup: int = 30
    recency_half_life_seasons: float = 2.0
    min_exit_velocity_mph: float = 50.0
    min_contact_distance_ft: float = 30.0

    # --- API ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000


settings = Settings()
