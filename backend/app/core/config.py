from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings, read from backend/.env and the environment."""

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    DATABASE_URL: str = "postgresql+psycopg://football:password@localhost:5432/football_ai"
    FOOTBALL_DATA_API_KEY: str = ""
    GUARDIAN_API_KEY: str = ""  # free developer key from open-platform.theguardian.com
    SEASONS_START: int = 2005
    # Tuned by 1X2 RPS on 2006/07-2021/22 (backtest run, see scripts/run_backtest.py)
    DC_TIME_DECAY_XI: float = 0.002
    # Upcoming fixtures that get a stored prediction on refresh
    PREDICTION_DAYS_AHEAD: int = 14
    MAX_GOALS: int = 10
    DATA_DIR: Path = BACKEND_DIR / "data"

    @field_validator("DATABASE_URL")
    @classmethod
    def _use_psycopg3_driver(cls, v: str) -> str:
        """Accept plain postgresql:// URLs but always use the psycopg 3 driver."""
        if v.startswith("postgresql://"):
            return "postgresql+psycopg://" + v.removeprefix("postgresql://")
        return v


settings = Settings()

