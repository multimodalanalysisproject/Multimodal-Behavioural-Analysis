"""Application settings, read from environment variables / backend/.env.

Every secret or deployment-specific value lives here; nothing is hardcoded elsewhere.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Multimodal Behavioural Analysis API"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    frontend_origin: str = "http://localhost:5173"

    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db: str = "mba_dev"
    mongodb_timeout_ms: int = 2000

    # Used from Phase 7 (authentication). Must be overridden in .env outside development.
    jwt_secret: str = "change-me"

    storage_dir: Path = BACKEND_DIR.parent / "storage"
    model_registry_dir: Path = BACKEND_DIR.parent / "model_registry"

    @property
    def docs_enabled(self) -> bool:
        return self.app_env != "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()
