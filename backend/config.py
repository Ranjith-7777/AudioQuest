"""Environment-backed backend configuration."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseModel):
    """Application settings with safe local defaults.

    The defaults deliberately use ``backend_data`` rather than any research
    dataset directory. PostgreSQL is selected by setting ``DATABASE_URL``.
    """

    model_config = ConfigDict(frozen=True)

    app_name: str = "AudioQuest product backend"
    environment: str = "local"
    api_prefix: str = "/api/v1"
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'backend_data' / 'audioquest_backend.sqlite3').as_posix()}"
    storage_root: Path = PROJECT_ROOT / "backend_data" / "audio"
    max_upload_bytes: int = 250 * 1024 * 1024
    page_size_default: int = 25
    page_size_max: int = 100
    auto_create_schema: bool = True
    log_level: str = "INFO"

    @field_validator("max_upload_bytes")
    @classmethod
    def validate_upload_limit(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("max_upload_bytes must be positive")
        return value

    @classmethod
    def from_env(cls) -> "Settings":
        values: dict[str, Any] = {}
        mapping = {
            "AUDIOQUEST_APP_NAME": "app_name",
            "AUDIOQUEST_ENVIRONMENT": "environment",
            "AUDIOQUEST_API_PREFIX": "api_prefix",
            "DATABASE_URL": "database_url",
            "AUDIOQUEST_STORAGE_ROOT": "storage_root",
            "AUDIOQUEST_MAX_UPLOAD_BYTES": "max_upload_bytes",
            "AUDIOQUEST_PAGE_SIZE_DEFAULT": "page_size_default",
            "AUDIOQUEST_PAGE_SIZE_MAX": "page_size_max",
            "AUDIOQUEST_AUTO_CREATE_SCHEMA": "auto_create_schema",
            "AUDIOQUEST_LOG_LEVEL": "log_level",
        }
        for env_name, field_name in mapping.items():
            raw = os.getenv(env_name)
            if raw is None:
                continue
            if field_name in {"max_upload_bytes", "page_size_default", "page_size_max"}:
                values[field_name] = int(raw)
            elif field_name == "auto_create_schema":
                values[field_name] = raw.lower() in {"1", "true", "yes", "on"}
            else:
                values[field_name] = raw
        return cls(**values)
