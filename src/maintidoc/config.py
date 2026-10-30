"""Configuration settings for MaintiDoc Phase 1."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Application configuration loaded from environment variables."""

    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")

    vision_api_url: str = os.getenv("VISION_API_URL", "")
    vision_api_key: str = os.getenv("VISION_API_KEY", "")
    vision_model: str = os.getenv("VISION_MODEL", "")

    embedding_service_url: str = os.getenv("EMBEDDING_SERVICE_URL", "").rstrip("/")
    embedding_service_api_key: str = os.getenv("EMBEDDING_SERVICE_API_KEY", "")

    database_url: str = os.getenv(
        "DATABASE_URL", "postgresql://postgres:postgres@localhost:5433/maintidoc"
    )

    data_dir: Path = REPO_ROOT / "data"
    extracted_dir: Path = REPO_ROOT / "data" / "extracted"
    uploads_dir: Path = REPO_ROOT / "data" / "uploads"

    @property
    def has_groq(self) -> bool:
        return bool(self.groq_api_key and self.groq_api_key != "YOUR_GROQ_API_KEY_HERE")

    @property
    def has_embedding_service(self) -> bool:
        return bool(self.embedding_service_url)

    @property
    def has_vision_service(self) -> bool:
        return bool(self.vision_api_url and self.vision_api_key and self.vision_model)


def get_settings() -> Settings:
    """Return a fresh Settings instance reading current environment variables."""
    load_dotenv(REPO_ROOT / ".env", override=False)
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        groq_model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
        vision_api_url=os.getenv("VISION_API_URL", ""),
        vision_api_key=os.getenv("VISION_API_KEY", ""),
        vision_model=os.getenv("VISION_MODEL", ""),
        embedding_service_url=os.getenv("EMBEDDING_SERVICE_URL", "").rstrip("/"),
        embedding_service_api_key=os.getenv("EMBEDDING_SERVICE_API_KEY", ""),
        database_url=os.getenv(
            "DATABASE_URL", "postgresql://postgres:postgres@localhost:5433/maintidoc"
        ),
    )
