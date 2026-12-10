"""Settings read from environment variables / .env (python-dotenv). Never log LLM_API_KEY."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    LLM_PROVIDER: str = field(default_factory=lambda: _env("LLM_PROVIDER", "groq"))
    LLM_MODEL: str = field(default_factory=lambda: _env("LLM_MODEL"))
    LLM_API_KEY: str = field(default_factory=lambda: _env("LLM_API_KEY"), repr=False)
    EMBEDDING_MODEL: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    LOG_LEVEL: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))

    DATA_DIR: Path = Path("data")
    PDF_DIR: Path = Path("data/pdfs")
    INDEX_DIR: Path = Path("data/index")
    FIGURES_DIR: Path = Path("data/figures")
    PROFILES_DIR: Path = Path("data/profiles")
    CATALOGUE_PATH: Path = Path("data/catalogue.csv")
    ROUTER_PATH: Path = Path("data/router.pkl")
    LOG_DIR: Path = Path("logs")

    # Limits (CLAUDE.md rule 7)
    MAX_PDF_BYTES: int = 50 * 1024 * 1024
    MAX_PDF_PAGES: int = 100
    MAX_QUESTION_CHARS: int = 1000

    # Query thresholds
    ROUTER_MIN_CONFIDENCE: float = 0.6
    MIN_TOP_SCORE: float = 0.0  # TODO: tune once retrieval scores are known (output gate abstain rule)
    LLM_TIMEOUT_S: float = 30.0


settings = Settings()
