"""
Configuration module — loads settings from .env and configures logging.
"""

import logging
import sys
from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- API Keys ---
    OPENAI_API_KEY: Optional[str] = None

    # --- Model Configuration ---
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    LLM_MODEL: str = "gpt-3.5-turbo"
    LLM_TEMPERATURE: float = Field(default=0.1, ge=0.0, le=2.0)
    USE_STRUCTURED_OUTPUT: bool = True

    # --- Chunking ---
    CHUNK_SIZE: int = Field(default=500, ge=100, le=2000)
    CHUNK_OVERLAP: int = Field(default=50, ge=0, le=500)

    # --- Retrieval ---
    TOP_K: int = Field(default=5, ge=1, le=20)

    # --- Retry / Resilience ---
    LLM_MAX_RETRIES: int = Field(default=3, ge=1, le=10)
    LLM_RETRY_DELAY: float = Field(default=1.0, ge=0.1, le=30.0)
    LLM_TIMEOUT: float = Field(default=60.0, ge=5.0, le=300.0)
    CIRCUIT_BREAKER_THRESHOLD: int = Field(
        default=5, ge=2, le=20,
        description="Consecutive LLM failures before circuit opens",
    )
    CIRCUIT_BREAKER_RESET_TIMEOUT: float = Field(
        default=60.0, ge=10.0, le=600.0,
        description="Seconds before circuit breaker transitions from OPEN → HALF_OPEN",
    )

    # --- Output ---
    OUTPUT_FORMAT: str = Field(
        default="function_calling",
        description="LLM output strategy: 'function_calling' or 'json_mode'",
    )
    PROMPT_VERSION: str = Field(
        default="v2",
        description="Prompt version for traceability in logs and results",
    )
    MAX_INPUT_TOKENS: int = Field(
        default=6000, ge=1000, le=128000,
        description="Max chars to send as resume text (dynamic truncation)",
    )

    # --- Logging ---
    LOG_LEVEL: str = "INFO"

    def is_openai_embedding(self) -> bool:
        """Check if the configured embedding model is an OpenAI model."""
        return self.EMBEDDING_MODEL.startswith("text-embedding")


@lru_cache()
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure and return the application logger."""
    logger = logging.getLogger("resume_analyzer")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(getattr(logging, level.upper(), logging.INFO))
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s [%(funcName)s] — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


logger = setup_logging(get_settings().LOG_LEVEL)
