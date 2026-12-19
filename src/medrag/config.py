"""Runtime configuration, read from environment variables or a local .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Where Qdrant lives: an http(s) URL for a server, ":memory:" for tests,
    # or a folder path for Qdrant's embedded local mode (no Docker needed).
    qdrant_location: str = "http://localhost:6333"
    collection: str = "medlineplus"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache_dir: str | None = None

    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"

    top_k: int = 5
    chunk_words: int = 180
    chunk_overlap_words: int = 40

    data_dir: Path = Path("data")


@lru_cache
def get_settings() -> Settings:
    return Settings()
