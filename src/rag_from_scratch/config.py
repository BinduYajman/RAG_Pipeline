from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    api_key: str
    embedding_model: str
    generation_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    embedding_batch_size: int
    documents_dir: Path
    index_dir: Path

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            embedding_model=os.getenv(
                "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
            ).strip(),
            generation_model=os.getenv(
                "GEMINI_GENERATION_MODEL", "gemini-2.5-flash"
            ).strip(),
            chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
            top_k=int(os.getenv("TOP_K", "4")),
            embedding_batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "32")),
            documents_dir=PROJECT_ROOT / "data" / "documents",
            index_dir=PROJECT_ROOT / "data" / "index",
        )


def validate_settings(settings: Settings) -> None:
    if not settings.api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Copy .env.example to .env and add your key."
        )
    if settings.chunk_size <= 0:
        raise ValueError("CHUNK_SIZE must be greater than zero.")
    if not 0 <= settings.chunk_overlap < settings.chunk_size:
        raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE.")
    if settings.top_k <= 0:
        raise ValueError("TOP_K must be greater than zero.")
    if settings.embedding_batch_size <= 0:
        raise ValueError("EMBEDDING_BATCH_SIZE must be greater than zero.")
