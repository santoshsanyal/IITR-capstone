"""Central configuration, read from environment variables (and .env if present)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SECTORS = ["Technology", "Healthcare", "Energy", "Financials", "Consumer"]


def _path(env: str, default: str) -> Path:
    p = Path(os.getenv(env, default))
    return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass
class Settings:
    llm_mode: str = field(default_factory=lambda: os.getenv("LLM_MODE", "auto").lower())
    model: str = field(default_factory=lambda: os.getenv("CLAUDE_MODEL", "claude-opus-5-5"))
    s3_bucket: str = field(default_factory=lambda: os.getenv("S3_BUCKET", "").strip())
    s3_prefix: str = field(default_factory=lambda: os.getenv("S3_PREFIX", "research-assistant").strip("/"))
    aws_region: str = field(default_factory=lambda: os.getenv("AWS_REGION", "us-east-1"))
    data_dir: Path = field(default_factory=lambda: _path("DATA_DIR", "data"))
    output_dir: Path = field(default_factory=lambda: _path("OUTPUT_DIR", "outputs"))
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "6")))
    # RAG: "auto" = FAISS + fastembed embeddings, falling back to TF-IDF if unavailable
    embedding_backend: str = field(default_factory=lambda: os.getenv("EMBEDDING_BACKEND", "auto").lower())
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    model_cache_dir: Path = field(default_factory=lambda: _path("MODEL_CACHE_DIR", "models"))
    # Error handling
    llm_max_retries: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "3")))
    llm_timeout_s: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_S", "120")))
    max_query_chars: int = field(default_factory=lambda: int(os.getenv("MAX_QUERY_CHARS", "1000")))
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "10")))

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def kpi_csv(self) -> Path:
        return self.raw_dir / "kpis" / "sector_kpis.csv"


settings = Settings()
