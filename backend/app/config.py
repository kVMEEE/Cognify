from pathlib import Path
import os
from typing import Literal
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Provider SDKs read os.environ rather than the Pydantic settings object.
load_dotenv(Path.cwd() / ".env", override=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str = "sqlite:///./data/cognify.db"
    data_dir: Path = Path("data")
    api_key: str = Field(default="local-development-key", min_length=1)
    offline_mode: bool = False
    use_docling: bool = True
    ocr_engine: Literal["tesseract", "paddle"] = "tesseract"
    use_llm_guard: bool = False
    vision_model: str = ""
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_min_score: float = 0.0
    use_neural_retrieval: bool = True
    qdrant_url: str = ""
    model_classifier: str = "gemini/gemini-3.5-flash-lite"
    model_efficient: str = "gemini/gemini-3.5-flash-lite"
    model_advanced: str = "gemini/gemini-3.8-flash"
    force_advanced: bool = False
    max_upload_mb: int = Field(default=20, ge=1, le=100)
    max_extracted_chars: int = Field(default=2_000_000, ge=100, le=10_000_000)
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    langfuse_enabled: bool = False
    checkpointing_enabled: bool = True
    model_api_base: str = ""
    model_timeout_seconds: int = Field(default=90, ge=10, le=600)
    model_max_output_tokens: int = Field(default=6000, ge=256, le=32000)
    chunk_tokens: int = Field(default=500, ge=100, le=600)
    chunk_overlap_tokens: int = Field(default=75, ge=0, le=100)
    dense_candidates: int = Field(default=20, ge=1, le=100)
    sparse_candidates: int = Field(default=20, ge=1, le=100)
    context_chunks: int = Field(default=6, ge=1, le=12)
    model_requests_per_minute: int = Field(default=10,ge=0,le=10000)
    model_cache_dir: Path = Path("data/models")


settings = Settings()
os.environ.setdefault("HF_HOME",str((settings.model_cache_dir/"huggingface").resolve()))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY","1")
os.environ.setdefault("HF_HUB_DISABLE_XET","1")
os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
