"""Application configuration backed by Pydantic v2 settings."""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

#parents[0]=core, [1]=solar_cz_ai, [2]=src, [3]=stage2_code
PROJECT_ROOT =Path(__file__).resolve().parents[3]

class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "solar-cz-ai-hub"
    app_env: Literal["dev", "staging", "prod", "test"] = "dev"
    app_version: str = "0.1.0"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    llm_primary_api_key: SecretStr = Field(default=SecretStr("dev-placeholder-key"))
    llm_primary_base_url: str = "https://api.openai.com/v1"
    llm_primary_model: str = "gpt-4o-mini"

    llm_fallback_api_key: SecretStr = Field(default=SecretStr("dev-placeholder-key"))
    llm_fallback_base_url: str = "https://api.deepseek.com/v1"
    llm_fallback_model: str = "deepseek-chat"

    llm_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    # Embedding & RAG Storage (Day 16)
    # 未单独配置时，运行时可回退复用 llm_primary_api_key / llm_primary_base_url
    embedding_api_key: SecretStr | None = None
    embedding_base_url: str | None = None
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int | None = Field(default=None, gt=0)

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection_name: str = "solar_cz_sop_chunks"
    rag_parent_db_path: str = str(PROJECT_ROOT / "data" / "rag_parents.sqlite3")

    # Query Rewrite & Rerank (Day 18)
    # 未单独配置时，运行时回退复用 llm_primary_api_key / llm_primary_base_url / llm_primary_model
    query_rewrite_model: str | None = None
    query_rewrite_timeout_seconds: float = Field(default=2.5, gt=0.0, le=30.0)
    rerank_api_key: SecretStr | None = None
    rerank_base_url: str | None = None
    rerank_model: str = "qwen3-reranker-8b"
    rerank_timeout_seconds: float = Field(default=3.0, gt=0.0, le=30.0)

    @model_validator(mode="after")
    def validate_prod_secrets(self) -> "Settings":
        if self.app_env == "prod":
            key = self.llm_primary_api_key.get_secret_value().strip()
            if not key or "placeholder" in key.lower():
                raise ValueError("生产环境 (prod) 必须配置真实的 LLM_PRIMARY_API_KEY")
        return self

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    return Settings()
