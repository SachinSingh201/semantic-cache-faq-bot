"""Application configuration loaded from environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed runtime settings for the semantic cache FAQ bot."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["ollama", "openai", "anthropic", "gemini", "local-faq-fallback"] = "gemini"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-haiku-latest"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    cache_ttl_days: int = Field(default=7, ge=1)

    faqs_path: Path = PROJECT_ROOT / "data" / "faqs.json"
    kb_policies_path: Path = PROJECT_ROOT / "data" / "kb_policies.json"
    demo_orders_path: Path = PROJECT_ROOT / "data" / "demo_orders.json"
    test_questions_path: Path = PROJECT_ROOT / "data" / "test_questions.json"
    log_path: Path = PROJECT_ROOT / "logs" / "requests.jsonl"
    results_dir: Path = PROJECT_ROOT / "results"
    cache_dir: Path = PROJECT_ROOT / "data" / "cache_store"
    db_path: Path = PROJECT_ROOT / "data" / "app.db"

    # Web & Security settings
    debug: bool = False
    allowed_origins: str = "http://localhost:8001,http://127.0.0.1:8001"
    session_secret: str = "dev-local-only-change-in-production-32b"
    demo_customer_password: str = "customer-demo-pass"
    demo_admin_password: str = "admin-demo-pass"
    cookie_secure: bool = False
    rate_limit_per_minute: int = Field(default=30, ge=5, le=300)

    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins cleanly."""
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]
