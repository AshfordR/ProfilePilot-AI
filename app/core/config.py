from functools import lru_cache
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Ashford AI Portfolio Assistant"
    app_env: str = "development"
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "https://ashfordr.github.io",
            "http://localhost:5173",
        ]
    )
    admin_username: str | None = None
    admin_password: SecretStr | None = None
    jwt_secret_key: SecretStr | None = None
    jwt_issuer: str = "ashford-ai-portfolio-assistant"
    access_token_expire_minutes: Annotated[int, Field(ge=5, le=1440)] = 30
    rate_limit_per_minute: Annotated[int, Field(ge=1, le=1000)] = 60
    knowledge_dir: str = "knowledge"
    data_dir: str = "data"
    cv_path: str | None = None
    chunk_size: Annotated[int, Field(ge=100, le=5000)] = 700
    chunk_overlap: Annotated[int, Field(ge=0, le=1000)] = 120
    max_ingest_bytes: Annotated[int, Field(ge=1024, le=50_000_000)] = 10_485_760
    retrieval_top_k: Annotated[int, Field(ge=1, le=20)] = 5
    retrieval_min_score: Annotated[float, Field(ge=0.0, le=1.0)] = 0.35
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-flash-latest"
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_embedding_dimensions: Literal[768, 1536, 3072] = 768
    gemini_api_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    conversation_ttl_seconds: Annotated[int, Field(ge=60, le=86_400)] = 1800
    conversation_max_messages: Annotated[int, Field(ge=2, le=40)] = 12
    conversation_max_count: Annotated[int, Field(ge=1, le=10_000)] = 1000

    @field_validator("cors_origins")
    @classmethod
    def validate_cors_origins(cls, origins: list[str]) -> list[str]:
        for origin in origins:
            parsed = urlsplit(origin)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.netloc
                or parsed.path not in {"", "/"}
                or parsed.query
                or parsed.fragment
                or parsed.username
                or parsed.password
            ):
                raise ValueError(f"CORS origin must be an HTTP(S) origin without a path: {origin}")
        return origins

    @field_validator("gemini_model")
    @classmethod
    def validate_gemini_model(cls, model: str) -> str:
        normalized = model.strip()
        if normalized.startswith("models/"):
            normalized = normalized[len("models/") :].strip()
        if not normalized or "/" in normalized or "?" in normalized or "#" in normalized:
            raise ValueError("GEMINI_MODEL must be a valid Gemini model ID")
        return normalized

    @field_validator("jwt_secret_key")
    @classmethod
    def validate_jwt_secret(cls, secret: SecretStr | None) -> SecretStr | None:
        if secret is not None and len(secret.get_secret_value().encode("utf-8")) < 32:
            raise ValueError("JWT_SECRET_KEY must contain at least 32 bytes")
        return secret


@lru_cache
def get_settings() -> Settings:
    return Settings()
