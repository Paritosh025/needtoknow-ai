import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Empty values in .env fall back to the defaults below instead of failing int/bool parsing.
    model_config = SettingsConfigDict(env_file=os.getenv("NTK_ENV_FILE", ".env"), extra="ignore", env_ignore_empty=True)

    # AWS
    aws_region: str = ""
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    s3_bucket: str = ""
    bedrock_embed_model: str = "amazon.titan-embed-text-v2:0"
    bedrock_chat_model: str = "amazon.nova-lite-v1:0"
    bedrock_judge_model: str = ""
    bedrock_guardrail_id: str = ""
    bedrock_guardrail_version: str = "DRAFT"
    # Comma-separated domains whose links may appear in answers; every other link is removed by the output guard.
    allowed_link_domains: str = ""
    embed_dim: int = 1024

    # Pinecone
    pinecone_api_key: str = ""
    pinecone_index_name: str = "needtoknow-index"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_ready_timeout: int = 180

    # Postgres
    database_url: str = ""

    # Auth
    jwt_secret: str = ""
    jwt_issuer: str = "needtoknow-local"
    jwt_audience: str = "needtoknow"
    enable_demo_tokens: bool = False

    # Retrieval and grading
    top_k: int = 5
    grade_low: float = 0.25
    grade_high: float = 0.55
    max_rewrites: int = 2

    # Caching, ingestion, resilience
    embed_cache_size: int = 1024
    embed_cache_ttl: int = 3600
    ingest_workers: int = 4
    warmup_on_start: bool = True
    upsert_batch_size: int = 50
    retry_attempts: int = 4
    max_upload_bytes: int = 10_485_760

    # Application
    hitl_enabled: bool = True
    memory_turns: int = 6
    log_level: str = "INFO"

    @property
    def judge_model(self) -> str:
        return self.bedrock_judge_model or self.bedrock_chat_model


@lru_cache
def settings() -> Settings:
    return Settings()


def readiness() -> dict:
    s = settings()
    return {
        "aws": bool(s.aws_region),
        "s3": bool(s.aws_region and s.s3_bucket),
        "pinecone": bool(s.pinecone_api_key),
        "database": bool(s.database_url),
        "auth": len(s.jwt_secret) >= 32,
        "bedrock_guardrail": bool(s.bedrock_guardrail_id),
    }
