"""All tunable settings, read from the environment and .env."""

from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    # no RAG_ prefix: one key for embeddings and generation; missing key fails at startup
    gemini_api_key: str = Field(validation_alias=AliasChoices("GEMINI_API_KEY"))

    weaviate_host: str = "localhost"
    weaviate_http_port: int = 8080
    weaviate_grpc_port: int = 50051
    collection: str = "DocChunk"

    latest_version: Literal["v1", "v2"] = "v2"

    top_k: int = Field(5, ge=1, le=20)
    hybrid_alpha: float = Field(0.5, ge=0.0, le=1.0)
    max_distance: float = Field(0.55, gt=0.0, lt=2.0)   # calibrate with run_evals --calibrate

    llm_model: str = "gemini-3.5-flash-lite"
