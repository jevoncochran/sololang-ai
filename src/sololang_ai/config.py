from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ReasoningEffort = Literal["none", "low", "medium", "high", "xhigh", "max"]
ImageDetail = Literal["low", "high", "auto", "original"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Shared secret that sololang-server sends in the X-Service-Token header.
    service_token: SecretStr

    # Optional so the service (and its tests) can start without a key; endpoints that call
    # the model return 503 until one is configured.
    openai_api_key: SecretStr | None = None

    # Reading vocabulary from a photo. Each feature gets its own model settings so it can be
    # tuned without code changes.
    extract_model: str = "gpt-6.2-sol"
    extract_reasoning_effort: ReasoningEffort = "medium"
    extract_image_detail: ImageDetail = "high"

    # Uploaded photos larger than this are rejected; accepted photos are shrunk so the longest
    # side is at most image_max_side pixels before they are sent to the model.
    max_image_bytes: int = 10 * 1024 * 1024
    image_max_side: int = 2048

    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # required fields (SERVICE_TOKEN) come from the environment
