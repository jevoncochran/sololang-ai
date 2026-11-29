from typing import Annotated

from fastapi import Depends, HTTPException, status

from .config import Settings, get_settings
from .llm.openai_client import OpenAIStructuredLLM, get_openai_client
from .llm.types import StructuredLLM


def get_llm(settings: Annotated[Settings, Depends(get_settings)]) -> StructuredLLM:
    if settings.openai_api_key is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OPENAI_API_KEY is not configured",
        )
    return OpenAIStructuredLLM(get_openai_client(settings.openai_api_key.get_secret_value()))
