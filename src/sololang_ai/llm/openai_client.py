import base64
import logging
import time
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import openai
from openai import AsyncOpenAI
from openai.types.responses import (
    EasyInputMessageParam,
    ResponseInputImageParam,
    ResponseInputMessageContentListParam,
    ResponseInputParam,
    ResponseInputTextParam,
)

from ..config import ImageDetail, ReasoningEffort
from .errors import LLMIncompleteError, LLMRefusalError, LLMUnavailableError
from .types import ImageInput, T

logger = logging.getLogger("sololang_ai.llm")


@lru_cache
def get_openai_client(api_key: str) -> AsyncOpenAI:
    return AsyncOpenAI(api_key=api_key, timeout=120.0, max_retries=2)


class OpenAIStructuredLLM:
    """StructuredLLM backed by the OpenAI Responses API with Pydantic structured outputs."""

    def __init__(self, client: AsyncOpenAI) -> None:
        self._client = client

    async def generate(
        self,
        *,
        feature: str,
        model: str,
        system: str,
        user: str,
        output_type: type[T],
        images: Sequence[ImageInput] = (),
        image_detail: ImageDetail | None = None,
        reasoning_effort: ReasoningEffort | None = None,
    ) -> T:
        text_part: ResponseInputTextParam = {"type": "input_text", "text": user}
        content: ResponseInputMessageContentListParam = [text_part]
        for image in images:
            encoded = base64.b64encode(image.data).decode("ascii")
            image_part: ResponseInputImageParam = {
                "type": "input_image",
                "image_url": f"data:{image.media_type};base64,{encoded}",
                "detail": image_detail or "auto",
            }
            content.append(image_part)

        # temperature / top_p are deliberately not sent: current GPT-6.x models reject them.
        extra: dict[str, Any] = {}
        if reasoning_effort is not None:
            extra["reasoning"] = {"effort": reasoning_effort}

        messages: ResponseInputParam = [
            EasyInputMessageParam(role="system", content=system),
            EasyInputMessageParam(role="user", content=content),
        ]

        started = time.perf_counter()
        try:
            response = await self._client.responses.parse(
                model=model,
                input=messages,
                text_format=output_type,
                **extra,
            )
        except openai.APIError as exc:
            logger.warning("llm_error feature=%s model=%s error=%s", feature, model, exc)
            raise LLMUnavailableError(str(exc)) from exc

        _log_usage(feature, model, len(images), response, time.perf_counter() - started)

        parsed = response.output_parsed
        if isinstance(parsed, output_type):
            return parsed

        refusal = _find_refusal(response)
        if refusal is not None:
            raise LLMRefusalError(refusal)
        raise LLMIncompleteError(f"No structured output (status={response.status})")


def _find_refusal(response: Any) -> str | None:
    for item in getattr(response, "output", None) or []:
        if getattr(item, "type", None) != "message":
            continue
        for part in getattr(item, "content", None) or []:
            if getattr(part, "type", None) == "refusal":
                return str(getattr(part, "refusal", "") or "The model declined this request.")
    return None


def _log_usage(
    feature: str, model: str, image_count: int, response: Any, elapsed_seconds: float
) -> None:
    # Only counts and sizes are logged, never prompts or image content.
    usage = getattr(response, "usage", None)
    input_details = getattr(usage, "input_tokens_details", None)
    output_details = getattr(usage, "output_tokens_details", None)
    logger.info(
        "llm_call feature=%s model=%s images=%d input_tokens=%s cached_tokens=%s "
        "output_tokens=%s reasoning_tokens=%s latency_ms=%d",
        feature,
        model,
        image_count,
        getattr(usage, "input_tokens", None),
        getattr(input_details, "cached_tokens", None),
        getattr(usage, "output_tokens", None),
        getattr(output_details, "reasoning_tokens", None),
        round(elapsed_seconds * 1000),
    )
