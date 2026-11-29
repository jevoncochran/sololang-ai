"""The OpenAI wrapper, tested against a fake client (no network, no key)."""

import base64
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest

from sololang_ai.config import ReasoningEffort
from sololang_ai.features.extract_vocabulary.schemas import PageReading
from sololang_ai.llm.errors import LLMIncompleteError, LLMRefusalError, LLMUnavailableError
from sololang_ai.llm.openai_client import OpenAIStructuredLLM
from sololang_ai.llm.types import ImageInput

from .conftest import make_reading


class FakeResponses:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


def llm_with(responses: FakeResponses) -> OpenAIStructuredLLM:
    return OpenAIStructuredLLM(SimpleNamespace(responses=responses))  # type: ignore[arg-type]


def response(parsed: Any = None, output: list[Any] | None = None, status: str = "completed") -> Any:
    return SimpleNamespace(
        output_parsed=parsed,
        output=output or [],
        status=status,
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=50,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
            output_tokens_details=SimpleNamespace(reasoning_tokens=20),
        ),
    )


async def generate(
    llm: OpenAIStructuredLLM,
    effort: ReasoningEffort | None = "medium",
    images: tuple[ImageInput, ...] = (),
) -> PageReading:
    return await llm.generate(
        feature="extract_vocabulary",
        model="m",
        system="sys",
        user="usr",
        output_type=PageReading,
        images=images,
        image_detail="high",
        reasoning_effort=effort,
    )


async def test_returns_parsed_output_and_sends_text_and_image() -> None:
    expected = make_reading()
    responses = FakeResponses(response(parsed=expected))
    photo = ImageInput(data=b"jpeg-bytes", media_type="image/jpeg")

    assert await generate(llm_with(responses), images=(photo,)) == expected

    (call,) = responses.calls
    assert call["model"] == "m"
    assert call["text_format"] is PageReading
    assert call["reasoning"] == {"effort": "medium"}
    assert call["input"][0] == {"role": "system", "content": "sys"}
    text_part, image_part = call["input"][1]["content"]
    assert text_part == {"type": "input_text", "text": "usr"}
    assert image_part["type"] == "input_image"
    assert image_part["detail"] == "high"
    assert image_part["image_url"] == "data:image/jpeg;base64," + base64.b64encode(
        b"jpeg-bytes"
    ).decode("ascii")
    assert "temperature" not in call


async def test_omits_reasoning_when_effort_is_none() -> None:
    responses = FakeResponses(response(parsed=make_reading()))
    await generate(llm_with(responses), effort=None)
    assert "reasoning" not in responses.calls[0]


async def test_refusal_is_raised_with_the_models_message() -> None:
    refusal = SimpleNamespace(
        type="message", content=[SimpleNamespace(type="refusal", refusal="I can't help with that.")]
    )
    with pytest.raises(LLMRefusalError, match="can't help"):
        await generate(llm_with(FakeResponses(response(output=[refusal]))))


async def test_missing_output_without_refusal_is_incomplete() -> None:
    with pytest.raises(LLMIncompleteError, match="incomplete"):
        await generate(llm_with(FakeResponses(response(status="incomplete"))))


async def test_api_errors_become_unavailable() -> None:
    # The openai package uses httpx2 internally, so its errors expect an httpx2 request.
    request = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    error = openai.APIConnectionError(request=request)
    with pytest.raises(LLMUnavailableError):
        await generate(llm_with(FakeResponses(error=error)))
