import io
from collections.abc import Iterator, Sequence

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import BaseModel, SecretStr

from sololang_ai.common import PartOfSpeech
from sololang_ai.config import ImageDetail, ReasoningEffort, Settings
from sololang_ai.deps import get_llm
from sololang_ai.features.extract_vocabulary.schemas import (
    Confidence,
    ExtractedItem,
    PageReading,
)
from sololang_ai.llm.types import ImageInput, T
from sololang_ai.main import create_app

TOKEN = "test-token"


def make_item(**overrides: object) -> ExtractedItem:
    data: dict[str, object] = {
        "target_term": "نار",
        "native_term": "fire",
        "transliteration": "naar",
        "part_of_speech": PartOfSpeech.NOUN,
        "notes": None,
        "example_sentence": "النار حارة.",
        "example_translation": "The fire is hot.",
        "confidence": Confidence.HIGH,
        "suggested_category_id": None,
        "suggested_new_category": None,
    }
    data.update(overrides)
    return ExtractedItem.model_validate(data)


def make_reading(*items: ExtractedItem, page_notes: str | None = None) -> PageReading:
    return PageReading(items=list(items) or [make_item()], page_notes=page_notes)


def image_bytes(fmt: str = "PNG", size: tuple[int, int] = (64, 32), color: str = "white") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


class FakeLLM:
    """Stands in for the model provider; records calls and returns a canned result."""

    def __init__(self, result: BaseModel | Exception) -> None:
        self.result = result
        self.calls: list[dict[str, object]] = []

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
        self.calls.append(
            {
                "feature": feature,
                "model": model,
                "system": system,
                "user": user,
                "images": list(images),
                "detail": image_detail,
                "effort": reasoning_effort,
            }
        )
        if isinstance(self.result, Exception):
            raise self.result
        assert isinstance(self.result, output_type)
        return self.result


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        service_token=SecretStr(TOKEN),
        openai_api_key=SecretStr("sk-test"),
        extract_model="test-model",
        max_image_bytes=200_000,
    )


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM(make_reading())


@pytest.fixture
def client(settings: Settings, fake_llm: FakeLLM) -> Iterator[TestClient]:
    app = create_app(settings)
    app.dependency_overrides[get_llm] = lambda: fake_llm
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def auth_headers() -> dict[str, str]:
    return {"X-Service-Token": TOKEN}
