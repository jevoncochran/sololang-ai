from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

from pydantic import BaseModel

from ..config import ImageDetail, ReasoningEffort

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class ImageInput:
    data: bytes
    media_type: str  # e.g. "image/jpeg"


class StructuredLLM(Protocol):
    """The only thing feature code knows about the model provider.

    Feature code builds prompts and Pydantic output types; this interface turns them into a
    validated object. Everything provider-specific lives behind it (llm/openai_client.py).
    """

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
    ) -> T: ...
