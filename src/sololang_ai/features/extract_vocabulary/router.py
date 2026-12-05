from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import Field, TypeAdapter, ValidationError

from ...auth import require_service_token
from ...common import LANGUAGE_CODE_PATTERN
from ...config import Settings, get_settings
from ...deps import get_llm
from ...images import InvalidImageError
from ...llm.types import StructuredLLM
from .schemas import MAX_CATEGORIES, CategoryRef, ExtractVocabularyResponse
from .service import extract_vocabulary

router = APIRouter(prefix="/v1", dependencies=[Depends(require_service_token)])

_categories_adapter: TypeAdapter[list[CategoryRef]] = TypeAdapter(
    Annotated[list[CategoryRef], Field(max_length=MAX_CATEGORIES)]
)


def _parse_categories(raw: str | None) -> list[CategoryRef]:
    # A multipart form can't hold nested data, so the list arrives as a JSON string.
    if raw is None or not raw.strip():
        return []
    try:
        return _categories_adapter.validate_json(raw)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"`categories` must be a JSON array of {{id, name, description?}} objects "
            f"(at most {MAX_CATEGORIES}): {exc.error_count()} problem(s) found.",
        ) from exc


@router.post(
    "/extract-vocabulary",
    response_model=ExtractVocabularyResponse,
    response_model_by_alias=True,
)
async def extract_vocabulary_endpoint(
    image: Annotated[UploadFile, File(description="A photo of a vocabulary list.")],
    target_language: Annotated[str, Form(alias="targetLanguage", pattern=LANGUAGE_CODE_PATTERN)],
    native_language: Annotated[str, Form(alias="nativeLanguage", pattern=LANGUAGE_CODE_PATTERN)],
    llm: Annotated[StructuredLLM, Depends(get_llm)],
    settings: Annotated[Settings, Depends(get_settings)],
    categories: Annotated[
        str | None,
        Form(
            description="JSON array of the learner's existing categories: "
            "[{id, name, description?}, ...]. The description is optional."
        ),
    ] = None,
) -> ExtractVocabularyResponse:
    category_refs = _parse_categories(categories)
    # Read one byte past the limit so an oversized upload is caught without loading all of it.
    data = await image.read(settings.max_image_bytes + 1)
    if len(data) > settings.max_image_bytes:
        raise InvalidImageError(
            f"The image is larger than {settings.max_image_bytes // (1024 * 1024)} MB.", 413
        )
    return await extract_vocabulary(
        data,
        target_language=target_language,
        native_language=native_language,
        categories=category_refs,
        llm=llm,
        settings=settings,
    )
