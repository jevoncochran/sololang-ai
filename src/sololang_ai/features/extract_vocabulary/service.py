import asyncio
from collections.abc import Sequence

from ...common import GenerationMeta
from ...config import Settings
from ...images import prepare_image
from ...llm.types import StructuredLLM
from .categories import resolve_category
from .checks import check_item, find_duplicate_terms, normalize_arabic
from .prompt import build_system_prompt, build_user_message, prompt_version
from .schemas import CategoryRef, ExtractedItemOut, ExtractVocabularyResponse, PageReading


async def extract_vocabulary(
    image_bytes: bytes,
    *,
    target_language: str,
    native_language: str,
    categories: Sequence[CategoryRef] = (),
    llm: StructuredLLM,
    settings: Settings,
) -> ExtractVocabularyResponse:
    # Pillow is CPU-bound, so keep it off the event loop.
    image = await asyncio.to_thread(prepare_image, image_bytes, max_side=settings.image_max_side)

    reading = await llm.generate(
        feature="extract_vocabulary",
        model=settings.extract_model,
        system=build_system_prompt(target_language),
        user=build_user_message(
            target_language=target_language,
            native_language=native_language,
            categories=categories,
        ),
        output_type=PageReading,
        images=[image],
        image_detail=settings.extract_image_detail,
        reasoning_effort=settings.extract_reasoning_effort,
    )

    duplicates = find_duplicate_terms(reading.items, target_language=target_language)
    is_arabic = target_language.lower().startswith("ar")
    items: list[ExtractedItemOut] = []
    for item in reading.items:
        warnings = check_item(item, target_language=target_language)
        suggested_category, category_warnings = resolve_category(item, categories)
        warnings.extend(category_warnings)
        key = (
            normalize_arabic(item.target_term.strip())
            if is_arabic
            else item.target_term.strip().casefold()
        )
        if key in duplicates:
            warnings.append("duplicate_in_photo")
        items.append(
            ExtractedItemOut.model_validate(
                {
                    **item.model_dump(),
                    "suggested_category": suggested_category,
                    "warnings": warnings,
                }
            )
        )

    return ExtractVocabularyResponse(
        items=items,
        page_notes=reading.page_notes,
        meta=GenerationMeta(
            model=settings.extract_model, prompt_version=prompt_version(target_language)
        ),
    )
