from enum import StrEnum

from pydantic import BaseModel, Field

from ...common import CamelModel, GenerationMeta, PartOfSpeech


class Confidence(StrEnum):
    HIGH = "HIGH"
    LOW = "LOW"


# ---------- What the model must return (snake_case, strict-schema friendly) ----------
# Every field is required (optional values are `X | None` without a default), which is what
# OpenAI structured outputs expects. Field descriptions are sent to the model as guidance.
# The fields mirror the columns of sololang-server's VocabularyItem (minus categories).


class ExtractedItem(BaseModel):
    target_term: str = Field(
        description="The word or phrase in the language being learned, transcribed exactly as "
        "written in the photo. Do not correct it or add vowel marks."
    )
    native_term: str = Field(
        description="Its meaning in the learner's native language, transcribed as written."
    )
    transliteration: str = Field(
        description="Plain-ASCII pronunciation guide for the target term, following the "
        "transliteration scheme in the instructions."
    )
    part_of_speech: PartOfSpeech
    notes: str | None = Field(
        description="A short note only when genuinely useful, for example 'Plural of ...'. "
        "Null otherwise. Never invent etymology."
    )
    example_sentence: str = Field(
        description="One short, natural, beginner-level sentence in the target language that "
        "uses the term in the same form as written. Empty when the entry is already a complete "
        "sentence that stands on its own."
    )
    example_translation: str = Field(
        description="The example sentence translated into the learner's native language. Empty "
        "only when the example sentence is empty."
    )
    confidence: Confidence = Field(
        description="LOW if the handwriting or print was hard to read and the transcription "
        "is a best guess; HIGH otherwise."
    )
    suggested_category_id: str | None = Field(
        description="The id of one of the learner's existing categories, exactly as given, if one "
        "clearly fits this item. Null otherwise."
    )
    suggested_new_category: str | None = Field(
        description="Only when no existing category fits: a short new category name (1 to 3 "
        "words) in the learner's native language, in lowercase. Null otherwise. Never set both "
        "this and suggested_category_id."
    )


class PageReading(BaseModel):
    items: list[ExtractedItem] = Field(description="One item per vocabulary entry, in page order.")
    page_notes: str | None = Field(
        description="Anything the learner should know about the photo: entries that could not "
        "be read, a cut-off page, or that no vocabulary was visible. Null if nothing to say."
    )


# ---------- API contract ----------

MAX_CATEGORIES = 200


class CategoryRef(BaseModel):
    """One of the learner's existing categories, sent by the server with the request."""

    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=100)
    # What belongs in the category, and what does not. Sent for the app's default categories; the
    # learner's own categories have none.
    description: str | None = Field(default=None, max_length=300)


class SuggestedCategory(CamelModel):
    id: str | None  # null when the category does not exist yet (is_new)
    name: str
    is_new: bool


class ExtractedItemOut(CamelModel):
    target_term: str
    native_term: str
    transliteration: str
    part_of_speech: PartOfSpeech
    notes: str | None
    example_sentence: str
    example_translation: str
    confidence: Confidence
    suggested_category: SuggestedCategory | None
    # Added by our own code checks, not by the model. Empty means all checks passed.
    warnings: list[str]


class ExtractVocabularyResponse(CamelModel):
    items: list[ExtractedItemOut]
    page_notes: str | None
    meta: GenerationMeta
