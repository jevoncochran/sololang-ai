"""Types shared by every feature."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel


class CamelModel(BaseModel):
    """API-facing models use camelCase to match sololang-server's JSON."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class PartOfSpeech(StrEnum):
    # Must match the PartOfSpeech enum in sololang-server's Prisma schema.
    NOUN = "NOUN"
    VERB = "VERB"
    ADJECTIVE = "ADJECTIVE"
    ADVERB = "ADVERB"
    PRONOUN = "PRONOUN"
    PREPOSITION = "PREPOSITION"
    CONJUNCTION = "CONJUNCTION"
    PHRASE = "PHRASE"
    OTHER = "OTHER"


class GenerationMeta(CamelModel):
    """Which model and prompt produced a result, so the server can store it with the data."""

    model: str
    prompt_version: str


# BCP-47-style language codes as stored by sololang-server, e.g. "ar", "ar-EG", "en".
LANGUAGE_CODE_PATTERN = r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$"
