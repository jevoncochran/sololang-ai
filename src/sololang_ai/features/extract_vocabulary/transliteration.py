"""Per-language transliteration guides, loaded from transliteration.toml."""

import tomllib
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

GUIDES_PATH = Path(__file__).with_name("transliteration.toml")


class TransliterationGuide(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    version: int = Field(ge=1)
    guide: str = Field(min_length=1)


_GUIDES = TypeAdapter(dict[str, TransliterationGuide])


def load_guides(path: Path = GUIDES_PATH) -> dict[str, TransliterationGuide]:
    """Read and validate a guides file. Raises if it is malformed, so a typo fails at startup."""
    with path.open("rb") as file:
        guides = _GUIDES.validate_python(tomllib.load(file))
    for code in guides:
        if code != language_key(code):
            raise ValueError(f"Guide key {code!r} must be a lowercase language code like 'ar'")
    return guides


@lru_cache(maxsize=1)
def _guides() -> dict[str, TransliterationGuide]:
    return load_guides()


def language_key(code: str) -> str:
    """ "ar-EG" and "AR" both become "ar"."""
    return code.strip().lower().replace("_", "-").split("-")[0]


def get_guide(language_code: str) -> TransliterationGuide | None:
    return _guides().get(language_key(language_code))
