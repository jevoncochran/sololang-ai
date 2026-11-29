"""Loading eval cases from evals/cases/<id>/case.json."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from sololang_ai.common import PartOfSpeech
from sololang_ai.features.extract_vocabulary.schemas import CategoryRef

from .scoring import Expected

CASES_DIR = Path(__file__).parent / "cases"


class ExpectedEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: str = Field(min_length=1)
    native: str = Field(min_length=1)
    part_of_speech: PartOfSpeech
    category: str = Field(min_length=1)
    # Both empty when no example sentence is needed for this entry.
    example_sentence: str = ""
    example_translation: str = ""
    # Why this expected answer differs from what is literally on the page, if it does.
    note: str | None = None


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    description: str
    photo: str
    target_language: str
    native_language: str
    categories: list[CategoryRef]
    expected: list[ExpectedEntry]

    def photo_path(self) -> Path:
        return CASES_DIR / self.id / self.photo

    def expected_entries(self) -> list[Expected]:
        return [
            Expected(
                target=e.target,
                native=e.native,
                part_of_speech=e.part_of_speech.value,
                category=e.category,
                example_sentence=e.example_sentence,
                example_translation=e.example_translation,
            )
            for e in self.expected
        ]


def load_case(case_id: str) -> Case:
    path = CASES_DIR / case_id / "case.json"
    return Case.model_validate_json(path.read_text(encoding="utf-8"))


def all_case_ids() -> list[str]:
    return sorted(p.parent.name for p in CASES_DIR.glob("*/case.json"))
