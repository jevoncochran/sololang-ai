"""Deterministic checks on model output.

The model's JSON is already schema-valid by the time it gets here. These checks look at things the
schema can't express. They only produce warnings: they never reject, drop or rewrite what the
model returned, so the learner reviews every flagged entry before anything is saved.

Script checks only run for Arabic. Transliteration checks run for any language that has a guide
in transliteration.toml. Other target languages currently get only the generic checks.
"""

import re

from .schemas import ExtractedItem
from .transliteration import get_guide

# Arabic vowel marks, Quranic annotation marks, and tatweel (elongation).
_ARABIC_MARKS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭـ]")
_ALEF_VARIANTS = re.compile("[آأإٱ]")
_ARABIC_LETTERS = re.compile("[ء-يٮ-ۓ]")
# Letters that look identical to Arabic ones but belong to Persian/Urdu keyboards.
_LOOKALIKES = str.maketrans({"ی": "ي", "ى": "ي", "ک": "ك"})


def normalize_arabic(text: str) -> str:
    """Strip vowel marks and unify look-alike letters so spelling variants compare equal."""
    return _ALEF_VARIANTS.sub("ا", _ARABIC_MARKS.sub("", text)).translate(_LOOKALIKES)


def contains_arabic_letters(text: str) -> bool:
    return _ARABIC_LETTERS.search(text) is not None


def check_item(item: ExtractedItem, *, target_language: str) -> list[str]:
    warnings: list[str] = []

    if not item.target_term.strip() or not item.native_term.strip():
        warnings.append("empty_term")

    if item.example_sentence.strip() and not item.example_translation.strip():
        warnings.append("example_translation_missing")

    is_arabic = target_language.lower().startswith("ar")

    if is_arabic:
        if not contains_arabic_letters(item.target_term):
            warnings.append("target_term_not_arabic_script")
        if contains_arabic_letters(item.native_term):
            warnings.append("native_term_contains_arabic_script")

    if get_guide(target_language) is not None:
        if not item.transliteration.strip():
            warnings.append("transliteration_empty")
        elif not item.transliteration.isascii():
            warnings.append("transliteration_not_plain_ascii")

    # An example sentence is optional, so there is nothing to check when there isn't one.
    if is_arabic and item.example_sentence.strip():
        if not contains_arabic_letters(item.example_sentence):
            warnings.append("example_sentence_not_arabic_script")
        elif normalize_arabic(item.target_term) not in normalize_arabic(item.example_sentence):
            # Arabic inflection can legitimately change a word's form, so this is a flag only.
            warnings.append("example_sentence_missing_target_term")

    return warnings


def find_duplicate_terms(items: list[ExtractedItem], *, target_language: str) -> set[str]:
    """Normalized target terms that appear more than once on the page."""
    normalize = normalize_arabic if target_language.lower().startswith("ar") else str.casefold
    seen: set[str] = set()
    duplicates: set[str] = set()
    for item in items:
        key = normalize(item.target_term.strip())
        if key in seen:
            duplicates.add(key)
        seen.add(key)
    return duplicates
