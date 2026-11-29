from sololang_ai.features.extract_vocabulary.checks import (
    check_item,
    find_duplicate_terms,
    normalize_arabic,
)

from .conftest import make_item


def test_normalize_arabic_ignores_vowel_marks_alef_forms_and_lookalikes() -> None:
    assert normalize_arabic("وَادِي") == "وادي"
    assert normalize_arabic("أَرْض") == normalize_arabic("ارض")
    assert normalize_arabic("کتاب") == normalize_arabic("كتاب")  # Persian ک vs Arabic ك


def test_clean_item_has_no_warnings() -> None:
    assert check_item(make_item(), target_language="ar") == []


def test_flags_columns_that_look_swapped() -> None:
    item = make_item(target_term="fire", native_term="نار")
    warnings = check_item(item, target_language="ar")
    assert "target_term_not_arabic_script" in warnings
    assert "native_term_contains_arabic_script" in warnings


def test_flags_example_without_the_term() -> None:
    item = make_item(example_sentence="ذهبنا إلى البحر.")
    assert "example_sentence_missing_target_term" in check_item(item, target_language="ar")


def test_vowel_marks_in_the_example_do_not_cause_a_false_warning() -> None:
    item = make_item(target_term="وادي", example_sentence="نَزَلْنَا إِلَى الْوَادِي.")
    assert "example_sentence_missing_target_term" not in check_item(item, target_language="ar")


def test_flags_bad_transliteration() -> None:
    assert "transliteration_empty" in check_item(
        make_item(transliteration=" "), target_language="ar"
    )
    assert "transliteration_not_plain_ascii" in check_item(
        make_item(transliteration="nār"), target_language="ar"
    )


def test_script_checks_are_skipped_for_other_languages() -> None:
    item = make_item(target_term="Tal", native_term="valley", example_sentence="Das Tal ist grün.")
    assert check_item(item, target_language="de") == []


def test_finds_duplicates_even_when_vowel_marks_differ() -> None:
    items = [make_item(target_term="وادي"), make_item(target_term="وَادِي"), make_item()]
    assert find_duplicate_terms(items, target_language="ar") == {"وادي"}


def test_flags_a_sentence_with_no_translation() -> None:
    item = make_item(example_translation=" ")
    assert "example_translation_missing" in check_item(item, target_language="ar")
    assert "example_translation_missing" in check_item(item, target_language="sw")


def test_no_translation_is_expected_when_there_is_no_sentence() -> None:
    item = make_item(example_sentence="", example_translation="")
    assert "example_translation_missing" not in check_item(item, target_language="sw")


def test_an_empty_example_sentence_is_not_flagged() -> None:
    item = make_item(example_sentence="", example_translation="")
    assert check_item(item, target_language="ar") == []
