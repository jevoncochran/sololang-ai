"""Tests for the eval harness itself. These run offline: no model is called."""

from evals.cases import all_case_ids, load_case
from evals.run import run_case
from evals.scoring import Actual, CaseScore, Expected, normalize, score_case
from sololang_ai.common import PartOfSpeech
from sololang_ai.config import Settings
from sololang_ai.features.extract_vocabulary.schemas import PageReading

from .conftest import FakeLLM, make_item


def expected(
    target: str = "Asante",
    native: str = "Thank you",
    *,
    pos: str = "PHRASE",
    category: str = "greetings",
    sentence: str = "Asante sana.",
    translation: str = "Thank you very much.",
) -> Expected:
    return Expected(target, native, pos, category, sentence, translation)


def actual(
    target: str = "Asante",
    native: str = "Thank you",
    *,
    pos: str = "PHRASE",
    category: str | None = "greetings",
    sentence: str = "Asante sana.",
    translation: str = "Thank you very much.",
) -> Actual:
    return Actual(target, native, pos, category, sentence, translation)


def metric(name: str, score: CaseScore) -> tuple[int, int]:
    m = next(m for m in score.metrics if m.name == name)
    return m.passed, m.total


# ---- normalization ----


def test_normalize_ignores_case_punctuation_placeholders_and_spacing() -> None:
    assert normalize("  Habari ya   Jioni! ") == "habari ya jioni"
    assert normalize("Jina langu ni...") == "jina langu ni"
    assert normalize("Hi / Hello (formal)") == "hi hello formal"
    assert normalize("Tuonane tena.") == normalize("tuonane tena")


# ---- scoring ----


def test_a_perfect_answer_passes_everything() -> None:
    score = score_case([expected()], [actual()])
    assert score.ok
    assert score.extra == []


def test_punctuation_differences_are_not_misreadings() -> None:
    score = score_case([expected("Habari!")], [actual("Habari")])
    assert metric("terms read exactly", score) == (1, 1)


def test_a_missing_entry_lowers_found() -> None:
    score = score_case([expected("Asante"), expected("Kwaheri", "Goodbye")], [actual("Asante")])
    assert metric("entries found", score) == (1, 2)
    assert not score.ok
    assert score.results[1].actual is None


def test_an_extra_entry_is_reported() -> None:
    score = score_case([expected()], [actual(), actual("Pole", "Sorry")])
    assert [a.target for a in score.extra] == ["Pole"]
    assert metric("no extra entries", score) == (1, 2)


def test_a_small_misreading_still_finds_the_entry_but_is_not_exact() -> None:
    score = score_case(
        [expected("Ninafuraha kukutana na wewe")], [actual("Ninafuraha kukutana nawewe")]
    )
    assert metric("entries found", score) == (1, 1)
    assert metric("terms read exactly", score) == (0, 1)


def test_different_phrases_are_not_matched_by_accident() -> None:
    score = score_case([expected("Ninatoka...")], [actual("Unatoka wapi?")])
    assert score.results[0].actual is None
    assert [a.target for a in score.extra] == ["Unatoka wapi?"]


def test_each_model_entry_is_used_only_once() -> None:
    score = score_case([expected("Nzuri"), expected("Nzuri.")], [actual("Nzuri")])
    assert metric("entries found", score) == (1, 2)


def test_meaning_is_judged_by_similarity_not_equality() -> None:
    close = score_case([expected(native="Hi / Hello (formal)")], [actual(native="Hello (formal)")])
    far = score_case([expected(native="I am...")], [actual(native="My name is...")])
    assert metric("meaning correct", close) == (1, 1)
    assert metric("meaning correct", far) == (0, 1)


def test_part_of_speech_and_category_are_checked() -> None:
    score = score_case([expected()], [actual(pos="NOUN", category="Communication")])
    assert metric("part of speech", score) == (0, 1)
    assert metric("category", score) == (0, 1)


def test_a_missing_category_counts_as_wrong() -> None:
    assert metric("category", score_case([expected()], [actual(category=None)])) == (0, 1)


def test_category_must_match_exactly_including_lowercase() -> None:
    wanted = expected(category="basic phrases and greetings")
    right = score_case([wanted], [actual(category="basic  phrases and greetings")])
    capitalised = score_case([wanted], [actual(category="Basic phrases and greetings")])
    assert metric("category", right) == (1, 1)
    assert metric("category", capitalised) == (0, 1)


def test_category_names_must_be_lowercase() -> None:
    score = score_case(
        [expected(), expected("Kwaheri", "Goodbye")],
        [actual(category="greetings"), actual("Kwaheri", "Goodbye", category="Greetings")],
    )
    assert metric("category names lowercase", score) == (1, 2)
    assert not score.ok


def test_an_expected_example_that_is_missing_is_flagged() -> None:
    score = score_case([expected()], [actual(sentence="", translation="")])
    assert metric("example given where expected", score) == (0, 1)


def test_no_example_is_fine_when_none_is_expected() -> None:
    score = score_case(
        [expected(sentence="", translation="")], [actual(sentence="", translation="")]
    )
    assert metric("example given where expected", score) == (0, 0)
    assert score.ok


def test_an_unexpected_example_is_not_penalised() -> None:
    score = score_case([expected(sentence="", translation="")], [actual()])
    assert score.ok


def test_an_example_that_does_not_use_the_entry_is_flagged() -> None:
    score = score_case([expected()], [actual(sentence="Karibu sana.")])
    assert metric("examples use the entry", score) == (0, 1)
    assert ("Asante", "example sentence does not use the entry") in score.example_problems


def test_an_example_without_a_translation_is_flagged() -> None:
    score = score_case([expected()], [actual(translation="")])
    assert metric("examples have a translation", score) == (0, 1)


def test_a_placeholder_entry_is_found_inside_its_example() -> None:
    score = score_case(
        [expected("Jina langu ni...")],
        [actual("Jina langu ni...", sentence="Jina langu ni Jevon.")],
    )
    assert metric("examples use the entry", score) == (1, 1)


# ---- the Swahili notebook case ----


def test_the_case_files_load_and_the_photo_exists() -> None:
    assert "swahili-greetings-notebook" in all_case_ids()
    for case_id in all_case_ids():
        case = load_case(case_id)
        assert case.photo_path().is_file()
        assert case.expected


def test_every_gold_example_uses_its_entry_and_comes_as_a_pair() -> None:
    for case_id in all_case_ids():
        for entry in load_case(case_id).expected:
            has_sentence = bool(entry.example_sentence.strip())
            assert has_sentence == bool(entry.example_translation.strip()), entry.target
            if has_sentence:
                assert normalize(entry.target) in normalize(entry.example_sentence), entry.target


async def test_the_gold_answer_scores_perfectly_through_the_real_pipeline(
    settings: Settings,
) -> None:
    case = load_case("swahili-greetings-notebook")
    items = [
        make_item(
            target_term=e.target,
            native_term=e.native,
            transliteration="",
            part_of_speech=PartOfSpeech(e.part_of_speech),
            example_sentence=e.example_sentence,
            example_translation=e.example_translation,
            suggested_new_category=e.category,
        )
        for e in case.expected
    ]
    llm = FakeLLM(PageReading(items=items, page_notes=None))

    response, score = await run_case(case, llm, settings)

    assert score.ok, [(m.name, m.passed, m.total) for m in score.metrics if not m.ok]
    assert [m.rate for m in score.metrics] == [1.0] * len(score.metrics)
    assert response.meta.prompt_version == "extract-vocabulary/v5"
    # The learner's own categories were passed to the model.
    assert "communication" in str(llm.calls[0]["user"])
