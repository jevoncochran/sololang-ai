from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from sololang_ai.features.extract_vocabulary.checks import check_item
from sololang_ai.features.extract_vocabulary.prompt import (
    PROMPT_VERSION,
    build_system_prompt,
    prompt_version,
)
from sololang_ai.features.extract_vocabulary.transliteration import (
    get_guide,
    language_key,
    load_guides,
)

from .conftest import FakeLLM, image_bytes, make_item, make_reading
from .test_extract_api import post

ARABIC_SCHEME = "heavy consonants as capitals"
GENERIC_RULE = "simple, consistent learner romanization"


def test_language_codes_are_matched_by_their_language_part() -> None:
    assert language_key("AR") == "ar"
    assert language_key("ar-EG") == "ar"
    assert language_key("ar_EG") == "ar"
    assert get_guide("ar-EG") == get_guide("ar")


def test_only_languages_with_a_guide_get_one() -> None:
    assert get_guide("ar") is not None
    assert get_guide("sw") is None
    assert get_guide("hi") is None


def test_arabic_prompt_contains_the_arabic_scheme() -> None:
    prompt = build_system_prompt("ar")
    assert ARABIC_SCHEME in prompt
    assert GENERIC_RULE not in prompt


@pytest.mark.parametrize("code", ["sw", "hi", "ja", "es"])
def test_other_languages_get_the_generic_rule_and_no_arabic_scheme(code: str) -> None:
    prompt = build_system_prompt(code)
    assert GENERIC_RULE in prompt
    assert ARABIC_SCHEME not in prompt


def test_prompt_asks_for_a_translated_example() -> None:
    assert "example_translation" in build_system_prompt("sw")


def test_prompt_no_longer_assumes_handwriting() -> None:
    prompt = build_system_prompt("sw")
    assert "usually handwritten" not in prompt
    assert "screenshot" in prompt
    assert "textbook" in prompt


def test_version_records_the_guide_that_was_used() -> None:
    guide = get_guide("ar")
    assert guide is not None
    assert prompt_version("ar") == f"{PROMPT_VERSION}+ar.{guide.version}"
    assert prompt_version("sw") == PROMPT_VERSION


def test_transliteration_checks_follow_the_guide_not_the_language_name() -> None:
    # Swahili has no guide, so an empty transliteration is expected and not flagged.
    swahili = make_item(
        target_term="kitabu",
        native_term="book",
        transliteration="",
        example_sentence="Kitabu ni kizuri.",
        example_translation="The book is nice.",
    )
    assert check_item(swahili, target_language="sw") == []
    # Arabic has a guide, so an empty one is flagged.
    assert "transliteration_empty" in check_item(
        make_item(transliteration=""), target_language="ar"
    )


def test_swahili_request_end_to_end(
    client: TestClient, auth_headers: dict[str, str], fake_llm: FakeLLM
) -> None:
    fake_llm.result = make_reading(
        make_item(
            target_term="asante",
            native_term="thank you",
            transliteration="",
            example_sentence="Asante sana.",
            example_translation="Thank you very much.",
        )
    )

    response = post(
        client,
        auth_headers,
        data=image_bytes(),
        form={"targetLanguage": "sw", "nativeLanguage": "en"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["items"][0]["warnings"] == []
    assert data["items"][0]["exampleTranslation"] == "Thank you very much."
    assert data["meta"]["promptVersion"] == PROMPT_VERSION
    system = str(fake_llm.calls[-1]["system"])
    assert GENERIC_RULE in system
    assert ARABIC_SCHEME not in system


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "guides.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_valid_guides_file_loads(tmp_path: Path) -> None:
    path = _write(tmp_path, '[ja]\nname = "Japanese"\nversion = 2\nguide = "Use Hepburn."\n')
    assert load_guides(path)["ja"].version == 2


@pytest.mark.parametrize(
    "text",
    [
        '[ja]\nname = "Japanese"\nguide = "x"\n',  # missing version
        '[ja]\nname = "Japanese"\nversion = 0\nguide = "x"\n',  # version must be >= 1
        '[ja]\nname = "Japanese"\nversion = 1\nguide = ""\n',  # empty guide
        '[ja]\nname = "Japanese"\nversion = 1\nguide = "x"\nextra = 1\n',  # unknown field
    ],
)
def test_a_malformed_guides_file_is_rejected(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValidationError):
        load_guides(_write(tmp_path, text))


def test_guide_keys_must_be_plain_language_codes(tmp_path: Path) -> None:
    path = _write(tmp_path, '["ar-EG"]\nname = "Arabic"\nversion = 1\nguide = "x"\n')
    with pytest.raises(ValueError, match="lowercase language code"):
        load_guides(path)
