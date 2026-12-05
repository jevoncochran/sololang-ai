"""Categories can carry a description, which tells the model what belongs where."""

import json

from fastapi.testclient import TestClient

from sololang_ai.features.extract_vocabulary.prompt import (
    PROMPT_VERSION,
    build_system_prompt,
    build_user_message,
)
from sololang_ai.features.extract_vocabulary.schemas import CategoryRef

from .conftest import FakeLLM, make_item, make_reading
from .test_extract_api import post_with_categories

GEOGRAPHY = "Landforms and physical features only: mountains, rivers, deserts."


def test_descriptions_reach_the_model_and_a_category_without_one_is_unchanged(
    client: TestClient, auth_headers: dict[str, str], fake_llm: FakeLLM
) -> None:
    fake_llm.result = make_reading(make_item())
    categories = [
        {"id": "cat-geo", "name": "geography", "description": GEOGRAPHY},
        {"id": "cat-mine", "name": "sky and space"},
    ]

    response = post_with_categories(client, auth_headers, json.dumps(categories))

    assert response.status_code == 200
    (call,) = fake_llm.calls
    assert json.loads(str(call["user"]))["existing_categories"] == [
        {"id": "cat-geo", "name": "geography", "description": GEOGRAPHY},
        {"id": "cat-mine", "name": "sky and space"},  # no "description" key at all
    ]


def test_an_empty_description_is_treated_as_none() -> None:
    message = json.loads(
        build_user_message(
            target_language="ar",
            native_language="en",
            categories=[CategoryRef(id="c1", name="food", description="")],
        )
    )

    assert message["existing_categories"] == [{"id": "c1", "name": "food"}]


def test_a_very_long_description_is_rejected_without_calling_the_model(
    client: TestClient, auth_headers: dict[str, str], fake_llm: FakeLLM
) -> None:
    too_long = [{"id": "c1", "name": "food", "description": "x" * 301}]

    response = post_with_categories(client, auth_headers, json.dumps(too_long))

    assert response.status_code == 422
    assert fake_llm.calls == []


def test_the_prompt_tells_the_model_to_follow_descriptions() -> None:
    prompt = build_system_prompt("ar")

    assert "description" in prompt
    assert "Follow the description" in prompt


def test_prompt_version_was_bumped_for_this_change() -> None:
    assert PROMPT_VERSION == "extract-vocabulary/v6"
