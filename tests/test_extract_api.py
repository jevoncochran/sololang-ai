import io
import json

from fastapi.testclient import TestClient
from httpx2 import Response
from PIL import Image

from sololang_ai.llm.errors import LLMIncompleteError, LLMRefusalError, LLMUnavailableError
from sololang_ai.llm.types import ImageInput

from .conftest import FakeLLM, image_bytes, make_item, make_reading

URL = "/v1/extract-vocabulary"
FORM = {"targetLanguage": "ar", "nativeLanguage": "en"}


def post(
    client: TestClient,
    headers: dict[str, str],
    *,
    data: bytes | None = None,
    form: dict[str, str] | None = None,
    filename: str = "page.png",
) -> Response:
    files = {"image": (filename, data if data is not None else image_bytes(), "image/png")}
    return client.post(URL, files=files, data=form or FORM, headers=headers)


def test_requires_service_token(client: TestClient) -> None:
    assert post(client, {}).status_code == 401


def test_returns_camel_case_items_with_meta(
    client: TestClient, auth_headers: dict[str, str], fake_llm: FakeLLM
) -> None:
    fake_llm.result = make_reading(
        make_item(),
        make_item(target_term="شجرة", native_term="tree", example_sentence="الشجرة كبيرة."),
        page_notes="One entry at the bottom was too faint to read.",
    )

    response = post(client, auth_headers)

    assert response.status_code == 200
    data = response.json()
    assert [item["nativeTerm"] for item in data["items"]] == ["fire", "tree"]
    first = data["items"][0]
    assert first["targetTerm"] == "نار"
    assert first["partOfSpeech"] == "NOUN"
    assert first["exampleSentence"] == "النار حارة."
    assert first["exampleTranslation"] == "The fire is hot."
    assert first["confidence"] == "HIGH"
    assert first["warnings"] == []
    assert data["pageNotes"] == "One entry at the bottom was too faint to read."
    assert data["meta"] == {"model": "test-model", "promptVersion": "extract-vocabulary/v5+ar.1"}


def test_model_receives_a_prepared_jpeg_and_the_language_codes(
    client: TestClient, auth_headers: dict[str, str], fake_llm: FakeLLM
) -> None:
    post(client, auth_headers, data=image_bytes("PNG", size=(5000, 2500)))

    (call,) = fake_llm.calls
    assert call["feature"] == "extract_vocabulary"
    assert '"target_language": "ar"' in str(call["user"])
    assert call["detail"] == "high"
    images = call["images"]
    assert isinstance(images, list) and len(images) == 1
    image = images[0]
    assert isinstance(image, ImageInput)
    assert image.media_type == "image/jpeg"
    assert Image.open(io.BytesIO(image.data)).size == (2048, 1024)  # shrunk, same proportions


def test_flags_duplicates_and_bad_entries_but_returns_everything(
    client: TestClient, auth_headers: dict[str, str], fake_llm: FakeLLM
) -> None:
    fake_llm.result = make_reading(
        make_item(),
        make_item(),  # exact duplicate of the first
        make_item(target_term="fire", native_term="نار"),  # columns swapped
    )

    items = post(client, auth_headers).json()["items"]

    assert len(items) == 3
    assert "duplicate_in_photo" in items[0]["warnings"]
    assert "duplicate_in_photo" in items[1]["warnings"]
    assert "target_term_not_arabic_script" in items[2]["warnings"]


def test_empty_page_returns_no_items_and_the_models_explanation(
    client: TestClient, auth_headers: dict[str, str], fake_llm: FakeLLM
) -> None:
    fake_llm.result = make_reading(page_notes="No vocabulary visible.")
    fake_llm.result.items = []

    data = post(client, auth_headers).json()

    assert data["items"] == []
    assert data["pageNotes"] == "No vocabulary visible."


def test_rejects_bad_uploads_without_calling_the_model(
    client: TestClient, auth_headers: dict[str, str], fake_llm: FakeLLM
) -> None:
    not_an_image = post(client, auth_headers, data=b"hello")
    assert not_an_image.status_code == 400
    assert not_an_image.json()["code"] == "invalid_image"

    too_big = post(client, auth_headers, data=b"x" * 200_001)
    assert too_big.status_code == 413

    assert fake_llm.calls == []


def test_validates_language_codes(client: TestClient, auth_headers: dict[str, str]) -> None:
    response = post(
        client, auth_headers, form={"targetLanguage": "not a code!", "nativeLanguage": "en"}
    )
    assert response.status_code == 422


def test_model_failures_map_to_http_errors(
    client: TestClient, auth_headers: dict[str, str], fake_llm: FakeLLM
) -> None:
    cases = [
        (LLMRefusalError("declined"), 422, "refusal"),
        (LLMIncompleteError("cut off"), 502, "incomplete"),
        (LLMUnavailableError("timeout"), 503, "llm_unavailable"),
    ]
    for error, status, code in cases:
        fake_llm.result = error
        response = post(client, auth_headers)
        assert response.status_code == status
        assert response.json()["code"] == code


CATEGORIES = [{"id": "cat-nature", "name": "Nature"}, {"id": "cat-home", "name": "Home"}]


def post_with_categories(
    client: TestClient, headers: dict[str, str], categories: str | None
) -> Response:
    files = {"image": ("page.png", image_bytes(), "image/png")}
    data = dict(FORM) if categories is None else {**FORM, "categories": categories}
    return client.post(URL, files=files, data=data, headers=headers)


def test_sends_existing_categories_to_the_model_and_returns_suggestions(
    client: TestClient, auth_headers: dict[str, str], fake_llm: FakeLLM
) -> None:
    fake_llm.result = make_reading(
        make_item(suggested_category_id="cat-nature"),
        make_item(target_term="شجرة", native_term="tree", suggested_new_category="Plants"),
        make_item(target_term="ماء", native_term="water"),
    )

    response = post_with_categories(client, auth_headers, json.dumps(CATEGORIES))

    assert response.status_code == 200
    (call,) = fake_llm.calls
    sent = json.loads(str(call["user"]))
    assert sent["existing_categories"] == CATEGORIES
    first, second, third = response.json()["items"]
    assert first["suggestedCategory"] == {"id": "cat-nature", "name": "Nature", "isNew": False}
    assert second["suggestedCategory"] == {"id": None, "name": "plants", "isNew": True}
    assert third["suggestedCategory"] is None


def test_an_id_we_never_sent_is_dropped_with_a_warning(
    client: TestClient, auth_headers: dict[str, str], fake_llm: FakeLLM
) -> None:
    fake_llm.result = make_reading(make_item(suggested_category_id="made-up-id"))

    (item,) = post_with_categories(client, auth_headers, json.dumps(CATEGORIES)).json()["items"]

    assert item["suggestedCategory"] is None
    assert "suggested_category_not_in_list" in item["warnings"]


def test_works_with_no_categories_at_all(
    client: TestClient, auth_headers: dict[str, str], fake_llm: FakeLLM
) -> None:
    fake_llm.result = make_reading(make_item(suggested_new_category="Nature"))

    for categories in (None, "", "[]"):
        data = post_with_categories(client, auth_headers, categories).json()
        assert data["items"][0]["suggestedCategory"]["isNew"] is True

    assert all(json.loads(str(c["user"]))["existing_categories"] == [] for c in fake_llm.calls)


def test_rejects_malformed_categories_without_calling_the_model(
    client: TestClient, auth_headers: dict[str, str], fake_llm: FakeLLM
) -> None:
    too_many = json.dumps([{"id": str(i), "name": "x"} for i in range(201)])
    for bad in ("not json", '{"id": "a"}', '[{"id": "a"}]', '[{"id": "", "name": "x"}]', too_many):
        response = post_with_categories(client, auth_headers, bad)
        assert response.status_code == 422, bad

    assert fake_llm.calls == []
