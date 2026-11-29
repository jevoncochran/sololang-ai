from sololang_ai.features.extract_vocabulary.categories import resolve_category
from sololang_ai.features.extract_vocabulary.schemas import CategoryRef, SuggestedCategory

from .conftest import make_item

NATURE = CategoryRef(id="cat-nature", name="Nature")
HOME = CategoryRef(id="cat-home", name="Home")


def test_existing_id_resolves_to_that_category() -> None:
    item = make_item(suggested_category_id="cat-home")
    assert resolve_category(item, [NATURE, HOME]) == (
        SuggestedCategory(id="cat-home", name="Home", is_new=False),
        [],
    )


def test_existing_id_wins_even_if_a_new_name_is_also_given() -> None:
    item = make_item(suggested_category_id="cat-home", suggested_new_category="Rooms")
    suggestion, warnings = resolve_category(item, [HOME])
    assert suggestion == SuggestedCategory(id="cat-home", name="Home", is_new=False)
    assert warnings == []


def test_unknown_id_is_dropped_with_a_warning() -> None:
    item = make_item(suggested_category_id="nope")
    assert resolve_category(item, [NATURE]) == (None, ["suggested_category_not_in_list"])


def test_unknown_id_with_a_usable_new_name_falls_back_to_the_name() -> None:
    item = make_item(suggested_category_id="nope", suggested_new_category="Travel")
    assert resolve_category(item, [NATURE]) == (
        SuggestedCategory(id=None, name="travel", is_new=True),
        [],
    )


def test_new_name_is_new_when_nothing_matches() -> None:
    item = make_item(suggested_new_category="  Kitchen  ")
    suggestion, warnings = resolve_category(item, [NATURE])
    assert suggestion == SuggestedCategory(id=None, name="kitchen", is_new=True)
    assert warnings == []


def test_new_name_matching_an_existing_one_ignoring_case_and_spacing_uses_the_existing() -> None:
    item = make_item(suggested_new_category="living   room")
    existing = CategoryRef(id="cat-lr", name="Living Room")
    assert resolve_category(item, [NATURE, existing]) == (
        SuggestedCategory(id="cat-lr", name="Living Room", is_new=False),
        [],
    )


def test_no_suggestion_is_fine() -> None:
    assert resolve_category(make_item(), [NATURE]) == (None, [])
    assert resolve_category(make_item(suggested_new_category="   "), [NATURE]) == (None, [])


def test_overlong_new_name_is_dropped_with_a_warning() -> None:
    item = make_item(suggested_new_category="x" * 61)
    assert resolve_category(item, []) == (None, ["suggested_category_invalid_name"])


def test_a_new_category_is_always_lowercase_with_tidy_spacing() -> None:
    item = make_item(suggested_new_category="  Basic   Phrases And GREETINGS ")
    suggestion, _ = resolve_category(item, [NATURE])
    assert suggestion == SuggestedCategory(id=None, name="basic phrases and greetings", is_new=True)
