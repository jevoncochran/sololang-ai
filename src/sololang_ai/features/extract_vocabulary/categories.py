"""Turn the model's category suggestion into something the server can trust.

This is the one place we change what the model returned, and only because an unusable suggestion
(an id we never sent) is not something a learner could review. Everything else about a suggestion
is left for the learner to accept or change on the review screen.
"""

import unicodedata
from collections.abc import Sequence

from .schemas import CategoryRef, ExtractedItem, SuggestedCategory

MAX_NEW_CATEGORY_NAME_LENGTH = 60


def normalize_category_name(name: str) -> str:
    """Tidy spacing and lowercase. Matches normalizeCategoryName in sololang-server, which stores
    category names this way, so a new category is suggested exactly as it would be saved."""
    return " ".join(unicodedata.normalize("NFC", name).split()).lower()


def resolve_category(
    item: ExtractedItem, categories: Sequence[CategoryRef]
) -> tuple[SuggestedCategory | None, list[str]]:
    """Return the suggestion to show for an item, plus any warnings about the model's attempt."""
    by_id = {category.id: category for category in categories}
    by_name: dict[str, CategoryRef] = {}
    for category in categories:
        by_name.setdefault(normalize_category_name(category.name), category)

    unknown_id = False
    if item.suggested_category_id:
        match = by_id.get(item.suggested_category_id)
        if match is not None:
            return SuggestedCategory(id=match.id, name=match.name, is_new=False), []
        unknown_id = True

    new_name = normalize_category_name(item.suggested_new_category or "")
    if not new_name:
        return None, ["suggested_category_not_in_list"] if unknown_id else []
    if len(new_name) > MAX_NEW_CATEGORY_NAME_LENGTH:
        return None, ["suggested_category_invalid_name"]

    # "Food" when "food" already exists means the existing one, not a near-duplicate.
    existing = by_name.get(normalize_category_name(new_name))
    if existing is not None:
        return SuggestedCategory(id=existing.id, name=existing.name, is_new=False), []
    return SuggestedCategory(id=None, name=new_name, is_new=True), []
