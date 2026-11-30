# sololang-ai

The AI service for SoloLang. It is small and stateless, and only `sololang-server` calls it.

Principles it is built around:
- It never touches the database. The server sends the context a request needs, gets structured JSON back, then validates and saves it.
- It only generates content or judges answers within constraints. It never decides what a learner studies; the deterministic study engine does.
- Every model result is validated twice: Pydantic checks its shape, then our own checks look at meaning and report `warnings`. Warnings never change or drop the model's answer; the learner reviews flagged entries.
- Uploaded photos are processed in memory and discarded. Nothing is stored.

Python 3.12, FastAPI, Pydantic v2, and the OpenAI Responses API (structured outputs).

## Setup

```bash
uv sync
cp .env.example .env   # then fill in SERVICE_TOKEN and OPENAI_API_KEY
```

## Run

```bash
uv run uvicorn sololang_ai.main:create_app --factory --reload --port 8000
```

Interactive API docs: <http://localhost:8000/docs>

## Endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/health` | none | liveness check, makes no model call |
| POST | `/v1/extract-vocabulary` | `X-Service-Token` | read a photo of a vocabulary list and return entries with every vocabulary-item field filled in |

Request and response bodies use camelCase, matching `sololang-server`. The OpenAPI spec is at `/openapi.json`.

### `POST /v1/extract-vocabulary`

`multipart/form-data` with fields `image` (the photo), `targetLanguage` (e.g. `ar`), `nativeLanguage` (e.g. `en`) and, optionally, `categories`: a JSON array of the learner's existing categories, `[{"id": "...", "name": "Nature", "description": "..."}]` (at most 200). The `description` is optional (up to 300 characters): it says what belongs in the category and what does not, and the model follows it when choosing between categories that overlap, such as geography (landforms) and languages and countries (political designations). The server sends one for the app's default categories and none for the learner's own. Without `categories`, every suggestion is a new category.

Returns `items`, one per entry in the photo, in page order. Each has `targetTerm`, `nativeTerm`, `transliteration`, `partOfSpeech`, `notes`, `exampleSentence`, `exampleTranslation` (the sentence in the learner's native language), `confidence` (`HIGH` or `LOW`), `suggestedCategory` and `warnings` (from our own checks; empty means none). It also returns `pageNotes` (anything the model wants the learner to know, such as an unreadable entry) and `meta` (`model` and `promptVersion`, to be stored with the data).

`suggestedCategory` is `{id, name, isNew}` or `null`. An existing category comes back with its `id` and `isNew: false`. A category that doesn't exist yet comes back with `id: null` and `isNew: true`; the server creates it only when the learner saves. A suggestion for an id we never sent is dropped and flagged `suggested_category_not_in_list`, and a new name that matches an existing category ignoring case resolves to the existing one.

Try it on a photo:

```bash
TOKEN=$(grep '^SERVICE_TOKEN=' .env | cut -d'"' -f2)
curl -s -X POST localhost:8000/v1/extract-vocabulary \
  -H "X-Service-Token: $TOKEN" \
  -F "image=@/path/to/photo.jpg" -F "targetLanguage=ar" -F "nativeLanguage=en" \
  | python3 -m json.tool
```

Photos are decoded, rotated upright, shrunk, and re-encoded as a new JPEG before being sent to the model. That strips all metadata, including GPS location. JPEG, PNG, WEBP and non-animated GIF are accepted; HEIC is not (convert it before uploading).

Errors have a stable `code`: `invalid_image` (400, 413 or 415), `refusal` (422), `incomplete` (502), `llm_unavailable` (503). A missing `OPENAI_API_KEY` also returns 503.

## Structure

```
src/sololang_ai/
  main.py       app factory, error mapping
  config.py     settings from environment / .env
  auth.py       shared-secret check for routes the server calls
  common.py     shared types (camelCase base, PartOfSpeech, generation metadata)
  images.py     photo validation and preparation
  llm/          the only code that knows about OpenAI
    types.py        StructuredLLM interface (what features depend on)
    openai_client.py  OpenAI implementation: structured outputs, images, refusals, usage logging
  features/
    extract_vocabulary/   schemas, prompt, checks, service, router, transliteration.toml
tests/          unit and API tests using a fake model (no key or network needed)
```

Feature code depends on `StructuredLLM`, never on the OpenAI SDK, so the provider can change in one place.

## Models

Each feature has its own model, reasoning-effort and image-detail setting so they can be tuned without code changes. Current OpenAI model names and prices change often; check OpenAI's models and pricing pages before choosing. OpenAI's docs do not mention handwriting or Arabic specifically, and they warn that non-Latin text and rotated text may be read less well, so quality on real photos has to be measured.

The `promptVersion` returned with every result should be stored by the server alongside the data. Bump `PROMPT_VERSION` in `features/extract_vocabulary/prompt.py` whenever the prompt or output schema changes meaningfully.

### Transliteration guides

How the model spells a language's words in plain ASCII is data, not code: one entry per language in `features/extract_vocabulary/transliteration.toml`, keyed by language code (`ar`, not `ar-EG`). A language with no entry gets a generic fallback: a simple learner romanization for non-Latin scripts, and nothing for Latin-script languages. To add or change a guide, edit that file and bump the entry's `version`. The returned `promptVersion` then reads like `extract-vocabulary/v6+ar.1`, so stored entries show which guide produced them. The file is read once at startup, so restart the service after editing it.

## Checks

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy
```


## Evals

Evals check how well the model reads real photos. A case is a photo plus the answer the learner expects, in `evals/cases/<name>/` (`photo.jpg` and `case.json`). The first case is the learner's own Swahili notebook page.

```bash
uv run python -m evals                 # every case, once
uv run python -m evals --case NAME     # one case
uv run python -m evals --runs 3        # repeat, since the model's answers vary
```

This calls OpenAI with the key in `.env`, so each run costs a little. It is not part of `pytest`. Each run prints a pass/target table per metric (entries found, terms read exactly, meaning, part of speech, category, example sentences), lists what went wrong entry by entry, prints the example sentences the model wrote so a person can judge them, and saves everything to `evals/results/` (ignored by git). The scoring is deterministic and has its own offline tests (`tests/test_evals.py`). Notes and reading-confidence warnings are not scored.

A case can leave things out of the scoring. An entry with no `category` is not scored on category (use this for an entry where two categories are both defensible, and say why in its `note`), and an entry with no `transliteration` is not scored on it. Each case lists the categories the learner has, here the app's 29 default categories with their descriptions, copied from `sololang-server/src/categories/default-categories.ts`. When that list changes, refresh the `categories` in every case so the evals test what the app really sends. Transliteration is compared exactly, capitals included, because in the Arabic scheme a capital letter is a heavy consonant. The check that an example sentence uses its entry lets a word change its ending, since Arabic and many other languages do. A case whose `photo.jpg` has not been added yet is skipped with a message.

To add a case, copy a folder in `evals/cases/`, replace the photo, and write the expected entries. Set `example_sentence` and `example_translation` together, or leave both empty when an entry needs no example.
