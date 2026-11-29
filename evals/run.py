"""Runs eval cases against the real model and reports how close it got.

    uv run python -m evals                  # every case, once
    uv run python -m evals --case NAME      # one case
    uv run python -m evals --runs 3         # repeat, because the model's answers vary

This calls OpenAI with the key in .env, so it costs a little each time it runs. It is not part
of `pytest`. Results are also saved to evals/results/ (ignored by git).
"""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from sololang_ai.config import Settings
from sololang_ai.features.extract_vocabulary.schemas import ExtractVocabularyResponse
from sololang_ai.features.extract_vocabulary.service import extract_vocabulary
from sololang_ai.llm.openai_client import OpenAIStructuredLLM, get_openai_client
from sololang_ai.llm.types import StructuredLLM

from .cases import Case, all_case_ids, load_case
from .scoring import Actual, CaseScore, score_case

RESULTS_DIR = Path(__file__).parent / "results"


def to_actual(response: ExtractVocabularyResponse) -> list[Actual]:
    return [
        Actual(
            target=item.target_term,
            native=item.native_term,
            part_of_speech=item.part_of_speech.value,
            category=item.suggested_category.name if item.suggested_category else None,
            example_sentence=item.example_sentence,
            example_translation=item.example_translation,
            transliteration=item.transliteration,
        )
        for item in response.items
    ]


async def run_case(
    case: Case,
    llm: StructuredLLM,
    settings: Settings,
    photo: bytes | None = None,
) -> tuple[ExtractVocabularyResponse, CaseScore]:
    """Reads the case's photo (or `photo`, which tests pass in) and scores the result."""
    response = await extract_vocabulary(
        photo if photo is not None else case.photo_path().read_bytes(),
        target_language=case.target_language,
        native_language=case.native_language,
        categories=case.categories,
        llm=llm,
        settings=settings,
    )
    return response, score_case(case.expected_entries(), to_actual(response))


def format_report(case: Case, response: ExtractVocabularyResponse, score: CaseScore) -> str:
    lines = [
        f"== {case.id}",
        f"   model {response.meta.model}, prompt {response.meta.prompt_version}",
        "",
        f"   {'metric':<32}{'result':>8}   target",
    ]
    for m in score.metrics:
        mark = "ok  " if m.ok else "FAIL"
        lines.append(f"   {m.name:<32}{f'{m.passed}/{m.total}':>8}   {m.target:.0%}  {mark}")

    lines += ["", "   Entry by entry (only what went wrong):"]
    clean = True
    for r in score.results:
        if r.actual is None:
            lines.append(f"   - NOT FOUND: {r.expected.target}  ({r.expected.native})")
            clean = False
            continue
        problems: list[str] = []
        if not r.exact_term:
            problems.append(f'read "{r.actual.target}" instead of "{r.expected.target}"')
        if not r.meaning_ok:
            problems.append(f'meaning "{r.actual.native}", wanted "{r.expected.native}"')
        if not r.part_of_speech_ok:
            problems.append(f"{r.actual.part_of_speech}, wanted {r.expected.part_of_speech}")
        if not r.category_ok:
            problems.append(f'category "{r.actual.category}", wanted "{r.expected.category}"')
        if not r.transliteration_ok:
            got, want = r.actual.transliteration, r.expected.transliteration
            problems.append(f'transliteration "{got}", wanted "{want}"')
        if r.expected.example_sentence.strip() and not r.example_given:
            problems.append("no example sentence")
        if problems:
            clean = False
            lines.append(f"   - {r.expected.target}: " + "; ".join(problems))
    for a in score.extra:
        clean = False
        lines.append(f'   - EXTRA entry the page does not have: "{a.target}" ({a.native})')
    for entry, problem in score.example_problems:
        clean = False
        lines.append(f"   - {entry}: {problem}")
    if clean:
        lines.append("   (nothing)")

    lines += ["", "   Examples the model wrote (judge these by eye):"]
    for item in response.items:
        if item.example_sentence.strip():
            lines.append(f"   {item.target_term}")
            lines.append(f"       {item.example_sentence}")
            lines.append(f"       {item.example_translation}")
        else:
            lines.append(f"   {item.target_term}   (no example)")
    return "\n".join(lines)


async def main_async(case_ids: list[str], runs: int) -> int:
    settings = Settings()
    if settings.openai_api_key is None:
        print("OPENAI_API_KEY is not set in .env, so there is no model to run the evals on.")
        return 2
    llm = OpenAIStructuredLLM(get_openai_client(settings.openai_api_key.get_secret_value()))

    all_ok = True
    saved: list[dict[str, object]] = []
    for case_id in case_ids:
        case = load_case(case_id)
        if not case.has_photo():
            print(f"\n[{case_id}] skipped: no photo yet (add {case.photo_path()})")
            continue
        for run in range(1, runs + 1):
            print(f"\n[{case_id}] run {run} of {runs} ...", file=sys.stderr)
            response, score = await run_case(case, llm, settings)
            print(format_report(case, response, score))
            all_ok = all_ok and score.ok
            saved.append(
                {
                    "case": case_id,
                    "run": run,
                    "meta": response.meta.model_dump(by_alias=True),
                    "ok": score.ok,
                    "metrics": [
                        {"name": m.name, "passed": m.passed, "total": m.total, "target": m.target}
                        for m in score.metrics
                    ],
                    "entries": [asdict(r) for r in score.results],
                    "extra": [asdict(a) for a in score.extra],
                    "response": response.model_dump(by_alias=True),
                }
            )

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to {out}")
    return 0 if all_ok else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the extraction evals against the real model.")
    parser.add_argument("--case", action="append", help="case id (repeatable); default: all")
    parser.add_argument("--runs", type=int, default=1, help="times to run each case")
    args = parser.parse_args()
    case_ids = args.case or all_case_ids()
    sys.exit(asyncio.run(main_async(case_ids, args.runs)))
