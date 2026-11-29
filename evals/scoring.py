"""Scores what the model read from a photo against the answer the learner expects.

Everything here is deterministic. It checks the things a rule can decide: was each entry found,
was it read correctly, is the meaning close, is the part of speech and category right, does the
example sentence use the entry and come with a translation. Whether an example sentence is
*good* Swahili (or Arabic, ...) is for a person to judge, so the runner prints those for reading.

Category names must match exactly, including being all lowercase. An entry that expects no
category (or no transliteration) is simply not scored on that.
Notes and reading-confidence warnings are deliberately not scored.
"""

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

# Two terms this similar are the same entry (the second may be a small misreading of the first).
SAME_ENTRY = 0.8
# A meaning this similar to the expected one counts as correct ("Hello (formal)" vs
# "Hi / Hello (formal)").
MEANING_CLOSE = 0.75


def normalize(text: str) -> str:
    """Lowercase, drop accents and punctuation (including '...'), and collapse spacing."""
    decomposed = unicodedata.normalize("NFKD", text).casefold()
    without_marks = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w\s]|_", " ", without_marks).split())


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


# A word in a sentence this similar to a term counts as that term in another form: Arabic and
# many other languages change a word's ending to fit the sentence.
WORD_FORM_CLOSE = 0.8


def uses_entry(term: str, sentence: str) -> bool:
    """Whether the sentence contains the term, allowing the word to change form."""
    key = normalize(term)
    if not key:
        return False
    text = normalize(sentence)
    if key in text:
        return True
    words = text.split()
    return all(
        any(SequenceMatcher(None, part, word).ratio() >= WORD_FORM_CLOSE for word in words)
        for part in key.split()
    )


@dataclass(frozen=True)
class Expected:
    target: str
    native: str
    part_of_speech: str
    category: str
    example_sentence: str  # in the target language; empty means no example is needed
    example_translation: str  # the same sentence in the native language
    # How the target term is written with Latin letters. Empty means it isn't evaluated (for a
    # language already written in Latin script, nothing is expected).
    transliteration: str = ""


@dataclass(frozen=True)
class Actual:
    target: str
    native: str
    part_of_speech: str
    category: str | None
    example_sentence: str
    example_translation: str
    transliteration: str = ""


@dataclass(frozen=True)
class EntryResult:
    expected: Expected
    actual: Actual | None  # None: the model did not find this entry
    term_similarity: float
    exact_term: bool
    meaning_ok: bool
    part_of_speech_ok: bool
    # True when the expected entry names no category: it isn't evaluated.
    category_ok: bool
    # True when the expected entry gives no transliteration: it isn't evaluated.
    transliteration_ok: bool
    # Only meaningful when the expected entry has an example sentence.
    example_given: bool


@dataclass(frozen=True)
class Metric:
    name: str
    passed: int
    total: int
    target: float  # the share that should pass for this metric to count as OK

    @property
    def rate(self) -> float:
        return self.passed / self.total if self.total else 1.0

    @property
    def ok(self) -> bool:
        return self.rate >= self.target


@dataclass(frozen=True)
class CaseScore:
    results: list[EntryResult]
    extra: list[Actual]  # entries the model returned that match nothing expected
    metrics: list[Metric]
    # Examples the model wrote, as (entry, problem) for the ones that break a rule.
    example_problems: list[tuple[str, str]]

    @property
    def ok(self) -> bool:
        return all(metric.ok for metric in self.metrics)


def _match(expected: list[Expected], actual: list[Actual]) -> dict[int, tuple[int, float]]:
    """Pair each expected entry with the model entry that reads most like it, one to one."""
    pairs = sorted(
        (
            (similarity(e.target, a.target), ei, ai)
            for ei, e in enumerate(expected)
            for ai, a in enumerate(actual)
        ),
        reverse=True,
    )
    matched: dict[int, tuple[int, float]] = {}
    used: set[int] = set()
    for score, ei, ai in pairs:
        if score < SAME_ENTRY:
            break
        if ei in matched or ai in used:
            continue
        matched[ei] = (ai, score)
        used.add(ai)
    return matched


def score_case(expected: list[Expected], actual: list[Actual]) -> CaseScore:
    matched = _match(expected, actual)

    results: list[EntryResult] = []
    for ei, entry in enumerate(expected):
        if ei not in matched:
            results.append(
                EntryResult(
                    entry,
                    None,
                    0.0,
                    False,
                    False,
                    False,
                    False,
                    False,
                    example_given=False,
                )
            )
            continue
        ai, term_similarity = matched[ei]
        got = actual[ai]
        results.append(
            EntryResult(
                expected=entry,
                actual=got,
                term_similarity=term_similarity,
                exact_term=normalize(entry.target) == normalize(got.target),
                meaning_ok=similarity(entry.native, got.native) >= MEANING_CLOSE,
                part_of_speech_ok=entry.part_of_speech == got.part_of_speech,
                # Exact on purpose: category names are always lowercase, so "Communication" is
                # wrong even though it names the right category.
                category_ok=not entry.category
                or (
                    got.category is not None
                    and " ".join(got.category.split()) == " ".join(entry.category.split())
                ),
                # Exact, including capitals: in the transliteration scheme a capital is a heavy
                # consonant, so "Sahra" and "sahra" are different spellings.
                transliteration_ok=not entry.transliteration
                or got.transliteration.strip() == entry.transliteration.strip(),
                example_given=bool(got.example_sentence.strip()),
            )
        )

    found = [r for r in results if r.actual is not None]
    extra = [a for ai, a in enumerate(actual) if ai not in {m[0] for m in matched.values()}]

    wants_example = [r for r in found if r.expected.example_sentence.strip()]
    produced = [r.actual for r in found if r.actual and r.actual.example_sentence.strip()]
    produced += [a for a in extra if a.example_sentence.strip()]

    example_problems: list[tuple[str, str]] = []
    examples_using_entry = 0
    has_translation = 0
    for a in produced:
        if uses_entry(a.target, a.example_sentence):
            examples_using_entry += 1
        else:
            example_problems.append((a.target, "example sentence does not use the entry"))
        if a.example_translation.strip():
            has_translation += 1
        else:
            example_problems.append((a.target, "example sentence has no translation"))

    category_names = [
        a.category for a in [r.actual for r in found if r.actual] + extra if a.category
    ]

    metrics = [
        Metric("entries found", len(found), len(expected), 0.9),
        Metric("no extra entries", len(found), len(actual), 0.9),
        Metric("terms read exactly", sum(r.exact_term for r in found), len(expected), 0.8),
        Metric("meaning correct", sum(r.meaning_ok for r in found), len(found), 0.85),
        Metric("part of speech", sum(r.part_of_speech_ok for r in found), len(found), 0.85),
        Metric(
            "transliteration",
            sum(r.transliteration_ok for r in found if r.expected.transliteration),
            sum(1 for r in found if r.expected.transliteration),
            0.7,
        ),
        Metric(
            "category",
            sum(r.category_ok for r in found if r.expected.category),
            sum(1 for r in found if r.expected.category),
            0.8,
        ),
        Metric(
            "category names lowercase",
            sum(name == name.lower() for name in category_names),
            len(category_names),
            1.0,
        ),
        Metric(
            "example given where expected",
            sum(r.example_given for r in wants_example),
            len(wants_example),
            0.8,
        ),
        Metric("examples use the entry", examples_using_entry, len(produced), 0.9),
        Metric("examples have a translation", has_translation, len(produced), 0.95),
    ]
    return CaseScore(
        results=results, extra=extra, metrics=metrics, example_problems=example_problems
    )
