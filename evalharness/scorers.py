"""Pluggable scorers, each returning a normalized score in ``[0, 1]``.

A scorer is a callable ``(actual, case, params, client) -> ScoreResult``. Simple
scorers ignore ``client``; ``llm_judge`` uses it to grade a response against a
rubric. Register new scorers with the :func:`register` decorator and look them up
by name with :func:`get_scorer`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from .dataset import EvalCase
from .llm import Client


@dataclass(frozen=True)
class ScoreResult:
    """The outcome of a single scorer: a score in ``[0, 1]`` and a detail string."""

    score: float
    detail: str


Scorer = Callable[[str, EvalCase, Mapping[str, object], "Client | None"], ScoreResult]

_REGISTRY: dict[str, Scorer] = {}


def register(name: str) -> Callable[[Scorer], Scorer]:
    """Register a scorer under ``name``."""

    def decorator(fn: Scorer) -> Scorer:
        _REGISTRY[name] = fn
        return fn

    return decorator


def get_scorer(name: str) -> Scorer:
    """Look up a registered scorer by name."""

    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown scorer {name!r}; registered: {sorted(_REGISTRY)}") from None


def available_scorers() -> list[str]:
    """Return the names of all registered scorers."""

    return sorted(_REGISTRY)


@register("exact_match")
def exact_match(actual, case, params, client=None):
    ignore_case = bool(params.get("ignore_case", False))
    strip = bool(params.get("strip", True))
    lhs, rhs = actual, case.expected
    if strip:
        lhs, rhs = lhs.strip(), rhs.strip()
    if ignore_case:
        lhs, rhs = lhs.lower(), rhs.lower()
    ok = lhs == rhs
    detail = "exact match" if ok else f"expected {rhs!r}, got {lhs!r}"
    return ScoreResult(1.0 if ok else 0.0, detail)


@register("contains")
def contains(actual, case, params, client=None):
    needle = str(params.get("substring", case.expected))
    ignore_case = bool(params.get("ignore_case", False))
    hay, sub = actual, needle
    if ignore_case:
        hay, sub = hay.lower(), sub.lower()
    ok = sub in hay
    detail = f"found {needle!r}" if ok else f"missing {needle!r}"
    return ScoreResult(1.0 if ok else 0.0, detail)


@register("regex_match")
def regex_match(actual, case, params, client=None):
    pattern = str(params.get("pattern", case.expected))
    flags = re.IGNORECASE if params.get("ignore_case") else 0
    try:
        compiled = re.compile(pattern, flags)
    except re.error as exc:
        return ScoreResult(0.0, f"invalid regex {pattern!r}: {exc}")
    match = compiled.search(actual)
    if match:
        return ScoreResult(1.0, f"matched {pattern!r} at index {match.start()}")
    return ScoreResult(0.0, f"no match for {pattern!r}")


_NUMBER = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


@register("numeric_tolerance")
def numeric_tolerance(actual, case, params, client=None):
    tolerance = float(params.get("tolerance", 1e-6))
    relative = bool(params.get("relative", False))
    expected_value = _first_number(case.expected)
    actual_value = _first_number(actual)
    if expected_value is None or actual_value is None:
        return ScoreResult(
            0.0,
            f"could not parse a number from actual={actual!r} expected={case.expected!r}",
        )
    difference = abs(actual_value - expected_value)
    threshold = tolerance * abs(expected_value) if relative else tolerance
    ok = difference <= threshold
    detail = f"|{actual_value:g} - {expected_value:g}| = {difference:g} (tolerance {threshold:g})"
    return ScoreResult(1.0 if ok else 0.0, detail)


def _first_number(text: str) -> float | None:
    match = _NUMBER.search(text)
    if not match:
        return None
    try:
        return float(match.group())
    except ValueError:  # pragma: no cover - regex guarantees a valid float
        return None


DEFAULT_RUBRIC = (
    "Rate how well the response answers the question and matches the reference "
    "answer, on a scale of 1 (poor) to 5 (excellent)."
)


@register("llm_judge")
def llm_judge(actual, case, params, client):
    if client is None:
        raise ValueError("llm_judge requires an LLM client; pass one or run with --mock")
    rubric = str(params.get("rubric", DEFAULT_RUBRIC))
    min_score = int(params.get("min_score", 1))
    max_score = int(params.get("max_score", 5))
    prompt = _judge_prompt(rubric, case, actual, min_score, max_score)
    system = "You are a strict evaluator. Respond with a score and a one-line rationale."
    raw = client.complete(prompt, system=system)
    value, rationale = parse_judge_response(raw, min_score, max_score)
    span = max_score - min_score
    normalized = (value - min_score) / span if span > 0 else 0.0
    return ScoreResult(round(normalized, 4), f"score {value:g}/{max_score}: {rationale}")


def _judge_prompt(rubric: str, case: EvalCase, actual: str, min_score: int, max_score: int) -> str:
    return (
        f"{rubric}\n\n"
        f"Question:\n{case.input}\n\n"
        f"Reference answer:\n{case.expected}\n\n"
        f"Response to grade:\n{actual}\n\n"
        f"Reply with 'Score: <{min_score}-{max_score}>' on the first line and a short "
        f"'Rationale: ...' on the second line."
    )


_SCORE_LABEL = re.compile(r"score\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_FRACTION = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*/\s*[0-9]+")
_ANY_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")


def parse_judge_response(text: str, min_score: int = 1, max_score: int = 5) -> tuple[float, str]:
    """Defensively extract a numeric score and rationale from a judge response.

    Handles JSON objects, ``Score: N`` lines, ``N/M`` fractions, and bare
    numbers. Out-of-range scores are clamped; if no number is found the score
    falls back to ``min_score``.
    """

    rationale = _extract_rationale(text)
    value = _extract_score(text)
    if value is None:
        return float(min_score), f"could not parse a score; defaulting to {min_score}"
    clamped = max(float(min_score), min(float(max_score), value))
    return clamped, rationale


def _extract_score(text: str) -> float | None:
    stripped = text.strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict) and "score" in obj:
            return float(obj["score"])
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    for pattern in (_SCORE_LABEL, _FRACTION, _ANY_NUMBER):
        match = pattern.search(text)
        if match:
            return float(match.group(1) if match.groups() else match.group())
    return None


def _extract_rationale(text: str) -> str:
    try:
        obj = json.loads(text.strip())
        if isinstance(obj, dict):
            for key in ("rationale", "reason", "explanation"):
                if isinstance(obj.get(key), str):
                    return obj[key]
    except (json.JSONDecodeError, ValueError):
        pass
    for line in text.splitlines():
        if "rationale" in line.lower() or "reason" in line.lower():
            _, _, rest = line.partition(":")
            if rest.strip():
                return rest.strip()
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return "(no rationale)"
