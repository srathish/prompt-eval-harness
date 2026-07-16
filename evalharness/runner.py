"""Run a target over a dataset, score each case, and aggregate the results.

A *target* is the thing under test: either a Python callable resolved from a
``module:attr`` reference, or a ``model + prompt template`` that calls an LLM.
Each case is timed, scored by every applicable scorer, and the run is written as
a timestamped JSON file under ``runs/``.
"""

from __future__ import annotations

import importlib
import json
import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from .dataset import EvalCase
from .llm import Client
from .scorers import get_scorer


@dataclass(frozen=True)
class ScorerSpec:
    """A configured scorer plus the tags it applies to (empty = all cases)."""

    name: str
    tags: tuple[str, ...] = ()
    params: Mapping[str, object] = field(default_factory=dict)

    def applies_to(self, case: EvalCase) -> bool:
        return not self.tags or bool(set(self.tags) & set(case.tags))


class Target(Protocol):
    """Something that turns a case input into a response string."""

    name: str

    def run(self, case: EvalCase) -> str: ...


class CallableTarget:
    """Wraps a plain ``fn(input: str) -> str`` callable."""

    def __init__(self, name: str, fn) -> None:
        self.name = name
        self._fn = fn

    def run(self, case: EvalCase) -> str:
        return str(self._fn(case.input))


class PromptTemplateTarget:
    """Renders a prompt template and asks an LLM client to complete it."""

    def __init__(self, template: str, client: Client, name: str = "prompt") -> None:
        self.name = name
        self._template = template
        self._client = client

    def run(self, case: EvalCase) -> str:
        prompt = self._template.format(input=case.input)
        return self._client.complete(prompt)


def load_callable(ref: str):
    """Resolve a ``module:attr`` reference to a callable."""

    module_name, sep, attr = ref.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"callable ref must be 'module:attr', got {ref!r}")
    module = importlib.import_module(module_name)
    fn = getattr(module, attr, None)
    if fn is None:
        raise ValueError(f"{module_name!r} has no attribute {attr!r}")
    if not callable(fn):
        raise ValueError(f"{ref!r} is not callable")
    return fn


def build_target(spec: Mapping[str, object], client: Client | None = None) -> Target:
    """Build a target from a config fragment."""

    kind = spec.get("type")
    if kind == "python":
        ref = str(spec["ref"])
        return CallableTarget(ref, load_callable(ref))
    if kind == "prompt":
        if client is None:
            raise ValueError("a 'prompt' target requires an LLM client")
        template = str(spec.get("template", "{input}"))
        return PromptTemplateTarget(template, client, name=str(spec.get("name", "prompt")))
    raise ValueError(f"unknown target type {kind!r}")


def parse_scorer_specs(entries: Sequence[Mapping[str, object]]) -> list[ScorerSpec]:
    """Turn config scorer entries into :class:`ScorerSpec` objects."""

    specs: list[ScorerSpec] = []
    for entry in entries:
        name = entry.get("name")
        if not isinstance(name, str):
            raise ValueError(f"scorer entry needs a string 'name': {entry!r}")
        tags = tuple(entry.get("tags", ()))  # type: ignore[arg-type]
        params = entry.get("params", {})
        if not isinstance(params, Mapping):
            raise ValueError(f"scorer 'params' must be an object: {entry!r}")
        specs.append(ScorerSpec(name=name, tags=tags, params=params))
    return specs


def run_evaluation(
    dataset: Sequence[EvalCase],
    target: Target,
    scorer_specs: Sequence[ScorerSpec],
    client: Client | None = None,
) -> dict:
    """Run ``target`` over ``dataset`` and return a run dictionary."""

    cases_out: list[dict] = []
    for case in dataset:
        start = time.perf_counter()
        actual = target.run(case)
        latency_ms = (time.perf_counter() - start) * 1000.0

        scores: list[dict] = []
        for spec in scorer_specs:
            if not spec.applies_to(case):
                continue
            result = get_scorer(spec.name)(actual, case, spec.params, client)
            scores.append({"scorer": spec.name, "score": result.score, "detail": result.detail})

        mean_score = statistics.fmean(s["score"] for s in scores) if scores else 0.0
        cases_out.append(
            {
                "id": case.id,
                "tags": list(case.tags),
                "input": case.input,
                "expected": case.expected,
                "actual": actual,
                "latency_ms": round(latency_ms, 3),
                "mean_score": round(mean_score, 4),
                "scores": scores,
            }
        )

    return {
        "run_id": _new_run_id(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "target": target.name,
        "model": getattr(client, "model", None),
        "summary": summarize(cases_out),
        "cases": cases_out,
    }


def summarize(cases: Sequence[Mapping[str, object]]) -> dict:
    """Aggregate per-case results into overall and per-tag statistics."""

    if not cases:
        return {"n_cases": 0, "mean_score": 0.0, "mean_latency_ms": 0.0, "by_tag": {}}

    mean_score = statistics.fmean(float(c["mean_score"]) for c in cases)
    mean_latency = statistics.fmean(float(c["latency_ms"]) for c in cases)

    by_tag: dict[str, list[float]] = {}
    for case in cases:
        for tag in case["tags"]:  # type: ignore[union-attr]
            by_tag.setdefault(tag, []).append(float(case["mean_score"]))

    by_tag_summary = {
        tag: {"n": len(scores), "mean_score": round(statistics.fmean(scores), 4)}
        for tag, scores in sorted(by_tag.items())
    }
    return {
        "n_cases": len(cases),
        "mean_score": round(mean_score, 4),
        "mean_latency_ms": round(mean_latency, 3),
        "by_tag": by_tag_summary,
    }


def write_run(run: Mapping[str, object], runs_dir: str | Path = "runs") -> Path:
    """Write a run dictionary to ``runs_dir/<run_id>.json`` and return the path."""

    directory = Path(runs_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{run['run_id']}.json"
    path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    return path


def _new_run_id() -> str:
    return "run-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%f")
