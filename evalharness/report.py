"""Render a markdown report from a run, and diff two runs for regressions.

:func:`render_report` turns one run into a readable markdown summary.
:func:`diff` compares two runs case-by-case and classifies each shared case as a
regression, improvement, or unchanged; :func:`render_diff` formats the result.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class CaseDelta:
    """The before/after mean score for a single case shared by two runs."""

    id: str
    before: float
    after: float

    @property
    def delta(self) -> float:
        return round(self.after - self.before, 4)


@dataclass(frozen=True)
class DiffResult:
    """Classified differences between two runs."""

    regressions: list[CaseDelta]
    improvements: list[CaseDelta]
    unchanged: list[CaseDelta]
    added: list[str]
    removed: list[str]
    mean_before: float
    mean_after: float


def diff(run_a: Mapping, run_b: Mapping, epsilon: float = 1e-6) -> DiffResult:
    """Compare two runs by per-case mean score.

    A case whose score drops by more than ``epsilon`` is a regression; one that
    rises by more than ``epsilon`` is an improvement; anything else is unchanged.
    Cases present in only one run are reported as added/removed.
    """

    before = {c["id"]: float(c["mean_score"]) for c in run_a["cases"]}
    after = {c["id"]: float(c["mean_score"]) for c in run_b["cases"]}

    regressions: list[CaseDelta] = []
    improvements: list[CaseDelta] = []
    unchanged: list[CaseDelta] = []
    for cid in sorted(before.keys() & after.keys()):
        delta = CaseDelta(cid, before[cid], after[cid])
        if delta.after < delta.before - epsilon:
            regressions.append(delta)
        elif delta.after > delta.before + epsilon:
            improvements.append(delta)
        else:
            unchanged.append(delta)

    return DiffResult(
        regressions=regressions,
        improvements=improvements,
        unchanged=unchanged,
        added=sorted(after.keys() - before.keys()),
        removed=sorted(before.keys() - after.keys()),
        mean_before=float(run_a["summary"]["mean_score"]),
        mean_after=float(run_b["summary"]["mean_score"]),
    )


def render_report(run: Mapping) -> str:
    """Render a single run as a markdown report."""

    summary = run["summary"]
    lines = [f"# Evaluation report: {run['run_id']}", ""]
    lines.append(f"- Target: `{run.get('target')}`")
    if run.get("model"):
        lines.append(f"- Model: `{run['model']}`")
    lines.append(f"- Created: {run.get('created_at')}")
    lines.append(f"- Cases: {summary['n_cases']}")
    lines.append(f"- Mean score: {summary['mean_score']:.3f}")
    lines.append(f"- Mean latency: {summary['mean_latency_ms']:.1f} ms")
    lines.append("")

    lines.append("## Scores by tag")
    lines.append("")
    lines.append("| Tag | Cases | Mean score |")
    lines.append("| --- | ----: | ---------: |")
    for tag, info in summary["by_tag"].items():
        lines.append(f"| {tag} | {info['n']} | {info['mean_score']:.3f} |")
    lines.append("")

    lines.append("## Cases")
    lines.append("")
    lines.append("| Case | Tags | Score | Latency (ms) |")
    lines.append("| --- | --- | ----: | ----: |")
    for case in run["cases"]:
        tags = ", ".join(case["tags"])
        lines.append(
            f"| {case['id']} | {tags} | {case['mean_score']:.3f} | {case['latency_ms']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_diff(result: DiffResult, name_a: str = "run A", name_b: str = "run B") -> str:
    """Render a :class:`DiffResult` as a markdown regression report."""

    lines = ["# Regression diff", ""]
    lines.append(f"- {name_a} mean score: {result.mean_before:.3f}")
    lines.append(f"- {name_b} mean score: {result.mean_after:.3f}")
    lines.append(f"- Overall delta: {result.mean_after - result.mean_before:+.3f}")
    lines.append(
        f"- Regressions: {len(result.regressions)} | "
        f"Improvements: {len(result.improvements)} | "
        f"Unchanged: {len(result.unchanged)}"
    )
    lines.append("")

    _delta_section(lines, "Regressions", result.regressions)
    _delta_section(lines, "Improvements", result.improvements)

    for title, ids in (("Added cases", result.added), ("Removed cases", result.removed)):
        if ids:
            lines.append(f"## {title}")
            lines.append("")
            lines.extend(f"- {cid}" for cid in ids)
            lines.append("")
    return "\n".join(lines)


def _delta_section(lines: list[str], title: str, deltas: list[CaseDelta]) -> None:
    lines.append(f"## {title}")
    lines.append("")
    if not deltas:
        lines.append("_none_")
        lines.append("")
        return
    lines.append("| Case | Before | After | Delta |")
    lines.append("| --- | ----: | ----: | ----: |")
    for d in deltas:
        lines.append(f"| {d.id} | {d.before:.3f} | {d.after:.3f} | {d.delta:+.3f} |")
    lines.append("")
