"""Load and validate golden eval cases from a JSONL file.

Each line is a JSON object with ``id``, ``input``, ``expected`` and an optional
``tags`` list. Malformed rows raise :class:`DatasetError` with a
``path:line: message`` prefix so problems are easy to locate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


class DatasetError(ValueError):
    """Raised when a dataset file contains a malformed row."""


@dataclass(frozen=True)
class EvalCase:
    """A single evaluation case from the golden dataset."""

    id: str
    input: str
    expected: str
    tags: tuple[str, ...] = ()


def load_dataset(path: str | Path) -> list[EvalCase]:
    """Parse a JSONL dataset into a list of :class:`EvalCase`.

    Blank lines and ``//`` comment lines are ignored. Duplicate ids and
    malformed rows raise :class:`DatasetError`.
    """

    path = Path(path)
    if not path.exists():
        raise DatasetError(f"dataset file not found: {path}")

    cases: list[EvalCase] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for lineno, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line or line.startswith("//"):
                continue
            case = _parse_row(line, lineno, path)
            if case.id in seen:
                raise DatasetError(f"{path}:{lineno}: duplicate case id {case.id!r}")
            seen.add(case.id)
            cases.append(case)

    if not cases:
        raise DatasetError(f"{path}: dataset is empty")
    return cases


def _parse_row(line: str, lineno: int, path: Path) -> EvalCase:
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from exc
    if not isinstance(obj, dict):
        raise DatasetError(f"{path}:{lineno}: each row must be a JSON object")

    case_id = obj.get("id")
    if not isinstance(case_id, str) or not case_id:
        raise DatasetError(f"{path}:{lineno}: 'id' must be a non-empty string")

    if "input" not in obj:
        raise DatasetError(f"{path}:{lineno}: missing required field 'input'")
    case_input = obj["input"]
    if not isinstance(case_input, str):
        raise DatasetError(f"{path}:{lineno}: 'input' must be a string")

    if "expected" not in obj:
        raise DatasetError(f"{path}:{lineno}: missing required field 'expected'")
    expected = _coerce_expected(obj["expected"], lineno, path)

    tags = _coerce_tags(obj.get("tags", []), lineno, path)
    return EvalCase(id=case_id, input=case_input, expected=expected, tags=tags)


def _coerce_expected(value: object, lineno: int, path: Path) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    raise DatasetError(f"{path}:{lineno}: 'expected' must be a string or number")


def _coerce_tags(value: object, lineno: int, path: Path) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise DatasetError(f"{path}:{lineno}: 'tags' must be a list of strings")
    tags: list[str] = []
    for tag in value:
        if not isinstance(tag, str):
            raise DatasetError(f"{path}:{lineno}: 'tags' must be a list of strings")
        tags.append(tag)
    return tuple(tags)
