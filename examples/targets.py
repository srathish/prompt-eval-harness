"""A tiny rule-based "system under test" for the example dataset.

``solve`` stands in for the prompt or agent you would normally evaluate. It is
deliberately simple and dependency-free so the example config runs offline with
``--mock`` and still produces meaningful (mostly-correct) answers to score.
"""

from __future__ import annotations

import re

_ARITHMETIC = re.compile(r"(-?\d+(?:\.\d+)?)\s*([+\-*/x×])\s*(-?\d+(?:\.\d+)?)")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_YEAR = re.compile(r"\b(\d{4})\b")
_NAME = re.compile(r"\b([A-Z][a-z]+)\b")
_QUOTED = re.compile(r"'([^']*)'|\"([^\"]*)\"")
_PHONE10 = re.compile(r"\b(\d{3})(\d{3})(\d{4})\b")

_ANSWERS = {
    "ice": (
        "Ice floats because it is less dense than liquid water; its crystal "
        "lattice holds the molecules farther apart."
    ),
    "sky": (
        "The sky looks blue because air molecules scatter the shorter blue "
        "wavelengths of sunlight more than longer ones (Rayleigh scattering)."
    ),
    "unit test": (
        "Unit tests catch regressions early by automatically verifying small, "
        "isolated pieces of behavior."
    ),
}


def solve(question: str) -> str:
    """Answer a question from the example dataset."""

    q = question.strip()
    low = q.lower()
    after_colon = q.split(":", 1)[1] if ":" in q else q

    if "email" in low:
        match = _EMAIL.search(after_colon)
        return match.group() if match else ""
    if "year" in low:
        match = _YEAR.search(after_colon)
        return match.group(1) if match else ""
    if "phone" in low:
        match = _PHONE10.search(q)
        return f"({match.group(1)}) {match.group(2)}-{match.group(3)}" if match else ""
    if "slug" in low:
        return _slugify(_quoted(q) or q)
    if "name" in low:
        match = _NAME.search(after_colon)
        return match.group(1) if match else ""
    if ("what is" in low or "compute" in low) and _ARITHMETIC.search(q):
        return _arithmetic(q)
    return _reason(low)


def _arithmetic(text: str) -> str:
    match = _ARITHMETIC.search(text)
    assert match is not None  # guarded by the caller
    left, op, right = float(match.group(1)), match.group(2), float(match.group(3))
    if op in ("*", "x", "×"):
        value = left * right
    elif op == "/":
        value = left / right if right else float("nan")
    elif op == "+":
        value = left + right
    else:
        value = left - right
    return _format_number(value)


def _format_number(value: float) -> str:
    if value == int(value):
        return str(int(value))
    return str(round(value, 6))


def _quoted(text: str) -> str:
    match = _QUOTED.search(text)
    if not match:
        return ""
    return match.group(1) or match.group(2) or ""


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return cleaned


def _reason(low: str) -> str:
    for key, answer in _ANSWERS.items():
        if key in low:
            return answer
    return "I don't have enough information to answer confidently."
