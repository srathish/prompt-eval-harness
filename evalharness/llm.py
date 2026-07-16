"""Thin wrapper around the Anthropic Messages API, plus an offline MockClient.

Everything in the harness that needs a language model talks to a tiny ``Client``
protocol: a single ``complete(prompt, system)`` call returning text. The real
client lazily imports the ``anthropic`` SDK and reads its model from the
``ANTHROPIC_MODEL`` environment variable. ``MockClient`` returns scripted or
default responses so the entire harness runs with ``--mock`` and no API key.
"""

from __future__ import annotations

import os
from typing import Protocol, runtime_checkable

DEFAULT_MODEL = "claude-sonnet-5"
DEFAULT_MAX_TOKENS = 1024


class LLMError(RuntimeError):
    """Raised for LLM configuration problems (missing key or missing SDK)."""


@runtime_checkable
class Client(Protocol):
    """Minimal contract every scorer/target relies on."""

    model: str

    def complete(self, prompt: str, system: str | None = None) -> str: ...


class AnthropicClient:
    """Calls the Anthropic Messages API through the official ``anthropic`` SDK."""

    def __init__(self, model: str | None = None, max_tokens: int = DEFAULT_MAX_TOKENS) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise LLMError(
                "ANTHROPIC_API_KEY is not set. Export your API key, or re-run with "
                "--mock to use the offline MockClient."
            )
        try:
            import anthropic
        except ModuleNotFoundError as exc:  # pragma: no cover - depends on environment
            raise LLMError(
                "The 'anthropic' package is required for live runs. Install it with "
                "'pip install anthropic', or re-run with --mock."
            ) from exc
        self.model = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL)
        self.max_tokens = max_tokens
        self._client = anthropic.Anthropic(api_key=api_key)

    def complete(self, prompt: str, system: str | None = None) -> str:
        kwargs: dict[str, object] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system is not None:
            kwargs["system"] = system
        message = self._client.messages.create(**kwargs)
        return "".join(
            block.text
            for block in message.content
            if getattr(block, "type", None) == "text"
        )


class MockClient:
    """Deterministic, offline stand-in for :class:`AnthropicClient`.

    Returns each entry of ``responses`` in order, then falls back to
    ``default_response``. Every call is recorded on ``.calls`` for assertions.
    """

    def __init__(
        self,
        model: str | None = None,
        responses: list[str] | None = None,
        default_response: str = "Score: 4\nRationale: Mock judge response (offline).",
    ) -> None:
        self.model = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL)
        self._responses = list(responses or [])
        self._default = default_response
        self.calls: list[dict[str, str | None]] = []

    def complete(self, prompt: str, system: str | None = None) -> str:
        self.calls.append({"prompt": prompt, "system": system})
        if self._responses:
            return self._responses.pop(0)
        return self._default
