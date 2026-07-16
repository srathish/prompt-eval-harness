"""prompt-eval-harness: a small evaluation harness for prompts and agents."""

from .dataset import DatasetError, EvalCase, load_dataset
from .llm import AnthropicClient, Client, LLMError, MockClient
from .report import CaseDelta, DiffResult, diff, render_diff, render_report
from .runner import (
    CallableTarget,
    PromptTemplateTarget,
    ScorerSpec,
    build_target,
    parse_scorer_specs,
    run_evaluation,
    summarize,
    write_run,
)
from .scorers import (
    ScoreResult,
    available_scorers,
    get_scorer,
    parse_judge_response,
    register,
)

__version__ = "0.1.0"

__all__ = [
    "AnthropicClient",
    "CallableTarget",
    "CaseDelta",
    "Client",
    "DatasetError",
    "DiffResult",
    "EvalCase",
    "LLMError",
    "MockClient",
    "PromptTemplateTarget",
    "ScoreResult",
    "ScorerSpec",
    "available_scorers",
    "build_target",
    "diff",
    "get_scorer",
    "load_dataset",
    "parse_judge_response",
    "parse_scorer_specs",
    "register",
    "render_diff",
    "render_report",
    "run_evaluation",
    "summarize",
    "write_run",
    "__version__",
]
