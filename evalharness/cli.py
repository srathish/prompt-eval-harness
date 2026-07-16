"""Command line interface: ``run``, ``report`` and ``diff``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .dataset import DatasetError, load_dataset
from .llm import AnthropicClient, Client, LLMError, MockClient
from .report import diff, render_diff, render_report
from .runner import build_target, parse_scorer_specs, run_evaluation, write_run


def _load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _needs_client(target_spec, scorer_specs) -> bool:
    if target_spec.get("type") == "prompt":
        return True
    return any(spec.name == "llm_judge" for spec in scorer_specs)


def cmd_run(args: argparse.Namespace) -> int:
    config = _load_json(args.config)
    dataset = load_dataset(config["dataset"])
    scorer_specs = parse_scorer_specs(config.get("scorers", []))
    target_spec = config["target"]

    client: Client | None = None
    if _needs_client(target_spec, scorer_specs):
        client = MockClient() if args.mock else AnthropicClient()

    target = build_target(target_spec, client)
    run = run_evaluation(dataset, target, scorer_specs, client)
    path = write_run(run, args.out)

    summary = run["summary"]
    print(f"Wrote {path}")
    print(f"Mean score: {summary['mean_score']:.3f} over {summary['n_cases']} cases")
    for tag, info in summary["by_tag"].items():
        print(f"  {tag}: {info['mean_score']:.3f} ({info['n']} cases)")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    print(render_report(_load_json(args.run)))
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    result = diff(_load_json(args.old), _load_json(args.new))
    print(render_diff(result, name_a=Path(args.old).name, name_b=Path(args.new).name))
    return 1 if result.regressions else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalharness",
        description="Evaluate prompts and agents against golden datasets.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a target over a dataset and record a run file")
    run_p.add_argument("--config", required=True, help="Path to a JSON config file")
    run_p.add_argument(
        "--mock", action="store_true", help="Use the offline MockClient (no API key needed)"
    )
    run_p.add_argument("--out", default="runs", help="Directory for run files (default: runs/)")
    run_p.set_defaults(func=cmd_run)

    report_p = sub.add_parser("report", help="Render a markdown report from a run file")
    report_p.add_argument("run", help="Path to a run JSON file")
    report_p.set_defaults(func=cmd_report)

    diff_p = sub.add_parser("diff", help="Diff two run files for regressions and improvements")
    diff_p.add_argument("old", help="Baseline run JSON file")
    diff_p.add_argument("new", help="New run JSON file")
    diff_p.set_defaults(func=cmd_diff)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (DatasetError, LLMError, ValueError, FileNotFoundError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
