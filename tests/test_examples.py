import json
import unittest
from pathlib import Path

from evalharness import load_dataset, parse_scorer_specs, run_evaluation
from evalharness.llm import MockClient
from evalharness.runner import build_target
from examples.targets import solve

EXAMPLES = Path("examples")


class SolveTests(unittest.TestCase):
    def test_solves_every_example_case(self):
        cases = load_dataset(EXAMPLES / "dataset.jsonl")
        expected_actuals = {
            "math-1": "42",
            "math-2": "42",
            "math-3": "25",
            "math-4": "6",
            "extract-1": "sales@acme.io",
            "extract-2": "1848",
            "extract-3": "Alice",
            "format-1": "(555) 123-4567",
            "format-2": "hello-world-example",
        }
        for case in cases:
            if case.id in expected_actuals:
                self.assertEqual(solve(case.input), expected_actuals[case.id], case.id)

    def test_reasoning_answers_are_nonempty(self):
        self.assertIn("less dense", solve("Why does ice float on water?"))
        self.assertIn("Rayleigh", solve("Explain in one sentence why the sky appears blue."))


class ExampleConfigTests(unittest.TestCase):
    def test_config_runs_end_to_end_with_mock(self):
        config = json.loads((EXAMPLES / "config.json").read_text())
        dataset = load_dataset(config["dataset"])
        specs = parse_scorer_specs(config["scorers"])
        target = build_target(config["target"], MockClient())
        run = run_evaluation(dataset, target, specs, MockClient())

        self.assertEqual(run["summary"]["n_cases"], 12)
        by_tag = run["summary"]["by_tag"]
        self.assertEqual(by_tag["math"]["mean_score"], 1.0)
        self.assertEqual(by_tag["extraction"]["mean_score"], 1.0)
        self.assertEqual(by_tag["format"]["mean_score"], 1.0)
        # mock judge returns "Score: 4" -> (4-1)/(5-1) = 0.75
        self.assertEqual(by_tag["reasoning"]["mean_score"], 0.75)


class ExampleRunFilesTests(unittest.TestCase):
    def test_baseline_and_regressed_files_are_valid(self):
        for name in ("run_baseline.json", "run_regressed.json"):
            run = json.loads((EXAMPLES / name).read_text())
            self.assertEqual(run["summary"]["n_cases"], 12)
            self.assertEqual(len(run["cases"]), 12)


if __name__ == "__main__":
    unittest.main()
