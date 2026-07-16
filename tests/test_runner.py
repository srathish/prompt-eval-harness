import json
import tempfile
import unittest
from pathlib import Path

from evalharness.dataset import EvalCase
from evalharness.llm import MockClient
from evalharness.runner import (
    CallableTarget,
    ScorerSpec,
    build_target,
    load_callable,
    parse_scorer_specs,
    run_evaluation,
    summarize,
    write_run,
)

DATASET = [
    EvalCase(id="m1", input="2+2", expected="4", tags=("math",)),
    EvalCase(id="m2", input="3+3", expected="6", tags=("math",)),
    EvalCase(id="e1", input="name", expected="Alice", tags=("extraction",)),
]

SCORERS = [
    ScorerSpec(name="numeric_tolerance", tags=("math",)),
    ScorerSpec(name="exact_match", tags=("extraction",)),
]


def perfect_target() -> CallableTarget:
    answers = {"2+2": "4", "3+3": "6", "name": "Alice"}
    return CallableTarget("perfect", lambda text: answers[text])


class ScorerSpecTests(unittest.TestCase):
    def test_applies_to_by_tag(self):
        spec = ScorerSpec(name="x", tags=("math",))
        self.assertTrue(spec.applies_to(EvalCase("c", "i", "e", ("math",))))
        self.assertFalse(spec.applies_to(EvalCase("c", "i", "e", ("extraction",))))

    def test_empty_tags_applies_to_all(self):
        spec = ScorerSpec(name="x", tags=())
        self.assertTrue(spec.applies_to(EvalCase("c", "i", "e", ("anything",))))


class RunEvaluationTests(unittest.TestCase):
    def test_scores_and_overall_mean(self):
        run = run_evaluation(DATASET, perfect_target(), SCORERS)
        self.assertEqual(run["summary"]["n_cases"], 3)
        self.assertEqual(run["summary"]["mean_score"], 1.0)
        self.assertEqual(run["cases"][0]["actual"], "4")

    def test_partial_scores_average(self):
        wrong = CallableTarget("wrong", lambda text: {"2+2": "4", "3+3": "0", "name": "Bob"}[text])
        run = run_evaluation(DATASET, wrong, SCORERS)
        by_id = {c["id"]: c for c in run["cases"]}
        self.assertEqual(by_id["m1"]["mean_score"], 1.0)
        self.assertEqual(by_id["m2"]["mean_score"], 0.0)
        self.assertEqual(by_id["e1"]["mean_score"], 0.0)
        # overall = mean of case means = (1 + 0 + 0) / 3
        self.assertAlmostEqual(run["summary"]["mean_score"], round(1 / 3, 4))

    def test_multiple_scorers_average_per_case(self):
        specs = [ScorerSpec("exact_match", ()), ScorerSpec("contains", ())]
        cases = [EvalCase("c", "i", "hello", ())]
        # exact_match: "hello world" != "hello" -> 0; contains: "hello" in text -> 1
        run = run_evaluation(cases, CallableTarget("t", lambda _: "hello world"), specs)
        self.assertEqual(run["cases"][0]["mean_score"], 0.5)

    def test_tag_grouping(self):
        run = run_evaluation(DATASET, perfect_target(), SCORERS)
        by_tag = run["summary"]["by_tag"]
        self.assertEqual(by_tag["math"], {"n": 2, "mean_score": 1.0})
        self.assertEqual(by_tag["extraction"], {"n": 1, "mean_score": 1.0})

    def test_case_with_no_applicable_scorer(self):
        cases = [EvalCase("c", "i", "e", ("other",))]
        target = CallableTarget("const", lambda _: "e")
        run = run_evaluation(cases, target, [ScorerSpec("exact_match", ("math",))])
        self.assertEqual(run["cases"][0]["scores"], [])
        self.assertEqual(run["cases"][0]["mean_score"], 0.0)

    def test_records_latency_and_model(self):
        run = run_evaluation(DATASET, perfect_target(), SCORERS, client=MockClient(model="m"))
        self.assertEqual(run["model"], "m")
        self.assertIsInstance(run["cases"][0]["latency_ms"], float)


class SummarizeTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(
            summarize([]),
            {"n_cases": 0, "mean_score": 0.0, "mean_latency_ms": 0.0, "by_tag": {}},
        )


class TargetBuildingTests(unittest.TestCase):
    def test_load_callable(self):
        fn = load_callable("examples.targets:solve")
        self.assertEqual(fn("What is 6 * 7?"), "42")

    def test_load_callable_bad_ref(self):
        with self.assertRaises(ValueError):
            load_callable("no_colon_here")

    def test_load_callable_missing_attr(self):
        with self.assertRaises(ValueError):
            load_callable("examples.targets:does_not_exist")

    def test_build_python_target(self):
        target = build_target({"type": "python", "ref": "examples.targets:solve"})
        self.assertEqual(target.run(EvalCase("c", "What is 12 + 30?", "42")), "42")

    def test_build_prompt_target_needs_client(self):
        with self.assertRaisesRegex(ValueError, "requires an LLM client"):
            build_target({"type": "prompt", "template": "{input}"})

    def test_build_prompt_target(self):
        client = MockClient(responses=["hello"])
        target = build_target({"type": "prompt", "template": "Q: {input}"}, client)
        self.assertEqual(target.run(EvalCase("c", "hi", "")), "hello")
        self.assertEqual(client.calls[0]["prompt"], "Q: hi")

    def test_build_unknown_target(self):
        with self.assertRaisesRegex(ValueError, "unknown target type"):
            build_target({"type": "mystery"})


class ParseScorerSpecsTests(unittest.TestCase):
    def test_parses_entries(self):
        specs = parse_scorer_specs(
            [{"name": "exact_match", "tags": ["a"], "params": {"strip": False}}]
        )
        self.assertEqual(specs[0].name, "exact_match")
        self.assertEqual(specs[0].tags, ("a",))
        self.assertEqual(specs[0].params, {"strip": False})

    def test_missing_name_raises(self):
        with self.assertRaises(ValueError):
            parse_scorer_specs([{"tags": ["a"]}])


class WriteRunTests(unittest.TestCase):
    def test_writes_run_file(self):
        run = run_evaluation(DATASET, perfect_target(), SCORERS)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_run(run, tmp)
            self.assertTrue(path.exists())
            reloaded = json.loads(Path(path).read_text())
            self.assertEqual(reloaded["run_id"], run["run_id"])


if __name__ == "__main__":
    unittest.main()
