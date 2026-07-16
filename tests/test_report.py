import unittest

from evalharness.report import diff, render_diff, render_report

RUN_A = {
    "run_id": "a",
    "target": "t",
    "model": "mock",
    "created_at": "2026-01-01T00:00:00+00:00",
    "summary": {
        "n_cases": 3,
        "mean_score": 1.0,
        "mean_latency_ms": 0.1,
        "by_tag": {"math": {"n": 2, "mean_score": 1.0}},
    },
    "cases": [
        {"id": "c1", "tags": ["math"], "mean_score": 1.0, "latency_ms": 0.1},
        {"id": "c2", "tags": ["math"], "mean_score": 1.0, "latency_ms": 0.1},
        {"id": "c3", "tags": ["reasoning"], "mean_score": 0.5, "latency_ms": 0.2},
    ],
}

RUN_B = {
    "run_id": "b",
    "summary": {"mean_score": 0.5},
    "cases": [
        {"id": "c1", "mean_score": 0.0},   # regression
        {"id": "c2", "mean_score": 1.0},   # unchanged
        {"id": "c3", "mean_score": 1.0},   # improvement
        {"id": "c4", "mean_score": 0.8},   # added
    ],
}


class DiffTests(unittest.TestCase):
    def setUp(self):
        self.result = diff(RUN_A, RUN_B)

    def test_regression_classified(self):
        self.assertEqual([d.id for d in self.result.regressions], ["c1"])
        self.assertEqual(self.result.regressions[0].delta, -1.0)

    def test_improvement_classified(self):
        self.assertEqual([d.id for d in self.result.improvements], ["c3"])
        self.assertEqual(self.result.improvements[0].delta, 0.5)

    def test_unchanged_classified(self):
        self.assertEqual([d.id for d in self.result.unchanged], ["c2"])

    def test_added_and_removed(self):
        self.assertEqual(self.result.added, ["c4"])
        self.assertEqual(self.result.removed, [])

    def test_removed_case(self):
        run_b_missing = {"summary": {"mean_score": 1.0}, "cases": [{"id": "c1", "mean_score": 1.0}]}
        result = diff(RUN_A, run_b_missing)
        self.assertEqual(result.removed, ["c2", "c3"])

    def test_epsilon_treats_tiny_change_as_unchanged(self):
        run_b_tiny = {
            "summary": {"mean_score": 1.0},
            "cases": [{"id": "c1", "mean_score": 1.0 - 1e-9}],
        }
        result = diff({"summary": {"mean_score": 1.0}, "cases": [{"id": "c1", "mean_score": 1.0}]}, run_b_tiny)
        self.assertEqual([d.id for d in result.unchanged], ["c1"])
        self.assertEqual(result.regressions, [])


class RenderTests(unittest.TestCase):
    def test_render_report_contains_summary(self):
        report = render_report(RUN_A)
        self.assertIn("# Evaluation report: a", report)
        self.assertIn("Mean score: 1.000", report)
        self.assertIn("| math | 2 | 1.000 |", report)
        self.assertIn("c3", report)

    def test_render_diff_sections(self):
        text = render_diff(diff(RUN_A, RUN_B), name_a="old", name_b="new")
        self.assertIn("# Regression diff", text)
        self.assertIn("Regressions: 1", text)
        self.assertIn("| c1 | 1.000 | 0.000 | -1.000 |", text)
        self.assertIn("## Added cases", text)


if __name__ == "__main__":
    unittest.main()
