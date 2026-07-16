import unittest

from evalharness.dataset import EvalCase
from evalharness.llm import MockClient
from evalharness.scorers import (
    contains,
    exact_match,
    get_scorer,
    llm_judge,
    numeric_tolerance,
    parse_judge_response,
    regex_match,
)


def case(expected: str, tags=()) -> EvalCase:
    return EvalCase(id="c", input="q", expected=expected, tags=tuple(tags))


class ExactMatchTests(unittest.TestCase):
    def test_match(self):
        self.assertEqual(exact_match("hi", case("hi"), {}).score, 1.0)

    def test_strips_by_default(self):
        self.assertEqual(exact_match("  hi \n", case("hi"), {}).score, 1.0)

    def test_mismatch(self):
        result = exact_match("bye", case("hi"), {})
        self.assertEqual(result.score, 0.0)
        self.assertIn("expected", result.detail)

    def test_ignore_case(self):
        self.assertEqual(exact_match("HI", case("hi"), {"ignore_case": True}).score, 1.0)
        self.assertEqual(exact_match("HI", case("hi"), {}).score, 0.0)


class ContainsTests(unittest.TestCase):
    def test_found(self):
        self.assertEqual(contains("the cat sat", case("cat"), {}).score, 1.0)

    def test_missing(self):
        self.assertEqual(contains("the dog sat", case("cat"), {}).score, 0.0)

    def test_substring_param_overrides_expected(self):
        self.assertEqual(contains("abc", case("z"), {"substring": "b"}).score, 1.0)

    def test_ignore_case(self):
        self.assertEqual(contains("CAT", case("cat"), {"ignore_case": True}).score, 1.0)


class RegexMatchTests(unittest.TestCase):
    def test_expected_used_as_pattern(self):
        self.assertEqual(regex_match("(555) 123-4567", case(r"^\(\d{3}\) \d{3}-\d{4}$"), {}).score, 1.0)

    def test_no_match(self):
        self.assertEqual(regex_match("nope", case(r"^\d+$"), {}).score, 0.0)

    def test_pattern_param(self):
        self.assertEqual(regex_match("abc123", case("x"), {"pattern": r"\d+"}).score, 1.0)

    def test_invalid_regex_scores_zero(self):
        result = regex_match("abc", case("["), {})
        self.assertEqual(result.score, 0.0)
        self.assertIn("invalid regex", result.detail)


class NumericToleranceTests(unittest.TestCase):
    def test_within_tolerance(self):
        self.assertEqual(numeric_tolerance("3.14159", case("3.14"), {"tolerance": 0.01}).score, 1.0)

    def test_outside_tolerance(self):
        self.assertEqual(numeric_tolerance("3.20", case("3.14"), {"tolerance": 0.01}).score, 0.0)

    def test_extracts_number_from_text(self):
        self.assertEqual(numeric_tolerance("The answer is 42.", case("42"), {}).score, 1.0)

    def test_relative_tolerance(self):
        self.assertEqual(
            numeric_tolerance("1010", case("1000"), {"tolerance": 0.02, "relative": True}).score, 1.0
        )
        self.assertEqual(
            numeric_tolerance("1030", case("1000"), {"tolerance": 0.02, "relative": True}).score, 0.0
        )

    def test_unparseable_scores_zero(self):
        result = numeric_tolerance("no number", case("42"), {})
        self.assertEqual(result.score, 0.0)
        self.assertIn("could not parse", result.detail)


class LLMJudgeTests(unittest.TestCase):
    def test_normalizes_score(self):
        client = MockClient(responses=["Score: 5\nRationale: excellent"])
        result = llm_judge("answer", case("ref", tags=["reasoning"]), {"max_score": 5}, client)
        self.assertEqual(result.score, 1.0)
        self.assertIn("excellent", result.detail)

    def test_midpoint_score(self):
        client = MockClient(responses=["Score: 3\nRationale: ok"])
        result = llm_judge("answer", case("ref"), {"max_score": 5}, client)
        self.assertEqual(result.score, 0.5)

    def test_requires_client(self):
        with self.assertRaisesRegex(ValueError, "requires an LLM client"):
            llm_judge("a", case("ref"), {}, None)

    def test_passes_prompt_to_client(self):
        client = MockClient(responses=["Score: 4\nRationale: fine"])
        llm_judge("my answer", case("the reference"), {}, client)
        self.assertEqual(len(client.calls), 1)
        self.assertIn("my answer", client.calls[0]["prompt"])
        self.assertIn("the reference", client.calls[0]["prompt"])


class ParseJudgeResponseTests(unittest.TestCase):
    def test_json_object(self):
        value, rationale = parse_judge_response('{"score": 3, "rationale": "ok"}')
        self.assertEqual(value, 3.0)
        self.assertEqual(rationale, "ok")

    def test_score_label(self):
        value, rationale = parse_judge_response("Score: 5\nRationale: excellent")
        self.assertEqual(value, 5.0)
        self.assertEqual(rationale, "excellent")

    def test_fraction(self):
        value, _ = parse_judge_response("I'd rate this 4/5 overall.")
        self.assertEqual(value, 4.0)

    def test_bare_number(self):
        value, _ = parse_judge_response("This deserves a 2.")
        self.assertEqual(value, 2.0)

    def test_decimal(self):
        value, _ = parse_judge_response("Score: 4.5")
        self.assertEqual(value, 4.5)

    def test_clamps_above_max(self):
        value, _ = parse_judge_response("Score: 7", min_score=1, max_score=5)
        self.assertEqual(value, 5.0)

    def test_clamps_below_min(self):
        value, _ = parse_judge_response("Score: 0", min_score=1, max_score=5)
        self.assertEqual(value, 1.0)

    def test_no_number_falls_back_to_min(self):
        value, rationale = parse_judge_response("no numbers here at all", min_score=1)
        self.assertEqual(value, 1.0)
        self.assertIn("could not parse", rationale)


class RegistryTests(unittest.TestCase):
    def test_get_known_scorer(self):
        self.assertIs(get_scorer("exact_match"), exact_match)

    def test_unknown_scorer_raises(self):
        with self.assertRaisesRegex(KeyError, "unknown scorer"):
            get_scorer("nope")


if __name__ == "__main__":
    unittest.main()
