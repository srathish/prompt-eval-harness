import tempfile
import unittest
from pathlib import Path

from evalharness.dataset import DatasetError, load_dataset


def write_dataset(text: str) -> Path:
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False, encoding="utf-8")
    tmp.write(text)
    tmp.close()
    return Path(tmp.name)


class LoadDatasetTests(unittest.TestCase):
    def test_valid_rows(self):
        path = write_dataset(
            '{"id": "a", "input": "q", "expected": "e", "tags": ["math"]}\n'
            '{"id": "b", "input": "q2", "expected": "e2"}\n'
        )
        cases = load_dataset(path)
        self.assertEqual([c.id for c in cases], ["a", "b"])
        self.assertEqual(cases[0].tags, ("math",))
        self.assertEqual(cases[1].tags, ())

    def test_blank_and_comment_lines_skipped(self):
        path = write_dataset(
            "\n// a comment\n"
            '{"id": "a", "input": "q", "expected": "e"}\n'
            "   \n"
        )
        self.assertEqual(len(load_dataset(path)), 1)

    def test_numeric_expected_is_coerced_to_string(self):
        path = write_dataset('{"id": "a", "input": "q", "expected": 42}\n')
        self.assertEqual(load_dataset(path)[0].expected, "42")

    def test_invalid_json_raises(self):
        path = write_dataset('{"id": "a", "input": "q"\n')
        with self.assertRaises(DatasetError) as ctx:
            load_dataset(path)
        self.assertIn("invalid JSON", str(ctx.exception))

    def test_missing_input_raises(self):
        path = write_dataset('{"id": "a", "expected": "e"}\n')
        with self.assertRaisesRegex(DatasetError, "missing required field 'input'"):
            load_dataset(path)

    def test_missing_expected_raises(self):
        path = write_dataset('{"id": "a", "input": "q"}\n')
        with self.assertRaisesRegex(DatasetError, "missing required field 'expected'"):
            load_dataset(path)

    def test_non_string_id_raises(self):
        path = write_dataset('{"id": 5, "input": "q", "expected": "e"}\n')
        with self.assertRaisesRegex(DatasetError, "'id' must be a non-empty string"):
            load_dataset(path)

    def test_non_string_input_raises(self):
        path = write_dataset('{"id": "a", "input": 5, "expected": "e"}\n')
        with self.assertRaisesRegex(DatasetError, "'input' must be a string"):
            load_dataset(path)

    def test_tags_not_a_list_raises(self):
        path = write_dataset('{"id": "a", "input": "q", "expected": "e", "tags": "math"}\n')
        with self.assertRaisesRegex(DatasetError, "'tags' must be a list"):
            load_dataset(path)

    def test_tags_with_non_string_element_raises(self):
        path = write_dataset('{"id": "a", "input": "q", "expected": "e", "tags": [1]}\n')
        with self.assertRaisesRegex(DatasetError, "'tags' must be a list"):
            load_dataset(path)

    def test_duplicate_id_raises(self):
        path = write_dataset(
            '{"id": "a", "input": "q", "expected": "e"}\n'
            '{"id": "a", "input": "q2", "expected": "e2"}\n'
        )
        with self.assertRaisesRegex(DatasetError, "duplicate case id"):
            load_dataset(path)

    def test_non_object_row_raises(self):
        path = write_dataset("[1, 2, 3]\n")
        with self.assertRaisesRegex(DatasetError, "must be a JSON object"):
            load_dataset(path)

    def test_empty_dataset_raises(self):
        path = write_dataset("\n// only comments\n")
        with self.assertRaisesRegex(DatasetError, "dataset is empty"):
            load_dataset(path)

    def test_missing_file_raises(self):
        with self.assertRaisesRegex(DatasetError, "dataset file not found"):
            load_dataset("/no/such/file.jsonl")


if __name__ == "__main__":
    unittest.main()
