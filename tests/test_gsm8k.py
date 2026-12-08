# coding=utf-8
"""CPU tests for the M4 GSM8K benchmark helpers."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.gsm8k import (
    extract_final_number,
    gold_answer,
    normalise_number,
    truncate_at_next_question,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class AnswerTest(unittest.TestCase):
    def test_after_hash_marker(self):
        self.assertEqual(extract_final_number("blah #### 1,234"), "1234")

    def test_last_number(self):
        self.assertEqual(extract_final_number("she has 3 then gets 12 apples"), "12")

    def test_decimal_normalisation(self):
        self.assertEqual(normalise_number("2.50"), "2.5")
        self.assertEqual(normalise_number("3.0"), "3")

    def test_no_number(self):
        self.assertIsNone(extract_final_number("no answer here"))

    def test_gold_answer(self):
        self.assertEqual(gold_answer("work ... #### 42"), "42")

    def test_truncate_at_next_question(self):
        text = (
            "Janet eats 3 + 4 = 7 eggs.\n#### 18\n"
            "Question: A bookshelf has 10 books.\nAnswer: 10\n#### 10"
        )
        self.assertEqual(
            truncate_at_next_question(text), "Janet eats 3 + 4 = 7 eggs.\n#### 18"
        )
        self.assertEqual(
            extract_final_number(truncate_at_next_question(text)), "18"
        )

    def test_truncate_handles_blank_line(self):
        text = "#### 42\n\nQuestion: next problem with 7 apples"
        self.assertEqual(truncate_at_next_question(text), "#### 42")

    def test_truncate_keeps_plain_completion(self):
        self.assertEqual(
            truncate_at_next_question("#### 42"), "#### 42"
        )


class BuildOnlyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.a_l = self.root / "a_l.json"
        self.a_l.write_text(json.dumps({"a_l": [1.0, 2.0, 3.0, 4.0]}))

    def tearDown(self):
        self.tmp.cleanup()

    def test_build_only(self):
        module = importlib.util.spec_from_file_location(
            "gsm8k_for_tests", REPO_ROOT / "benchmarks" / "gsm8k.py"
        )
        gsm8k = importlib.util.module_from_spec(module)
        module.loader.exec_module(gsm8k)
        out = self.root / "out"
        code = gsm8k.main(
            [
                "--build_only",
                "--model_name_or_path",
                "stub",
                "--a_l_json",
                str(self.a_l),
                "--total_budget",
                "32",
                "--force_prefix",
                "2",
                "--eta",
                "0.25",
                "--residual_length",
                "8",
                "--out_dir",
                str(out),
            ]
        )
        self.assertEqual(code, 0)
        payload = json.loads((out / "gsm8k_plan.json").read_text())
        self.assertEqual(payload["num_layers"], 4)
        combined = payload["modes"]["combined_static"]["metadata"]
        self.assertEqual(
            combined["total_slots"], combined["fair_budget_slots"]
        )
        self.assertEqual(combined["dynamic_slots"], 0)


if __name__ == "__main__":
    unittest.main()
