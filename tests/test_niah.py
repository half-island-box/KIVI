# coding=utf-8
"""CPU tests for the M3 NIAH subset generator and scorer."""

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from kivi_sink.bench.niah import (
    DEFAULT_QUESTION,
    build_case,
    extract_answer,
    score_predictions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "niah_eval.py"
_spec = importlib.util.spec_from_file_location("niah_eval", SCRIPT)
niah_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(niah_script)


class _StubTokenizer:
    """Whitespace tokenizer: every word is one token, no special tokens."""

    bos_token_id = None
    eos_token_id = None

    def encode(self, text, add_special_tokens=False):
        return [7] * len(text.split())


class CaseBuilderTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = _StubTokenizer()

    def test_exact_context_length(self):
        case = build_case(self.tokenizer, 64, 0.5, add_bos=False)
        question_tokens = len(DEFAULT_QUESTION.split())
        self.assertEqual(case.context_length, 64)
        self.assertEqual(case.length, 64 + question_tokens)

    def test_needle_depths(self):
        start = build_case(self.tokenizer, 64, 0.0, add_bos=False)
        end = build_case(self.tokenizer, 64, 1.0, add_bos=False)
        self.assertLess(start.needle_offset, 8)
        self.assertGreater(end.needle_offset, 40)

    def test_answer_is_numeric(self):
        case = build_case(self.tokenizer, 64, 0.5, add_bos=False)
        self.assertEqual(case.answer, "84317")

    def test_seed_changes_layout(self):
        first = build_case(self.tokenizer, 128, 0.5, seed=0, add_bos=False)
        second = build_case(self.tokenizer, 128, 0.5, seed=1, add_bos=False)
        self.assertEqual(first.length, second.length)
        self.assertEqual(first.needle_offset, second.needle_offset)

    def test_validation(self):
        with self.assertRaises(ValueError):
            build_case(self.tokenizer, 1, 0.5)
        with self.assertRaises(ValueError):
            build_case(self.tokenizer, 64, 1.5)


class ScoringTest(unittest.TestCase):
    def test_extract_answer_normalises(self):
        self.assertTrue(extract_answer("The answer is 84,317.", "84317"))
        self.assertTrue(extract_answer("84317", "84317"))
        self.assertFalse(extract_answer("I do not know.", "84317"))

    def test_summary_by_length_and_depth(self):
        tokenizer = _StubTokenizer()
        cases = [
            build_case(tokenizer, 32, 0.0, add_bos=False),
            build_case(tokenizer, 32, 1.0, add_bos=False),
            build_case(tokenizer, 64, 0.0, add_bos=False),
        ]
        predictions = ["84317", "wrong", "84317"]
        summary = score_predictions(cases, predictions)
        self.assertEqual(summary["cases"], 3)
        self.assertAlmostEqual(summary["overall_accuracy"], 2 / 3)
        self.assertAlmostEqual(summary["by_length"]["32"], 0.5)
        self.assertAlmostEqual(summary["by_length"]["64"], 1.0)
        self.assertAlmostEqual(summary["by_depth"]["0.00"], 1.0)
        self.assertAlmostEqual(summary["by_depth"]["1.00"], 0.0)

    def test_length_mismatch(self):
        case = build_case(_StubTokenizer(), 32, 0.0, add_bos=False)
        with self.assertRaises(ValueError):
            score_predictions([case], [])


class _StubInner:
    def __init__(self):
        self.step = 0

    def __call__(self, **kwargs):
        self.step += 1
        return SimpleNamespace(
            last_hidden_state=torch.zeros(1, 1, 1),
            past_key_values=self.step,
        )


class _StubHead:
    def __init__(self, sequence, inner):
        self.sequence = sequence
        self.inner = inner

    def __call__(self, hidden):
        index = min(self.inner.step - 1, len(self.sequence) - 1)
        logits = torch.full((1, 1, 5), -10.0)
        logits[0, 0, self.sequence[index]] = 10.0
        return logits


class _StubModel:
    def __init__(self, sequence):
        self.model = _StubInner()
        self.lm_head = _StubHead(sequence, self.model)


class LowMemoryGenerationTest(unittest.TestCase):
    def test_stops_at_eos(self):
        model = _StubModel([3, 4, 0])
        generated = niah_script._generate_low_memory(
            model, torch.zeros(1, 8, dtype=torch.long), max_new_tokens=10, eos_token_id=4
        )
        self.assertEqual(generated, [3, 4])

    def test_respects_max_new_tokens(self):
        model = _StubModel([3, 1, 2])
        generated = niah_script._generate_low_memory(
            model, torch.zeros(1, 8, dtype=torch.long), max_new_tokens=1
        )
        self.assertEqual(generated, [3])


class ScriptHelpersTest(unittest.TestCase):
    def test_csv_parsers(self):
        self.assertEqual(niah_script._csv_ints("1024, 2048,4096"), [1024, 2048, 4096])
        self.assertEqual(niah_script._csv_floats("0,0.25,1"), [0.0, 0.25, 1.0])

    def test_make_cases_and_key(self):
        tokenizer = _StubTokenizer()
        cases = niah_script._make_cases(tokenizer, [32, 64], [0.0, 1.0], [0])
        self.assertEqual(len(cases), 4)
        self.assertEqual(niah_script._case_key(cases[0]), (32, 0.0, 0))


if __name__ == "__main__":
    unittest.main()
