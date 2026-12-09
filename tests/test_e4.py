# coding=utf-8
"""CPU tests for the E4 residual-window comparison (M4.5)."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from kivi_sink.bench.e4 import (
    paired_summary,
    render_markdown,
    run_name,
    sign_test_p_value,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "e4_residual_window", REPO_ROOT / "scripts" / "e4_residual_window.py"
)
e4_runner = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = e4_runner
_spec.loader.exec_module(e4_runner)


class RunNameTest(unittest.TestCase):
    def test_matches_m4_longbench_formula(self):
        name = run_name(
            "LLM-Research/Meta-Llama-3.1-8B-Instruct",
            mode="kivi_default",
            bits=2,
            group_size=32,
            max_length=4096,
            residual_length=1024,
            run_suffix="m45-r1024",
        )
        self.assertEqual(
            name,
            "Meta-Llama-3.1-8B-Instruct_m45-r1024-kivi_default_4096_"
            "2bits_group32_residual1024",
        )

    def test_no_suffix_uses_m4_prefix(self):
        name = run_name("org/Model", mode="combined_static", run_suffix=None)
        self.assertTrue(name.startswith("Model_m4-combined_static_"))


class SignTestTest(unittest.TestCase):
    def test_extremes(self):
        self.assertAlmostEqual(sign_test_p_value(10, 0), 2 / 1024)
        self.assertEqual(sign_test_p_value(5, 5), 1.0)
        self.assertEqual(sign_test_p_value(0, 0), 1.0)

    def test_symmetry(self):
        self.assertAlmostEqual(
            sign_test_p_value(9, 1), sign_test_p_value(1, 9)
        )


class PairedTest(unittest.TestCase):
    def test_protection_wins(self):
        stats = paired_summary(
            [80.0, 70.0, 60.0],
            [70.0, 70.0, 50.0],
            n_boot=200,
            seed=1,
        )
        self.assertEqual(stats["samples"], 3)
        self.assertGreater(stats["mean_delta"], 0)
        self.assertEqual(stats["wins"], 2)
        self.assertEqual(stats["losses"], 0)
        self.assertEqual(stats["ties"], 1)
        self.assertTrue(stats["non_inferior"])
        self.assertLess(stats["ci_low"], stats["ci_high"])

    def test_protection_loses_and_margin(self):
        stats = paired_summary(
            [70.0, 70.0, 70.0],
            [80.0, 80.0, 80.0],
            n_boot=200,
            seed=1,
            margin=5.0,
        )
        self.assertFalse(stats["non_inferior"])
        self.assertEqual(stats["wins"], 0)
        self.assertEqual(stats["losses"], 3)
        stats = paired_summary(
            [70.0, 70.0, 70.0],
            [80.0, 80.0, 80.0],
            n_boot=200,
            seed=1,
            margin=10.0,
        )
        self.assertTrue(stats["non_inferior"])

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            paired_summary([1.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            paired_summary([], [])
        with self.assertRaises(ValueError):
            paired_summary([1.0], [1.0], n_boot=0)

    def test_render(self):
        stats = paired_summary([80.0, 70.0], [70.0, 60.0], n_boot=50)
        text = render_markdown(
            {
                "config": {
                    "protected_pred": "a.jsonl",
                    "residual_pred": "b.jsonl",
                    "task": "multi_news",
                },
                "paired": stats,
            }
        )
        self.assertIn("mean Δ", text)
        self.assertIn("wins / losses / ties", text)


class RunnerTest(unittest.TestCase):
    def test_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = e4_runner.main(
                [
                    "--dry_run",
                    "--device",
                    "7",
                    "--json_out",
                    str(Path(tmp) / "s.json"),
                    "--md_out",
                    str(Path(tmp) / "s.md"),
                ]
            )
        self.assertEqual(code, 0)

    def test_summarize_existing_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            answers = ["the quick brown fox jumps over the lazy dog"]
            protected = root / "protected.jsonl"
            residual = root / "residual.jsonl"
            for path, pred in (
                (protected, "the quick brown fox jumps over the lazy dog"),
                (residual, "a slow green turtle"),
            ):
                path.write_text(
                    json.dumps(
                        {
                            "pred": pred,
                            "answers": answers,
                            "all_classes": None,
                            "length": 100,
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
            code = e4_runner.main(
                [
                    "--protected_pred",
                    str(protected),
                    "--residual_pred",
                    str(residual),
                    "--n_boot",
                    "50",
                    "--json_out",
                    str(root / "summary.json"),
                    "--md_out",
                    str(root / "summary.md"),
                ]
            )
            self.assertEqual(code, 0)
            payload = json.loads((root / "summary.json").read_text())
            self.assertEqual(payload["paired"]["samples"], 1)
            self.assertGreater(payload["paired"]["mean_delta"], 0)
            self.assertTrue((root / "summary.md").is_file())

    def test_alignment_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protected = root / "protected.jsonl"
            residual = root / "residual.jsonl"
            for path, answer in ((protected, "a"), (residual, "b")):
                path.write_text(
                    json.dumps(
                        {
                            "pred": "x",
                            "answers": [answer],
                            "all_classes": None,
                            "length": 1,
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
            with self.assertRaises(SystemExit):
                e4_runner.main(
                    [
                        "--protected_pred",
                        str(protected),
                        "--residual_pred",
                        str(residual),
                        "--json_out",
                        str(root / "s.json"),
                        "--md_out",
                        str(root / "s.md"),
                    ]
                )


if __name__ == "__main__":
    unittest.main()
