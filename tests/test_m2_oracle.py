# coding=utf-8
"""CPU tests for the M2 oracle runner wiring (no model, no GPU)."""

import importlib.util
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from kivi_sink.prototype import LayerOptions

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "m2_oracle.py"
_spec = importlib.util.spec_from_file_location("m2_oracle", SCRIPT)
m2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m2)


def _args(**overrides):
    values = dict(
        model_name_or_path="test/model",
        calibration_jsonl=None,
        longbench_task="narrativeqa",
        skip_calibration=False,
        total_budget=8,
        lambda_=0.5,
        eta=0.25,
        force_prefix=2,
        residual_length=128,
        score_mode="residual",
        seed=0,
        p_max=None,
        no_normalize_components=False,
        selection="attention",
        query_fraction=0.25,
        prefill_length=512,
    )
    values.update(overrides)
    return Namespace(**values)


class RunnerWiringTest(unittest.TestCase):
    def test_parse_configs(self):
        self.assertEqual(m2._parse_configs("baseline, uniform"), ["baseline", "uniform"])
        with self.assertRaises(SystemExit):
            m2._parse_configs("nope")

    def test_load_vector_simple_and_m1(self):
        with tempfile.TemporaryDirectory() as tmp:
            simple = Path(tmp) / "scores.json"
            simple.write_text(json.dumps({"a_l": [0.1, 0.2]}))
            self.assertEqual(
                m2._load_vector(str(simple), "a_l", force_prefix=2, score_mode="residual"),
                [0.1, 0.2],
            )

            m1 = Path(tmp) / "m1.json"
            m1.write_text(
                json.dumps(
                    {
                        "layers": [
                            {"exact_A_mean": 0.5, "exact_A_resid_mean": 0.1},
                            {"exact_A_mean": 0.6, "exact_A_resid_mean": 0.2},
                        ]
                    }
                )
            )
            self.assertEqual(
                m2._load_vector(str(m1), "a_l", force_prefix=2, score_mode="residual"),
                [0.1, 0.2],
            )
            self.assertEqual(
                m2._load_vector(str(m1), "a_l", force_prefix=0, score_mode="full"),
                [0.5, 0.6],
            )

    def test_load_vector_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.json"
            path.write_text(json.dumps({"layers": [{"x": 1}]}))
            with self.assertRaises(SystemExit):
                m2._load_vector(str(path), "a_l", force_prefix=0, score_mode="full")

    def test_build_plans(self):
        plans = m2._build_plans(
            _args(), 4, [0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1],
            ["baseline", "uniform", "attention", "combined"],
        )
        self.assertNotIn("baseline", plans)
        self.assertEqual(set(plans), {"uniform", "attention", "combined"})
        for plan in plans.values():
            self.assertEqual(sum(plan.P), 8)
            self.assertEqual(plan.force_prefix, 2)
            self.assertTrue(all(s + d == p for s, d, p in zip(plan.S, plan.D, plan.P)))

    def test_build_plan_missing_scores(self):
        with self.assertRaises(SystemExit):
            m2._build_plans(_args(), 4, None, None, ["attention"])

    def test_options_include_force_prefix(self):
        plans = m2._build_plans(
            _args(), 4, [1, 1, 1, 1], [1, 1, 1, 1], ["uniform"]
        )
        options = m2._options_for(plans["uniform"], _args(), 4)
        self.assertEqual(len(options), 4)
        for option, dynamic in zip(options, plans["uniform"].P):
            self.assertIsInstance(option, LayerOptions)
            self.assertEqual(option.budget, 2 + dynamic)
            self.assertEqual(option.force_prefix, 2)

    def test_all_prefill_options(self):
        options = m2._all_prefill_options(_args(prefill_length=64), 3)
        self.assertEqual(len(options), 3)
        for option in options:
            self.assertEqual(option.budget, 64)
            self.assertEqual(option.mode, "first")


if __name__ == "__main__":
    unittest.main()
