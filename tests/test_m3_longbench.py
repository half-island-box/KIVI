# coding=utf-8
"""CPU tests for the M3 LongBench runner wiring (no model, no GPU)."""

import importlib.util
import unittest
from argparse import Namespace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "m3_longbench.py"
_spec = importlib.util.spec_from_file_location("m3_longbench", SCRIPT)
lb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lb)


def _args(**overrides):
    values = dict(
        model_name_or_path="LLM-Research/Meta-Llama-3.1-8B-Instruct",
        plan_in=None,
        residual_length=128,
        max_length=4096,
        max_gen=None,
        num_kv_heads=8,
        head_dim=128,
        query_fraction=0.25,
        prefill_chunk=512,
        seed=42,
        group_size=32,
        method="method",
        tasks="triviaqa,trec",
        run_suffix=None,
    )
    values.update(overrides)
    return Namespace(**values)


class RunMethodTest(unittest.TestCase):
    def test_run_methods_exclude_all_prefill(self):
        self.assertNotIn("all_prefill", lb.RUN_METHODS)
        self.assertIn("method", lb.RUN_METHODS)
        self.assertIn("fixed_window", lb.RUN_METHODS)
        self.assertIn("fp16", lb.RUN_METHODS)

    def test_run_name(self):
        name = lb._run_name(_args(), 2)
        self.assertEqual(
            name,
            "Meta-Llama-3.1-8B-Instruct_m3-method_4096_2bits_group32_residual128",
        )
        fp16 = lb._run_name(_args(method="fp16"), 16)
        self.assertIn("_16bits_", fp16)


class PlanTest(unittest.TestCase):
    def test_method_plan(self):
        a_l = [0.1] * 32
        plan = lb._plan_for_method("method", _args(), 32, a_l)
        self.assertEqual(len(plan.P), 32)
        self.assertEqual(sum(plan.P), 320)
        self.assertEqual(plan.force_prefix, 0)

    def test_fixed_window_plan_uses_uniform(self):
        plan = lb._plan_for_method("fixed_window", _args(method="fixed_window"), 32, None)
        self.assertEqual(sum(plan.P), 320)
        self.assertEqual(plan.force_prefix, 0)

    def test_prefix_only_has_no_plan(self):
        self.assertIsNone(
            lb._plan_for_method("prefix_only", _args(method="prefix_only"), 32, None)
        )
        self.assertIsNone(lb._plan_for_method("fp16", _args(method="fp16"), 32, None))

    def test_options_prefix_only(self):
        options = lb._options_for_method(
            "prefix_only", None, _args(method="prefix_only"), 4, None
        )
        self.assertTrue(all(option.budget == 2 for option in options))
        self.assertTrue(all(option.force_prefix == 2 for option in options))

    def test_options_method_uses_chunk(self):
        plan = lb._plan_for_method("method", _args(), 4, [0.1] * 4)
        options = lb._options_for_method("method", plan, _args(), 4, None)
        self.assertEqual(len(options), 4)
        self.assertEqual(options[0].prefill_chunk, 512)
        self.assertEqual(options[0].mode, "attention")


if __name__ == "__main__":
    unittest.main()
