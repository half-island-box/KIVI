# coding=utf-8
"""CPU tests for the M4 PPL-matrix planner (no model)."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from kivi_sink.bench.m4 import M4_MODES

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M4_MATRIX = _load_module("m4_matrix_for_tests", REPO_ROOT / "scripts" / "m4_matrix.py")


class PlannerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.a_l = self.root / "a_l.json"
        self.a_l.write_text(json.dumps({"a_l": [1.0, 2.0, 3.0, 4.0]}))
        self.out = self.root / "out"

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self):
        return M4_MATRIX.main(
            [
                "--plans_only",
                "--model_name_or_path",
                "stub",
                "--num_layers",
                "4",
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
                "--prefill_length",
                "64",
                "--out_dir",
                str(self.out),
            ]
        )

    def test_plans_only_writes_fair_modes(self):
        self.assertEqual(self._run(), 0)
        payload = json.loads((self.out / "matrix.json").read_text())
        self.assertEqual(payload["num_layers"], 4)
        modes = payload["modes"]
        self.assertEqual(
            set(modes), {mode.key for mode in M4_MODES}
        )
        combined = modes["combined_static"]["metadata"]
        dynamic = modes["dynamic_score_rank"]["metadata"]
        self.assertEqual(combined["total_slots"], dynamic["total_slots"])
        self.assertEqual(dynamic["total_slots"], dynamic["fair_budget_slots"])
        self.assertEqual(modes["kivi_default"]["metadata"]["total_slots"], 0)
        for mode in ("dynamic_score_rank", "dynamic_threshold", "dynamic_key_norm"):
            self.assertEqual(modes[mode]["metadata"]["dynamic_slots"], 8)
        plan = payload["plan"]
        prefix = plan["force_prefix"]
        for layer, total in zip(
            modes["dynamic_score_rank"]["layers"], plan["P"]
        ):
            self.assertEqual(
                layer["budget"] + layer["decode_slots"], prefix + total
            )
        for layer, total in zip(modes["combined_static"]["layers"], plan["P"]):
            self.assertEqual(layer["budget"], prefix + total)
        self.assertTrue(
            all(layer["decode_policy"] is None
                for layer in modes["combined_static"]["layers"])
        )

    def test_plan_file_is_written(self):
        self._run()
        self.assertTrue((self.out / "plans" / "m4_plan.json").exists())


class SummaryTest(unittest.TestCase):
    def test_summary_deltas(self):
        records = [
            {"mode": "kivi_default", "ppl": 7.40, "decode_metrics": None},
            {"mode": "combined_static", "ppl": 7.06, "decode_metrics": None},
            {
                "mode": "dynamic_score_rank",
                "ppl": 7.00,
                "decode_metrics": {
                    "totals": {"kept": 5, "quantized": 7, "evicted": 2,
                               "ms_per_step": 0.5},
                    "overhead": {"per_layer_bytes": 100},
                },
            },
        ]
        rows = M4_MATRIX._summary_rows(records, fp16_ppl=6.80)
        dynamic = [row for row in rows if row["mode"] == "dynamic_score_rank"][0]
        self.assertAlmostEqual(dynamic["delta_vs_kivi"], 0.40)
        self.assertAlmostEqual(dynamic["delta_vs_combined_static"], 0.06)
        self.assertAlmostEqual(dynamic["gap_to_fp16"], 0.20)
        self.assertEqual(dynamic["kept"], 5)
        self.assertEqual(dynamic["decode_overhead_bytes"], 100)


if __name__ == "__main__":
    unittest.main()
