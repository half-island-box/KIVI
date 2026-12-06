# coding=utf-8
"""CPU tests for the M3 matrix registry and budget accounting."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from kivi_sink.bench.m3 import (
    M3_MATRIX,
    aggregate_seed_records,
    budget_metadata,
    expand_seed_runs,
    get_method,
    render_markdown_table,
    summary_row,
    write_runs_jsonl,
    write_summary_csv,
    write_summary_markdown,
)


class MatrixTest(unittest.TestCase):
    def test_keys_are_unique(self):
        keys = [spec.key for spec in M3_MATRIX]
        self.assertEqual(len(keys), len(set(keys)))

    def test_get_method(self):
        spec = get_method("method")
        self.assertEqual(spec.allocation, "attention")
        self.assertEqual(spec.selection, "attention")
        self.assertEqual(spec.force_prefix, 0)
        self.assertEqual(spec.total_budget, 320)
        with self.assertRaises(KeyError):
            get_method("nope")

    def test_deterministic_rows_run_once(self):
        for key in ("method", "fixed_window", "prefix_only", "uniform_attention"):
            self.assertEqual(get_method(key).run_seeds(), (0,))

    def test_random_runs_three_seeds(self):
        spec = get_method("full_random")
        self.assertEqual(spec.run_seeds(), (0, 1, 2))
        self.assertEqual(expand_seed_runs(spec), [("full_random", 0), ("full_random", 1), ("full_random", 2)])

    def test_main_control_shares_no_prefix(self):
        spec = get_method("fixed_window")
        self.assertEqual(spec.force_prefix, 0)
        self.assertEqual(spec.total_budget, 320)

    def test_method_and_control_share_slot_budget(self):
        method = get_method("method")
        control = get_method("fixed_window")
        # Both main rows are 320 slots with no forced prefix.
        self.assertEqual(32 * method.force_prefix + method.total_budget, 320)
        self.assertEqual(32 * control.force_prefix + control.total_budget, 320)

    def test_forced_prefix_is_an_observation_row(self):
        spec = get_method("prefix_attention")
        self.assertEqual(spec.force_prefix, 2)
        self.assertEqual(spec.total_budget, 256)
        self.assertFalse(spec.main)
        # Same total slot count as the main method.
        self.assertEqual(
            32 * spec.force_prefix + spec.total_budget,
            32 * get_method("method").force_prefix
            + get_method("method").total_budget,
        )

    def test_budget_only_row_removed(self):
        with self.assertRaises(KeyError):
            get_method("budget_only_attention")

    def test_index_storage_by_mode(self):
        self.assertTrue(get_method("method").stores_indices())
        self.assertTrue(get_method("full_random").stores_indices())
        self.assertFalse(get_method("fixed_window").stores_indices())
        self.assertFalse(get_method("prefix_only").stores_indices())
        self.assertFalse(get_method("all_prefill").stores_indices())


class BudgetMetadataTest(unittest.TestCase):
    def test_fp_and_index_accounting(self):
        metadata = budget_metadata(
            [4, 4],
            residual_length=128,
            num_kv_heads=8,
            head_dim=128,
            dtype_bytes=2,
            index_bytes=4,
            prefill_length=512,
        )
        self.assertEqual(metadata["num_layers"], 2)
        self.assertEqual(metadata["protected_slots_total"], 8)
        self.assertEqual(metadata["fp_slots_total_including_residual"], 8 + 2 * 128)
        # K + V, one token, one layer: 2 * 8 heads * 128 dim * 2 bytes
        self.assertEqual(metadata["kv_bytes_per_token"], 4096)
        self.assertEqual(metadata["protected_bytes_total"], 8 * 4096)
        # Marginal FP bytes per prefill token.
        self.assertEqual(metadata["protected_bytes_per_token"], 8 * 4096 / 512)
        self.assertEqual(metadata["fp_bytes_per_token"], 8 * 4096 / 512)
        self.assertEqual(metadata["residual_bytes_total"], 2 * 128 * 4096)
        self.assertEqual(metadata["fp_bytes_total"], (8 + 256) * 4096)
        self.assertEqual(metadata["selection_index_bytes"], 8 * 4)
        self.assertEqual(metadata["selection_mask_bytes_prefill"], 2 * 512)

    def test_contiguous_modes_store_no_indices(self):
        metadata = budget_metadata(
            [10, 10],
            residual_length=128,
            num_kv_heads=8,
            head_dim=128,
            store_indices=False,
        )
        self.assertEqual(metadata["selection_index_bytes"], 0)
        self.assertFalse(metadata["stores_indices"])

    def test_validation(self):
        with self.assertRaises(ValueError):
            budget_metadata([], residual_length=128, num_kv_heads=8, head_dim=128)
        with self.assertRaises(ValueError):
            budget_metadata([-1], residual_length=128, num_kv_heads=8, head_dim=128)
        with self.assertRaises(ValueError):
            budget_metadata([1], residual_length=-1, num_kv_heads=8, head_dim=128)
        with self.assertRaises(ValueError):
            budget_metadata([1], residual_length=128, num_kv_heads=0, head_dim=128)


class AggregationTest(unittest.TestCase):
    def test_mean_and_sample_std(self):
        result = aggregate_seed_records([{"ppl": 7.0}, {"ppl": 7.2}, {"ppl": 7.4}])
        self.assertEqual(result["runs"], 3)
        self.assertAlmostEqual(result["ppl_mean"], 7.2)
        self.assertAlmostEqual(result["ppl_std"], 0.2)
        self.assertEqual(result["ppl_min"], 7.0)
        self.assertEqual(result["ppl_max"], 7.4)

    def test_single_run_has_no_std(self):
        result = aggregate_seed_records([{"ppl": 7.0}])
        self.assertEqual(result["runs"], 1)
        self.assertIsNone(result["ppl_std"])

    def test_empty(self):
        result = aggregate_seed_records([])
        self.assertEqual(result["runs"], 0)
        self.assertIsNone(result["ppl_mean"])

    def test_summary_row_signs(self):
        spec = get_method("method")
        row = summary_row(
            spec,
            {"runs": 1, "ppl_mean": 7.0577, "ppl_std": None},
            metadata={"protected_slots_total": 320, "fp_bytes_per_token": 100},
            kivi_ppl=7.4027,
            fp16_ppl=6.9165,
        )
        self.assertAlmostEqual(row["improvement_vs_kivi"], 0.345, places=6)
        self.assertAlmostEqual(row["gap_to_fp16"], 0.1412, places=6)
        self.assertEqual(row["seeds"], "0")


class OutputTest(unittest.TestCase):
    def test_csv_and_markdown_and_jsonl(self):
        spec = get_method("method")
        row = summary_row(
            spec, {"runs": 1, "ppl_mean": 7.0, "ppl_std": None}
        )
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "summary.csv"
            self.assertEqual(write_summary_csv([row], str(csv_path)), csv_path)
            with csv_path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["method"], "method")

            md_path = Path(tmp) / "summary.md"
            write_summary_markdown([row], str(md_path))
            text = md_path.read_text(encoding="utf-8")
            self.assertIn("| method |", text)
            self.assertIn("7.0000", text)

            jsonl_path = Path(tmp) / "runs.jsonl"
            write_runs_jsonl([{"method": "method", "seed": 0}], str(jsonl_path))
            write_runs_jsonl([{"method": "method", "seed": 1}], str(jsonl_path))
            lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[1])["seed"], 1)

    def test_render_table_handles_missing(self):
        text = render_markdown_table([{"method": "m", "ppl_mean": None}])
        self.assertIn("| m |", text)
        self.assertIn("-", text)


if __name__ == "__main__":
    unittest.main()
