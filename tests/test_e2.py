# coding=utf-8
"""CPU tests for the E2 equal-byte grid and summary (M4.5)."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from kivi_sink.bench.e2 import (
    build_grid,
    cell_filename,
    render_markdown,
    summarize_records,
    write_summary_csv,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "e2_equal_byte", REPO_ROOT / "scripts" / "e2_equal_byte.py"
)
e2_runner = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = e2_runner
_spec.loader.exec_module(e2_runner)


class GridTest(unittest.TestCase):
    def test_grid_matches_the_pivot_table(self):
        cells = build_grid((32, 64, 128))
        triples = [
            (int(cell["B_target"]), int(cell["R"]), int(cell["P_l"])) for cell in cells
        ]
        self.assertEqual(
            triples,
            [
                (32, 32, 0),
                (32, 32, 32),
                (64, 64, 0),
                (64, 32, 32),
                (64, 32, 64),
                (128, 128, 0),
                (128, 96, 32),
                (128, 64, 64),
                (128, 32, 96),
                (128, 32, 128),
            ],
        )
        approx = [cell for cell in cells if cell["approx_zero_r"]]
        self.assertEqual(
            [(c["B_target"], c["R"], c["P_l"]) for c in approx],
            [(32, 32, 32), (64, 32, 64), (128, 32, 128)],
        )

    def test_invalid_grid(self):
        with self.assertRaises(ValueError):
            build_grid((48,))
        with self.assertRaises(ValueError):
            build_grid((64,), step=30, group_size=32)

    def test_filenames_are_unique(self):
        cells = build_grid((32, 64, 128))
        names = [cell_filename(cell, "uniform") for cell in cells]
        self.assertEqual(len(names), len(set(names)))


def _record(residual, p_l, ppl, num_layers=2, allocation="uniform"):
    return {
        "k_bits": 2,
        "v_bits": 2,
        "group_size": 32,
        "residual_length": residual,
        "prefill_length": 512,
        "decode_length": 2048,
        "windows": 8,
        "force_prefix": 0,
        "plans": {allocation: {"P": [p_l] * num_layers}},
        "results": {allocation: {"ppl": ppl, "seconds": 1.0, "tokens": 16}},
    }


class SummaryTest(unittest.TestCase):
    def _cells(self):
        return build_grid((64,))

    def _records(self):
        cells = self._cells()
        records = {}
        ppls = {(64, 0): 7.40, (32, 32): 7.30, (32, 64): 7.20}
        for cell in cells:
            ppl = ppls[(int(cell["R"]), int(cell["P_l"]))]
            records[cell_filename(cell, "uniform")] = _record(
                int(cell["R"]), int(cell["P_l"]), ppl
            )
        return cells, records

    def test_group_trend_and_delta(self):
        cells, records = self._records()
        summary = summarize_records(
            cells,
            records,
            allocation="uniform",
            expected={"k_bits": 2, "v_bits": 2, "group_size": 32},
        )
        group = summary["groups"][0]
        self.assertEqual(group["best"]["R"], 32)
        self.assertEqual(group["trend"], "protection_favoured")
        self.assertEqual(len(group["equal_byte_rows"]), 2)
        self.assertEqual(len(group["approx_rows"]), 1)
        by_rp = {
            (int(row["R"]), int(row["P_l"])): row for row in summary["rows"]
        }
        self.assertAlmostEqual(by_rp[(32, 32)]["delta_vs_Rmax"], -0.10)
        self.assertAlmostEqual(by_rp[(32, 64)]["delta_vs_Rmax"], -0.20)
        self.assertTrue(by_rp[(32, 64)]["approx_zero_r"])
        self.assertEqual(by_rp[(32, 64)]["B_actual_mean"], 96.0)
        # m2_oracle nests seconds/tokens under results[allocation]; the summary
        # must surface them instead of reporting null.
        self.assertEqual(by_rp[(32, 32)]["seconds"], 1.0)
        self.assertEqual(by_rp[(32, 32)]["tokens"], 16)

    def test_top_level_seconds_fallback(self):
        cells = build_grid((32,))
        records = {}
        for cell in cells:
            record = _record(int(cell["R"]), int(cell["P_l"]), 7.5)
            record["results"]["uniform"].pop("seconds", None)
            record["results"]["uniform"].pop("tokens", None)
            record["seconds"] = 2.0
            record["tokens"] = 32
            records[cell_filename(cell, "uniform")] = record
        summary = summarize_records(cells, records, allocation="uniform")
        self.assertEqual(summary["rows"][0]["seconds"], 2.0)
        self.assertEqual(summary["rows"][0]["tokens"], 32)

    def test_single_equal_byte_cell_is_no_tradeoff(self):
        cells = build_grid((32,))
        records = {}
        for cell in cells:
            records[cell_filename(cell, "uniform")] = _record(
                int(cell["R"]), int(cell["P_l"]), 7.5
            )
        summary = summarize_records(cells, records, allocation="uniform")
        self.assertEqual(summary["groups"][0]["trend"], "no_tradeoff")

    def test_contract_mismatch_is_rejected(self):
        cells, records = self._records()
        name = cell_filename(cells[0], "uniform")
        records[name]["group_size"] = 64
        with self.assertRaises(ValueError):
            summarize_records(
                cells,
                records,
                allocation="uniform",
                expected={"group_size": 32},
            )

    def test_sum_of_p_mismatch_is_rejected(self):
        cells, records = self._records()
        name = cell_filename(cells[0], "uniform")
        records[name]["plans"]["uniform"]["P"] = [1, 1]
        with self.assertRaises(ValueError):
            summarize_records(cells, records, allocation="uniform")

    def test_render_and_csv(self):
        cells, records = self._records()
        summary = summarize_records(cells, records, allocation="uniform")
        markdown = render_markdown(summary)
        self.assertIn("E2 equal-byte curve: uniform", markdown)
        self.assertIn("R=0 proxy", markdown)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.csv"
            write_summary_csv(summary, path)
            text = path.read_text(encoding="utf-8")
            self.assertIn("delta_vs_Rmax", text)
            self.assertEqual(len(text.strip().splitlines()), 4)


class RunnerSmokeTest(unittest.TestCase):
    def test_dry_run_prints_commands_without_gpu(self):
        a_l = REPO_ROOT / "results" / "sink" / "calibration" / "llama31_both_prefix2.json"
        if not a_l.is_file():
            self.skipTest("calibration artifact not present")
        with tempfile.TemporaryDirectory() as tmp:
            code = e2_runner.main(
                [
                    "--dry_run",
                    "--a_l_json",
                    str(a_l),
                    "--budgets",
                    "32",
                    "--allocations",
                    "uniform",
                    "--out_dir",
                    tmp,
                ]
            )
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
