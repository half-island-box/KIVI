# coding=utf-8
"""CPU tests for the combined M3 summary table."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "m3_summary.py"
_spec = importlib.util.spec_from_file_location("m3_summary", SCRIPT)
summary = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(summary)


def _write(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


class LoadLongBenchTest(unittest.TestCase):
    def test_averages_runs_and_uses_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = list(summary.DEFAULT_TASKS)
            plan = {"force_prefix": 0, "P": [10] * 32}
            for seed, base in ((0, 40.0), (1, 44.0)):
                run = root / f"m_run_s{seed}"
                _write(run / "run_meta.json", {"method": "method", "plan": plan})
                _write(run / "result.json", {task: base + 10 for task in tasks})
            rows = summary.load_longbench(str(root), tasks)
            self.assertEqual(rows["method"]["longbench_runs"], 2)
            self.assertAlmostEqual(rows["method"]["longbench_mean"], 52.0)

    def test_missing_root(self):
        self.assertEqual(summary.load_longbench("/does/not/exist", ["trec"]), {})


class LoadPplRemapTest(unittest.TestCase):
    def test_old_specs_are_remapped_or_dropped(self):
        def row(method, allocation, selection, fp, budget, offset=2):
            return {
                "method": method,
                "allocation": allocation,
                "selection": selection,
                "force_prefix": fp,
                "total_budget": budget,
                "selection_offset": offset,
                "ppl_mean": 7.0,
            }

        payload = {
            "rows": [
                row("method", "attention", "attention", 2, 256),
                row("budget_only_attention", "attention", "attention", 0, 320),
                row("full_random", "attention", "random", 2, 256),
                row("fixed_window", "uniform", "fixed_window", 0, 320),
            ],
            "metadata": {
                "method": {"fp_bytes_per_token": 2560},
                "budget_only_attention": {"fp_bytes_per_token": 2560},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "matrix.json"
            _write(path, payload)
            rows = summary.load_ppl(str(path))
            self.assertEqual(set(rows), {"prefix_attention", "method", "fixed_window"})
            self.assertEqual(rows["method"]["ppl_mean"], 7.0)
            self.assertEqual(
                rows["method"]["metadata"]["fp_bytes_per_token"], 2560
            )
            self.assertNotIn("full_random", rows)

    def test_longbench_old_plan_is_remapped(self):
        current = {"method": "method", "plan": {"force_prefix": 0, "P": [10] * 32}}
        old = {"method": "method", "plan": {"force_prefix": 2, "P": [8] * 32}}
        self.assertEqual(summary._meta_spec_key(current), "method")
        self.assertEqual(summary._meta_spec_key(old), "prefix_attention")
        # Old random/uniform/static at fp=2 has no current equivalent.
        old_random = {"method": "full_random", "plan": {"force_prefix": 2, "P": [8] * 32}}
        self.assertIsNone(summary._meta_spec_key(old_random))


class LoadNiahTest(unittest.TestCase):
    def test_averages_seed_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = {"force_prefix": 0, "P": [10] * 32}
            _write(root / "method.json", {
                "method": "method",
                "plan": plan,
                "overall_accuracy": 0.8,
                "metadata": {"fp_bytes_per_token": 2560},
            })
            _write(root / "full_random-s0.json", {
                "method": "full_random",
                "plan": plan,
                "overall_accuracy": 0.2,
            })
            _write(root / "full_random-s1.json", {
                "method": "full_random",
                "plan": plan,
                "overall_accuracy": 0.4,
            })
            _write(root / "cases.json", {"cases": []})
            rows = summary.load_niah(str(root))
            self.assertAlmostEqual(rows["full_random"]["niah_mean"], 0.3)
            self.assertEqual(rows["full_random"]["niah_runs"], 2)
            self.assertEqual(rows["method"]["metadata"]["fp_bytes_per_token"], 2560)


class BuildRowsTest(unittest.TestCase):
    def test_deltas_and_missing_values(self):
        ppl = {
            "kivi_default": {"ppl_mean": 7.4},
            "method": {
                "ppl_mean": 7.0,
                "metadata": {"fp_bytes_per_token": 2560, "selection_index_bytes": 1280},
            },
        }
        longbench = {"method": {"longbench_mean": 50.0, "longbench_runs": 1}}
        niah = {"method": {"niah_mean": 0.6, "niah_runs": 1, "metadata": None}}
        rows = summary.build_rows(
            ppl,
            longbench,
            niah,
            fp16_longbench=51.32,
            kivi_longbench=50.73,
            fp16_ppl=6.9165,
        )
        by_method = {row["method"]: row for row in rows}
        method = by_method["method"]
        self.assertAlmostEqual(method["delta_ppl_vs_kivi"], 0.4)
        self.assertAlmostEqual(method["delta_lb_vs_fp16"], -1.32)
        self.assertAlmostEqual(method["delta_lb_vs_kivi"], -0.73)
        self.assertAlmostEqual(by_method["fp16"]["ppl_mean"], 6.9165)
        self.assertAlmostEqual(by_method["fp16"]["longbench_mean"], 51.32)
        self.assertAlmostEqual(by_method["kivi_default"]["longbench_mean"], 50.73)
        self.assertEqual(method["fp_bytes_per_token"], 2560.0)

    def test_key_deltas(self):
        rows = [
            {"method": "kivi_default", "ppl_mean": 7.4},
            {"method": "method", "ppl_mean": 7.0},
            {"method": "fixed_window", "ppl_mean": 7.35},
            {"method": "prefix_attention", "ppl_mean": 7.06},
        ]
        deltas = summary.key_deltas(rows)
        self.assertAlmostEqual(deltas["method_vs_kivi"], 0.4)
        self.assertAlmostEqual(deltas["method_vs_fixed_window"], 0.35)
        self.assertAlmostEqual(deltas["method_vs_prefix_attention"], 0.06)
        text = summary.render_key_deltas(deltas)
        self.assertIn("+0.4000", text)

    def test_markdown_and_csv(self):
        rows = summary.build_rows({}, {}, {}, fp16_longbench=51.32, kivi_longbench=50.73)
        text = summary.render_markdown(rows)
        self.assertIn("| method |", text)
        self.assertIn("kivi_default", text)
        with tempfile.TemporaryDirectory() as tmp:
            path = summary.write_csv(rows, str(Path(tmp) / "out.csv"))
            self.assertTrue(path.exists())
            header = path.read_text().splitlines()[0]
            self.assertIn("delta_ppl_vs_kivi", header)


class MainTest(unittest.TestCase):
    def test_end_to_end_with_empty_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_md = root / "combined.md"
            out_csv = root / "combined.csv"
            code = summary.main([
                "--ppl_json", str(root / "missing.json"),
                "--longbench_root", str(root / "pred"),
                "--niah_dir", str(root / "niah"),
                "--out_md", str(out_md),
                "--out_csv", str(out_csv),
            ])
            self.assertEqual(code, 0)
            self.assertTrue(out_md.exists())
            self.assertIn("| method |", out_md.read_text())


if __name__ == "__main__":
    unittest.main()
