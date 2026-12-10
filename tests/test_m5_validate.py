# coding=utf-8
"""CPU tests for the M5 validator / E5 residual-length scan (M4.5)."""

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "m5_validate", REPO_ROOT / "scripts" / "m5_validate.py"
)
m5_runner = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = m5_runner
_spec.loader.exec_module(m5_runner)


def _args(**overrides):
    argv = []
    for key, value in overrides.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                argv.append(flag)
        else:
            argv += [flag, str(value)]
    return m5_runner._build_parser().parse_args(argv)


class ResidualValuesTest(unittest.TestCase):
    def test_single_value(self):
        self.assertEqual(m5_runner._residual_values(_args(residual_length=32)), [32])

    def test_scan_values(self):
        args = _args(residual_lengths="16,32,64")
        self.assertEqual(m5_runner._residual_values(args), [16, 32, 64])

    def test_scan_overrides_single(self):
        args = _args(residual_length=8, residual_lengths="16,32")
        self.assertEqual(m5_runner._residual_values(args), [16, 32])

    def test_rejects_non_multiple(self):
        args = _args(residual_lengths="16,20", group_size=8)
        with self.assertRaises(SystemExit):
            m5_runner._residual_values(args)

    def test_rejects_duplicates(self):
        args = _args(residual_lengths="32,32")
        with self.assertRaises(SystemExit):
            m5_runner._residual_values(args)


class SingleRunTest(unittest.TestCase):
    def test_flat_report_has_partition_ledger_and_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "validate.json"
            with redirect_stdout(io.StringIO()):
                code = m5_runner.main(
                    [
                        "--seq-len", "32",
                        "--steps", "4",
                        "--budget", "5",
                        "--residual-length", "8",
                        "--json-out", str(target),
                    ]
                )
            self.assertEqual(code, 0)
            report = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(report["config"]["residual_length"], 8)
        self.assertTrue(report["passed"])
        self.assertEqual(report["failures"], [])
        self.assertTrue(report["partition"]["ok"])
        self.assertTrue(report["ledger"]["ok"])
        self.assertTrue(report["dynamic_overlay"]["empty_overlay_noop"])
        partition = report["partition"]
        self.assertEqual(
            partition["k_quant_tokens"]
            + partition["k_fp_tokens"]
            + partition["k_recent_tokens"],
            partition["length"],
        )
        self.assertEqual(
            partition["v_quant_tokens"]
            + partition["v_fp_tokens"]
            + partition["v_recent_tokens"],
            partition["length"],
        )


class ResidualScanTest(unittest.TestCase):
    def test_scan_payload_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "e5.json"
            with redirect_stdout(io.StringIO()):
                code = m5_runner.main(
                    [
                        "--seq-len", "64",
                        "--steps", "4",
                        "--budget", "8",
                        "--residual-lengths", "16,32,64",
                        "--json-out", str(target),
                    ]
                )
            self.assertEqual(code, 0)
            payload = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["scan"]["residual_lengths"], [16, 32, 64])
        self.assertEqual(len(payload["cases"]), 3)
        summary = payload["summary"]
        self.assertTrue(summary["all_passed"])
        self.assertTrue(summary["partition_ok"])
        self.assertTrue(summary["ledger_ok"])
        self.assertTrue(summary["dynamic_overlay_stable"])
        self.assertEqual(summary["recent_tokens"]["16"]["v"], 16)
        self.assertEqual(summary["recent_tokens"]["32"]["v"], 32)
        for bits in summary["effective_bits_per_token"].values():
            self.assertGreater(bits, 0.0)
        for case in payload["cases"]:
            self.assertTrue(case["passed"], case["failures"])
            self.assertTrue(case["partition"]["ok"])


if __name__ == "__main__":
    unittest.main()
