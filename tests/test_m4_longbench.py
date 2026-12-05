# coding=utf-8
"""CPU tests for the M4 LongBench runner plan/build path."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M4_LONGBENCH = _load_module(
    "m4_longbench_for_tests", REPO_ROOT / "scripts" / "m4_longbench.py"
)


class BuildOnlyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.a_l = self.root / "a_l.json"
        self.a_l.write_text(json.dumps({"a_l": [1.0, 2.0, 3.0, 4.0]}))

    def tearDown(self):
        self.tmp.cleanup()

    def test_build_only_is_fair(self):
        out = self.root / "out"
        code = M4_LONGBENCH.main(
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
        payload = json.loads((out / "longbench_plan.json").read_text())
        self.assertEqual(payload["num_layers"], 4)
        self.assertIn("samsum", payload["tasks"])
        combined = payload["modes"]["combined_static"]["metadata"]
        dynamic = payload["modes"]["dynamic_score_rank"]["metadata"]
        self.assertEqual(combined["total_slots"], dynamic["total_slots"])

    def test_run_name_encodes_mode(self):
        args = type(
            "Args",
            (),
            {
                "model_name_or_path": "org/Model",
                "run_suffix": None,
                "max_length": 4096,
                "group_size": 32,
                "residual_length": 128,
            },
        )()
        name = M4_LONGBENCH._run_name(args, "dynamic_score_rank", 2)
        self.assertIn("Model_m4-dynamic_score_rank_4096_2bits", name)

        args.run_suffix = "m4-obs32"
        name = M4_LONGBENCH._run_name(args, "dynamic_score_rank", 2)
        self.assertIn("Model_m4-obs32-dynamic_score_rank_4096_2bits", name)


if __name__ == "__main__":
    unittest.main()
