# coding=utf-8
"""CPU tests for the M3 PPL runner wiring (no model, no GPU)."""

import importlib.util
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "m3_matrix.py"
_spec = importlib.util.spec_from_file_location("m3_matrix", SCRIPT)
m3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m3)


def _args(**overrides):
    values = dict(
        model_name_or_path="test/model",
        prefill_length=512,
        decode_length=2048,
        windows=8,
        query_fraction=0.25,
        prefill_chunk=0,
        score_mode="residual",
        a_l_json=None,
        static_selection_json=None,
        a_l_fingerprint=None,
        a_l_full_fingerprint=None,
        residual_length=128,
        num_kv_heads=8,
        head_dim=128,
        dtype_bytes=2,
        k_bits=2,
        v_bits=2,
        group_size=32,
    )
    values.update(overrides)
    return Namespace(**values)


class ParseMethodsTest(unittest.TestCase):
    def test_main_and_all(self):
        main = m3._parse_methods("main")
        keys = [spec.key for spec in main]
        self.assertIn("method", keys)
        self.assertIn("fixed_window", keys)
        self.assertNotIn("all_prefill", keys)
        self.assertEqual(len(m3._parse_methods("all")), 9)

    def test_dedup_and_order(self):
        specs = m3._parse_methods("method,fixed_window,method")
        self.assertEqual([spec.key for spec in specs], ["method", "fixed_window"])

    def test_unknown(self):
        with self.assertRaises(KeyError):
            m3._parse_methods("nope")
        with self.assertRaises(SystemExit):
            m3._parse_methods(",")


class OptionsTest(unittest.TestCase):
    def test_method_options(self):
        spec = m3.get_method("method")
        plan = SimpleNamespace(P=[10] * 32)
        options = m3._options_for_spec(spec, plan, _args(), 32, seed=5)
        self.assertEqual(len(options), 32)
        self.assertEqual(options[0].budget, 10)
        self.assertEqual(options[0].force_prefix, 0)
        self.assertEqual(options[0].mode, "attention")
        self.assertEqual(options[1].seed, 6)

    def test_kivi_default(self):
        spec = m3.get_method("kivi_default")
        options = m3._options_for_spec(spec, None, _args(), 4, seed=0)
        self.assertTrue(all(option.budget == 0 for option in options))

    def test_all_prefill(self):
        spec = m3.get_method("all_prefill")
        options = m3._options_for_spec(spec, None, _args(prefill_length=64), 4, seed=0)
        self.assertTrue(all(option.budget == 64 for option in options))

    def test_prefix_only(self):
        spec = m3.get_method("prefix_only")
        plan = SimpleNamespace(P=[0] * 4)
        options = m3._options_for_spec(spec, plan, _args(), 4, seed=0)
        self.assertTrue(all(option.budget == 2 for option in options))

    def test_static_requires_positions(self):
        spec = m3.get_method("static_attention")
        plan = SimpleNamespace(P=[8] * 4)
        with self.assertRaises(SystemExit):
            m3._options_for_spec(spec, plan, _args(), 4, seed=0)
        positions = [[2, 3, 4], [2, 3, 4], [2, 3, 4], [2, 3, 4]]
        options = m3._options_for_spec(
            spec, plan, _args(), 4, seed=0, static_positions=positions
        )
        self.assertEqual(options[0].static_positions, [2, 3, 4])

    def test_budget_overflow(self):
        spec = m3.get_method("method")
        plan = SimpleNamespace(P=[510] * 32)
        with self.assertRaises(SystemExit):
            m3._options_for_spec(spec, plan, _args(prefill_length=16), 32, seed=0)


class StaticPayloadTest(unittest.TestCase):
    def test_round_trip(self):
        payload = {
            "layers": [
                {"positions": [2, 5]},
                {"positions": [3]},
            ]
        }
        self.assertEqual(
            m3._normalise_static_payload(payload, 2), [[2, 5], [3]]
        )

    def test_wrong_layer_count(self):
        with self.assertRaises(SystemExit):
            m3._normalise_static_payload({"layers": [{"positions": []}]}, 2)

    def test_file_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "static.json"
            path.write_text(json.dumps({"layers": [[1, 2], [3, 4]]}))
            self.assertEqual(
                m3._load_static_selection(str(path), 2), [[1, 2], [3, 4]]
            )

    def test_plan_fingerprint_and_stale_artifact(self):
        plan = SimpleNamespace(P=[8, 8, 8])
        fingerprint = m3._plan_fingerprint(plan)
        self.assertEqual(fingerprint, m3._value_fingerprint([8.0, 8.0, 8.0]))
        self.assertNotEqual(
            fingerprint, m3._plan_fingerprint(SimpleNamespace(P=[9, 8, 7]))
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "static.json"
            path.write_text(
                json.dumps(
                    {
                        "force_prefix": 2,
                        "total_budget": 24,
                        "plan_fingerprint": fingerprint,
                        "layers": [[1, 2], [3, 4], [5, 6]],
                    }
                )
            )
            self.assertEqual(
                m3._load_static_selection(
                    str(path),
                    3,
                    expected_plan_fingerprint=fingerprint,
                ),
                [[1, 2], [3, 4], [5, 6]],
            )
            with self.assertRaises(SystemExit):
                m3._load_static_selection(
                    str(path),
                    3,
                    expected_plan_fingerprint="different",
                )

    def test_file_loader_validates_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "static.json"
            path.write_text(
                json.dumps(
                    {
                        "force_prefix": 2,
                        "total_budget": 256,
                        "layers": [[1, 2], [3, 4]],
                    }
                )
            )
            self.assertEqual(
                m3._load_static_selection(
                    str(path), 2, expected_force_prefix=2, expected_total_budget=256
                ),
                [[1, 2], [3, 4]],
            )
            with self.assertRaises(SystemExit):
                m3._load_static_selection(
                    str(path), 2, expected_force_prefix=0
                )
            with self.assertRaises(SystemExit):
                m3._load_static_selection(
                    str(path), 2, expected_total_budget=320
                )


class RunRecordsTest(unittest.TestCase):
    def test_filters_by_contract_and_dedupes(self):
        args = _args()
        base = {
            "method": "method",
            "allocation": "attention",
            "selection": "attention",
            "force_prefix": 0,
            "total_budget": 320,
            "selection_offset": 2,
            "seed": 0,
            "k_bits": 2,
            "v_bits": 2,
            "group_size": 32,
            "residual_length": 128,
            "prefill_length": 512,
            "decode_length": 2048,
            "windows": 8,
            "query_fraction": 0.25,
            "score_mode": "residual",
            "prefill_chunk": 0,
            "a_l_json": None,
            "static_selection_json": None,
            "a_l_fingerprint": None,
            "a_l_full_fingerprint": None,
            "ppl": 7.0,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runs.jsonl"
            lines = [
                dict(base),
                dict(base, ppl=7.1),  # latest wins
                dict(base, k_bits=4, ppl=9.0),  # other contract
                dict(
                    base,
                    method="fixed_window",
                    allocation="uniform",
                    selection="fixed_window",
                    force_prefix=0,
                    total_budget=320,
                    selection_offset=2,
                    seed=0,
                    ppl=7.3,
                ),
            ]
            path.write_text(
                "\n".join(json.dumps(line) for line in lines) + "\n"
            )
            records = m3._read_run_records(path, args)
            by_key = {record["method"]: record for record in records}
            self.assertEqual(len(records), 2)
            self.assertEqual(by_key["method"]["ppl"], 7.1)
            self.assertEqual(by_key["fixed_window"]["ppl"], 7.3)
            done = m3._existing_runs(records)
            self.assertIn(("method", 0), done)

    def test_match_rejects_changed_plan_or_calibration(self):
        args = _args(
            score_mode="residual",
            prefill_chunk=0,
            a_l_json="a.json",
            static_selection_json=None,
            a_l_fingerprint="abc",
            a_l_full_fingerprint="def",
        )
        record = {
            "method": "method",
            "allocation": "attention",
            "selection": "attention",
            "force_prefix": 0,
            "total_budget": 320,
            "selection_offset": 2,
            "k_bits": 2,
            "v_bits": 2,
            "group_size": 32,
            "residual_length": 128,
            "prefill_length": 512,
            "decode_length": 2048,
            "windows": 8,
            "query_fraction": 0.25,
            "score_mode": "residual",
            "prefill_chunk": 0,
            "a_l_json": "a.json",
            "static_selection_json": None,
            "a_l_fingerprint": "abc",
            "a_l_full_fingerprint": "def",
        }
        self.assertTrue(m3._record_matches(record, args))
        # The old main-method framing (fp=2, 256 dynamic slots) is a different
        # contract and must not be reused after the definition change.
        self.assertFalse(
            m3._record_matches(
                dict(record, force_prefix=2, total_budget=256), args
            )
        )
        self.assertFalse(m3._record_matches(record, _args(
            score_mode="full",
            prefill_chunk=0,
            a_l_json="a.json",
            static_selection_json=None,
            a_l_fingerprint="abc",
            a_l_full_fingerprint="def",
        )))
        self.assertFalse(m3._record_matches(record, _args(
            score_mode="residual",
            prefill_chunk=512,
            a_l_json="a.json",
            static_selection_json=None,
            a_l_fingerprint="abc",
            a_l_full_fingerprint="def",
        )))
        self.assertFalse(m3._record_matches(record, _args(
            score_mode="residual",
            prefill_chunk=0,
            a_l_json="b.json",
            static_selection_json=None,
            a_l_fingerprint="abc",
            a_l_full_fingerprint="def",
        )))

    def test_match_allows_legacy_record_without_model(self):
        args = _args()
        record = {
            "method": "method",
            "allocation": "attention",
            "selection": "attention",
            "force_prefix": 0,
            "total_budget": 320,
            "selection_offset": 2,
            "seed": 0,
            "k_bits": 2,
            "v_bits": 2,
            "group_size": 32,
            "residual_length": 128,
            "prefill_length": 512,
            "decode_length": 2048,
            "windows": 8,
            "query_fraction": 0.25,
            "score_mode": "residual",
            "prefill_chunk": 0,
            "a_l_json": None,
            "static_selection_json": None,
            "a_l_fingerprint": None,
            "a_l_full_fingerprint": None,
        }
        self.assertTrue(m3._record_matches(record, args))
        self.assertFalse(m3._record_matches(record, _args(k_bits=4)))


class ReferenceTest(unittest.TestCase):
    def test_read_ppl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fp16.json"
            path.write_text(json.dumps({"ppl": 6.9165}))
            self.assertAlmostEqual(m3._read_ppl(str(path)), 6.9165)
            self.assertIsNone(m3._read_ppl(None))

    def test_read_ppl_from_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.json"
            path.write_text(json.dumps({"results": {"kivi_default": {"ppl": 7.4}}}))
            self.assertAlmostEqual(m3._read_ppl(str(path)), 7.4)


class MetadataTest(unittest.TestCase):
    def test_metadata_per_spec(self):
        args = _args()
        plan = SimpleNamespace(P=[10] * 32)
        metadata = m3._metadata_for_spec(m3.get_method("method"), plan, args, 32)
        self.assertEqual(metadata["protected_slots_total"], 32 * 10)
        self.assertEqual(metadata["selection_index_bytes"], 32 * 10 * 4)
        self.assertGreater(metadata["fp_bytes_per_token"], 0)

        fixed = m3._metadata_for_spec(
            m3.get_method("fixed_window"), SimpleNamespace(P=[10] * 32), args, 32
        )
        self.assertEqual(fixed["selection_index_bytes"], 0)

        default = m3._metadata_for_spec(m3.get_method("kivi_default"), None, args, 32)
        self.assertEqual(default["protected_slots_total"], 0)
        self.assertEqual(default["fp_bytes_per_token"], 0)


if __name__ == "__main__":
    unittest.main()
