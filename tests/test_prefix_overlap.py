# coding=utf-8
"""CPU tests for the E0 overlap diagnostic (scripts/prefix_overlap.py)."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "prefix_overlap.py"
_spec = importlib.util.spec_from_file_location("prefix_overlap", SCRIPT)
prefix_overlap = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = prefix_overlap  # dataclasses needs the module registered
_spec.loader.exec_module(prefix_overlap)


class ResidualTailTest(unittest.TestCase):
    def test_v_keeps_full_window(self):
        self.assertEqual(prefix_overlap.residual_tail_length(512, 128, "v"), 128)
        self.assertEqual(prefix_overlap.residual_tail_length(100, 128, "v"), 100)
        self.assertEqual(prefix_overlap.residual_tail_length(128, 128, "v"), 128)

    def test_k_window_is_modulo(self):
        self.assertEqual(prefix_overlap.residual_tail_length(512, 128, "k"), 0)
        self.assertEqual(prefix_overlap.residual_tail_length(480, 128, "k"), 96)
        self.assertEqual(prefix_overlap.residual_tail_length(100, 128, "k"), 100)
        self.assertEqual(prefix_overlap.residual_tail_length(128, 128, "k"), 0)

    def test_zero_residual(self):
        self.assertEqual(prefix_overlap.residual_tail_length(512, 0, "v"), 0)
        self.assertEqual(prefix_overlap.residual_tail_length(512, 0, "k"), 0)

    def test_bad_side(self):
        with self.assertRaises(ValueError):
            prefix_overlap.residual_tail_length(512, 128, "q")


class OverlapCountTest(unittest.TestCase):
    def test_counts_only_tail(self):
        positions = [0, 1, 300, 384, 400, 511]
        self.assertEqual(prefix_overlap.overlap_count(positions, 512, 128), 3)
        self.assertEqual(prefix_overlap.overlap_count(positions, 512, 0), 0)
        self.assertEqual(prefix_overlap.overlap_count(positions, 512, 512), 6)


class TopPositionsTest(unittest.TestCase):
    def test_excludes_prefix_and_breaks_ties_low_index(self):
        scores = [100, 99, 5, 5, 1]
        selected = prefix_overlap.top_positions(
            scores, slots=2, length=5, force_prefix=2
        )
        self.assertEqual(selected, [2, 3])

    def test_slots_over_available_is_rejected(self):
        with self.assertRaises(ValueError):
            prefix_overlap.top_positions([1, 2, 3], slots=3, length=3, force_prefix=1)

    def test_length_over_scores_is_rejected(self):
        with self.assertRaises(ValueError):
            prefix_overlap.top_positions([1, 2], slots=1, length=3, force_prefix=0)


class StaticSelectionTest(unittest.TestCase):
    def test_drops_out_of_range_and_backfills(self):
        # frozen 4/5 are beyond T=4; slots=2 must backfill from the low end.
        selected = prefix_overlap.static_selection(
            [0, 1, 2, 3, 4, 5], slots=2, length=4, force_prefix=2
        )
        self.assertEqual(selected, [2, 3])

    def test_frozen_positions_are_kept(self):
        selected = prefix_overlap.static_selection(
            [3, 1, 7, 6], slots=2, length=8, force_prefix=2
        )
        self.assertEqual(selected, [3, 6])

    def test_cannot_fill_slots(self):
        with self.assertRaises(ValueError):
            prefix_overlap.static_selection(
                [5], slots=3, length=2, force_prefix=0
            )


class AnalyzeTest(unittest.TestCase):
    def test_online_provider_counts_v_and_k(self):
        # T=5, R=3: V tail = 3 positions [2,5); K tail = 5 % 3 = 2 -> [3,5).
        scores = [0.0, 0.0, 0.1, 0.2, 0.3]
        provider = prefix_overlap.ScoreSelectionProvider(
            scores_by_layer=[scores, scores],
            slots_by_layer=[2, 1],
            force_prefix=0,
            name="unit",
        )
        result = prefix_overlap.analyze_sample(provider, length=5, residual_length=3, force_prefix=0)
        self.assertEqual(result.selected, 3)
        self.assertEqual(result.v_residual, 3)
        self.assertEqual(result.k_residual, 2)
        self.assertEqual(result.v_overlap, 3)  # [3,4] and [4]
        self.assertEqual(result.k_overlap, 3)  # [3,4] and [4]

    def test_prefix_enters_protected_but_not_selected(self):
        provider = prefix_overlap.FrozenSelectionProvider(
            frozen_by_layer=[[2, 3]],
            force_prefix=2,
        )
        result = prefix_overlap.analyze_sample(provider, length=8, residual_length=4, force_prefix=2)
        self.assertEqual(result.selected, 2)
        self.assertEqual(result.protected, 4)  # 2 selected + 2 prefix
        self.assertEqual(result.v_overlap, 0)


class VerdictTest(unittest.TestCase):
    def _summary(self, v_overlap, selected, k_overlap=0, k_residual=0):
        return {
            "source": "unit",
            "samples": 1,
            "length": 512,
            "residual_length": 128,
            "k_residual": k_residual,
            "v_residual": 128,
            "selected": selected,
            "protected": selected,
            "v_overlap": v_overlap,
            "k_overlap": k_overlap,
            "v_ratio": v_overlap / selected,
            "k_ratio": k_overlap / selected,
            "v_ratio_all": v_overlap / selected,
            "k_ratio_all": k_overlap / selected,
            "v_ratio_max_sample": v_overlap / selected,
            "k_ratio_max_sample": k_overlap / selected,
            "per_layer": {},
        }

    def test_gate_flags_v_and_k(self):
        verdict = prefix_overlap.build_verdict(
            [
                self._summary(10, 100),  # V 10% -> exclude
                self._summary(2, 100, k_overlap=9, k_residual=96),  # K 9% -> exclude
            ],
            threshold=0.05,
        )
        self.assertTrue(verdict["decisions"][0]["exclude_v_tail"])
        self.assertFalse(verdict["decisions"][0]["exclude_k_tail"])  # k_residual=0
        self.assertTrue(verdict["decisions"][1]["exclude_k_tail"])

    def test_under_threshold_keeps_interval(self):
        verdict = prefix_overlap.build_verdict([self._summary(1, 100)], threshold=0.05)
        self.assertFalse(verdict["any_exclude_v_tail"])


class LoaderTest(unittest.TestCase):
    def test_positions_payload_roundtrip(self):
        payload = {
            "force_prefix": 1,
            "prefill_length": 8,
            "layers": [{"positions": [0, 3, 4]}, {"positions": [2]}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "positions.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            loaded = prefix_overlap.load_positions_payload(str(path))
        self.assertEqual(loaded["force_prefix"], 1)
        self.assertEqual(loaded["prefill_length"], 8)
        self.assertEqual(loaded["frozen_by_layer"], [[0, 3, 4], [2]])

    def test_plan_requires_p(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            path.write_text(json.dumps({"force_prefix": 2}), encoding="utf-8")
            with self.assertRaises(ValueError):
                prefix_overlap.load_plan(str(path))


if __name__ == "__main__":
    unittest.main()
