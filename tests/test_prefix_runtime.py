# coding=utf-8
"""CPU tests for the M4.5 online prefix validation (stage 3)."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from kivi_sink.prefix_registry import PrefixEntry, PrefixRegistry
from kivi_sink.prefix_runtime import (
    apply_prefix_to_model,
    batch_matches_prefix,
    load_prefix_entry,
    merge_prefix_stats,
    resolve_prefix_entry_from_args,
    validate_entry_against_options,
)
from kivi_sink.prototype import LayerOptions


def _entry(fp=2, ids=(128000, 128006), model="model"):
    return PrefixEntry(
        model_id=model,
        template_hash="tpl",
        calibration_hash="cal",
        fp=fp,
        prefix_token_ids=list(ids),
    )


def _model(budget=5, force_prefix=2):
    base = LayerOptions(budget=budget, force_prefix=force_prefix)
    attention = SimpleNamespace(m2_base_options=base, m2_options=base)
    layer = SimpleNamespace(self_attn=attention)
    return SimpleNamespace(model=SimpleNamespace(layers=[layer])), attention


class LoadTest(unittest.TestCase):
    def _write(self, root: Path):
        registry = PrefixRegistry(root / "registry.json")
        entry = _entry()
        registry.put(entry)
        registry.save()
        calibration = {
            "prefix_detection": {"registry_identity": {"key": entry.key}}
        }
        cal_path = root / "cal.json"
        cal_path.write_text(json.dumps(calibration), encoding="utf-8")
        return root / "registry.json", cal_path, entry

    def test_lookup_by_identity_and_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry_path, cal_path, entry = self._write(root)
            by_identity = load_prefix_entry(
                registry_path, calibration_json=cal_path, model_id="model"
            )
            by_key = load_prefix_entry(registry_path, key=entry.key)
            self.assertEqual(by_identity.key, entry.key)
            self.assertEqual(by_key.key, entry.key)

    def test_missing_identity_or_key_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry_path, cal_path, _ = self._write(root)
            bad = root / "bad.json"
            bad.write_text(json.dumps({"prefix_detection": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_prefix_entry(registry_path, calibration_json=bad)
            with self.assertRaises(ValueError):
                load_prefix_entry(registry_path, key="nope")
            with self.assertRaises(ValueError):
                load_prefix_entry(root / "absent.json", key="nope")

    def test_resolve_from_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry_path, cal_path, entry = self._write(root)
            args = SimpleNamespace(
                prefix_registry=str(registry_path),
                prefix_key=None,
                a_l_json=str(cal_path),
                model_name_or_path="model",
            )
            self.assertEqual(resolve_prefix_entry_from_args(args).key, entry.key)
            args.prefix_registry = None
            self.assertIsNone(resolve_prefix_entry_from_args(args))


class MatchTest(unittest.TestCase):
    def test_tensor_batch_is_all_or_nothing(self):
        entry = _entry()
        self.assertTrue(
            batch_matches_prefix(
                entry, torch.tensor([[128000, 128006, 42], [128000, 128006, 7]])
            )
        )
        self.assertFalse(
            batch_matches_prefix(
                entry, torch.tensor([[128000, 128006, 42], [128000, 99, 7]])
            )
        )
        self.assertTrue(batch_matches_prefix(entry, torch.tensor([128000, 128006, 7])))
        self.assertFalse(batch_matches_prefix(entry, [128000, 99]))

    def test_zero_fp_always_matches(self):
        entry = _entry(fp=0, ids=())
        self.assertTrue(batch_matches_prefix(entry, [1, 2, 3]))


class OptionsTest(unittest.TestCase):
    def test_validate_mismatch(self):
        entry = _entry(fp=1, ids=(1,))
        with self.assertRaises(ValueError):
            validate_entry_against_options(
                [LayerOptions(budget=5, force_prefix=2)], entry
            )
        validate_entry_against_options(
            [LayerOptions(budget=5, force_prefix=1)], entry
        )
        validate_entry_against_options([LayerOptions(budget=0)], entry)

    def test_apply_matching_keeps_budget(self):
        entry = _entry()
        model, attention = _model(budget=5, force_prefix=2)
        stats = apply_prefix_to_model(
            model, entry, torch.tensor([[128000, 128006, 42]])
        )
        self.assertEqual(stats["used_fp"], 2)
        self.assertEqual(stats["reallocated_fp"], 0)
        self.assertFalse(stats["degraded"])
        self.assertEqual(attention.m2_options.force_prefix, 2)
        self.assertEqual(attention.m2_options.budget, 5)
        self.assertEqual(stats["updated_layers"], 1)

    def test_apply_mismatch_degrades_to_zero(self):
        entry = _entry()
        model, attention = _model(budget=5, force_prefix=2)
        stats = apply_prefix_to_model(model, entry, torch.tensor([[1, 2, 3]]))
        self.assertEqual(stats["used_fp"], 0)
        self.assertEqual(stats["reallocated_fp"], 2)
        self.assertTrue(stats["degraded"])
        self.assertEqual(attention.m2_options.force_prefix, 0)
        # B_l stays fixed: the fp=2 prefix slots join the scattered budget,
        # so P_l' = P_l + fp = 3 + 2 = 5 slots are chosen online.
        self.assertEqual(attention.m2_options.budget, 5)

    def test_apply_skips_zero_budget_layers(self):
        entry = _entry()
        model, attention = _model(budget=0, force_prefix=0)
        stats = apply_prefix_to_model(model, entry, torch.tensor([[1, 2]]))
        self.assertEqual(stats["updated_layers"], 0)
        self.assertEqual(attention.m2_options.budget, 0)

    def test_apply_requires_base_options(self):
        model = SimpleNamespace(
            model=SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace())])
        )
        with self.assertRaises(RuntimeError):
            apply_prefix_to_model(model, _entry(), torch.tensor([[1, 2]]))

    def test_apply_none_is_noop(self):
        model, attention = _model()
        stats = apply_prefix_to_model(model, None, torch.tensor([[1, 2]]))
        self.assertIsNone(stats["used_fp"])
        self.assertEqual(attention.m2_options.force_prefix, 2)


class StatsTest(unittest.TestCase):
    def test_merge_counts(self):
        total = None
        total = merge_prefix_stats(
            total,
            {"entry_fp": 2, "used_fp": 2, "batch_size": 3, "matched_rows": 3,
             "degraded": False, "updated_layers": 2},
        )
        total = merge_prefix_stats(
            total,
            {"entry_fp": 2, "used_fp": 0, "batch_size": 2, "matched_rows": 0,
             "degraded": True, "updated_layers": 2},
        )
        self.assertEqual(total["sequences"], 5)
        self.assertEqual(total["matched_sequences"], 3)
        self.assertEqual(total["degraded_sequences"], 2)
        self.assertEqual(total["used_fp"], {"2": 3, "0": 2})
        self.assertEqual(total["batches"], 2)


if __name__ == "__main__":
    unittest.main()
