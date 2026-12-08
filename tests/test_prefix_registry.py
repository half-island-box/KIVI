# coding=utf-8
"""Unit tests for the M4.5 prefix registry and detection (CPU only)."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from kivi_sink.prefix_registry import (
    PrefixEntry,
    PrefixRegistry,
    compute_calibration_hash,
    detect_prefix,
    detect_prefix_bootstrap,
    hash_file,
    hash_text,
    hash_token_ids,
    matches_prefix,
    registry_key,
    resolve_prefix,
)


class DetectPrefixTest(unittest.TestCase):
    def test_detects_smallest_supported_k(self):
        # Layers 0/1: c1=0.4, c2=0.7.  Layers 2/3: c1=0.3, c2=0.4.
        high = [0.4, 0.3, 0.1, 0.1, 0.1]
        low = [0.3, 0.1, 0.2, 0.2, 0.2]
        scores = [[torch.tensor(high), torch.tensor(high)]]
        # one sample, four layers -> use one sample with 4 layers
        scores = [[torch.tensor(high), torch.tensor(high), torch.tensor(low), torch.tensor(low)]]
        result = detect_prefix(scores, k_max=4, tau=0.5, theta=0.5)
        self.assertEqual(result["num_layers"], 4)
        self.assertEqual(result["required_layers"], 2)
        self.assertEqual(result["support"][:2], [0, 2])
        self.assertEqual(result["fp"], 2)

    def test_no_support_falls_back_to_zero(self):
        flat = [0.2] * 5
        scores = [[torch.tensor(flat), torch.tensor(flat)]]
        result = detect_prefix(scores, k_max=3, tau=0.9, theta=0.5)
        self.assertEqual(result["fp"], 0)

    def test_mean_and_median_aggregation(self):
        a = torch.tensor([0.95, 0.03, 0.02])
        b = torch.tensor([0.15, 0.80, 0.05])
        scores = [[a], [b]]
        mean = detect_prefix(scores, k_max=2, tau=0.5, theta=1.0, aggregate="mean")
        median = detect_prefix(
            scores, k_max=2, tau=0.5, theta=1.0, aggregate="median"
        )
        # c1 is 0.95/0.15 -> mean and median are both 0.55 >= tau.
        self.assertEqual(mean["fp"], 1)
        self.assertEqual(median["fp"], 1)
        self.assertAlmostEqual(mean["curve"][0][0], 0.55, places=4)

    def test_rejects_bad_arguments(self):
        scores = [[torch.tensor([0.5, 0.5])]]
        with self.assertRaises(ValueError):
            detect_prefix(scores, k_max=0)
        with self.assertRaises(ValueError):
            detect_prefix(scores, k_max=3)
        with self.assertRaises(ValueError):
            detect_prefix(scores, tau=0.0)
        with self.assertRaises(ValueError):
            detect_prefix(scores, theta=1.5)

    def test_bootstrap_is_stable_for_identical_layers(self):
        high = torch.tensor([0.4, 0.3, 0.1, 0.1, 0.1])
        low = torch.tensor([0.3, 0.1, 0.2, 0.2, 0.2])
        # every sample has the same two high-mass and two low-mass layers
        samples = [
            [high.clone(), high.clone(), low.clone(), low.clone()]
            for _ in range(6)
        ]
        result = detect_prefix_bootstrap(
            samples, n_boot=50, seed=3, k_max=4, tau=0.5, theta=0.5
        )
        self.assertEqual(result["base_fp"], 2)
        self.assertEqual(result["stable_fp"], 2)
        self.assertEqual(result["stability"], 1.0)
        self.assertEqual(result["matches_full"], 1.0)
        self.assertEqual(result["distribution"], {"2": 50})
        self.assertEqual(result["ci_low"], 2)
        self.assertEqual(result["ci_high"], 2)

    def test_bootstrap_respects_seed_and_bad_args(self):
        high = torch.tensor([0.9, 0.05, 0.05])
        low = torch.tensor([0.1, 0.45, 0.45])
        samples = [[high.clone(), low.clone()], [high.clone(), high.clone()]]
        first = detect_prefix_bootstrap(samples, n_boot=20, seed=1, k_max=2)
        second = detect_prefix_bootstrap(samples, n_boot=20, seed=1, k_max=2)
        self.assertEqual(first["distribution"], second["distribution"])
        with self.assertRaises(ValueError):
            detect_prefix_bootstrap(samples, n_boot=0, k_max=2)
        with self.assertRaises(ValueError):
            detect_prefix_bootstrap(samples, n_boot=5, k_max=2, ci=1.5)


class HashTest(unittest.TestCase):
    def test_hashes_are_stable_and_distinct(self):
        self.assertEqual(hash_text("abc"), hash_text("abc"))
        self.assertNotEqual(hash_text("abc"), hash_text("abd"))
        self.assertEqual(hash_token_ids([1, 2, 3]), hash_token_ids([1, 2, 3]))
        self.assertNotEqual(hash_token_ids([1, 2]), hash_token_ids([2, 1]))
        self.assertNotEqual(
            registry_key("m", "t", "c"), registry_key("m", "t", "c2")
        )
        self.assertEqual(len(hash_text("abc")), 16)

    def test_file_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.txt"
            path.write_text("hello", encoding="utf-8")
            first = hash_file(path)
            self.assertEqual(first, hash_file(path))

    def test_calibration_hash_is_order_insensitive(self):
        self.assertEqual(
            compute_calibration_hash(["a", "b"]), compute_calibration_hash(["b", "a"])
        )


class PrefixEntryTest(unittest.TestCase):
    def _entry(self, **overrides):
        values = dict(
            model_id="model",
            template_hash="tpl",
            calibration_hash="cal",
            fp=2,
            prefix_token_ids=[1, 2],
            evidence={"fp_curve": [0.4, 0.7]},
        )
        values.update(overrides)
        return PrefixEntry(**values)

    def test_validate_requires_ids_to_match_fp(self):
        with self.assertRaises(ValueError):
            self._entry(prefix_token_ids=[1]).validate()
        with self.assertRaises(ValueError):
            self._entry(fp=-1).validate()

    def test_round_trip_dict(self):
        entry = self._entry().validate()
        restored = PrefixEntry.from_dict(entry.to_dict())
        self.assertEqual(restored.key, entry.key)
        self.assertEqual(restored.prefix_token_ids, [1, 2])

    def test_unknown_fields_rejected(self):
        payload = self._entry().to_dict()
        payload["surprise"] = 1
        with self.assertRaises(ValueError):
            PrefixEntry.from_dict(payload)


class PrefixRegistryTest(unittest.TestCase):
    def test_put_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "registry.json"
            registry = PrefixRegistry.load(path)
            entry = PrefixEntry(
                model_id="model",
                template_hash="tpl",
                calibration_hash="cal",
                fp=2,
                prefix_token_ids=[1, 2],
            )
            registry.put(entry)
            registry.save()

            reloaded = PrefixRegistry.load(path)
            found = reloaded.get("model", "tpl", "cal")
            self.assertIsNotNone(found)
            self.assertEqual(found.fp, 2)
            self.assertIsNone(reloaded.get("model", "other", "cal"))

    def test_key_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "registry.json"
            entry = PrefixEntry(
                model_id="model",
                template_hash="tpl",
                calibration_hash="cal",
                fp=1,
                prefix_token_ids=[1],
            )
            payload = {
                "schema_version": 1,
                "entries": {"deadbeef": entry.to_dict()},
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                PrefixRegistry.load(path)

    def test_missing_file_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = PrefixRegistry.load(Path(tmp) / "absent.json")
            self.assertEqual(registry.entries, {})


class RuntimePrefixTest(unittest.TestCase):
    def _entry(self):
        return PrefixEntry(
            model_id="m",
            template_hash="t",
            calibration_hash="c",
            fp=2,
            prefix_token_ids=[128000, 128006],
        )

    def test_matches_and_downgrade(self):
        entry = self._entry()
        self.assertTrue(matches_prefix(entry, [128000, 128006, 42]))
        self.assertFalse(matches_prefix(entry, [128000, 42, 43]))
        self.assertEqual(resolve_prefix(entry, [128000, 128006, 42]), 2)
        self.assertEqual(resolve_prefix(entry, [1, 2, 3]), 0)
        self.assertEqual(resolve_prefix(None, [1, 2, 3]), 0)

    def test_tensor_input(self):
        entry = self._entry()
        ids = torch.tensor([[128000, 128006, 42]])
        self.assertTrue(matches_prefix(entry, ids))

    def test_zero_fp_always_matches(self):
        entry = PrefixEntry(
            model_id="m",
            template_hash="t",
            calibration_hash="c",
            fp=0,
        )
        self.assertTrue(matches_prefix(entry, [1, 2, 3]))
        self.assertEqual(resolve_prefix(entry, [1, 2, 3]), 0)


if __name__ == "__main__":
    unittest.main()
