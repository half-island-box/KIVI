# coding=utf-8
"""CPU tests for M4 decode counters and overhead accounting."""

import unittest
from types import SimpleNamespace

from kivi_sink.decode_policy import DecodePolicyConfig
from kivi_sink.metrics import (
    DecodeMetrics,
    collect_decode_metrics,
    decode_overhead_bytes,
    merge_metric_totals,
)


class CounterTest(unittest.TestCase):
    def test_add_and_peaks(self):
        first = DecodeMetrics(steps=2, decisions=2, kept=1, quantized=1, peak_used_slots=1)
        second = DecodeMetrics(steps=3, decisions=3, kept=2, quantized=1, peak_used_slots=2)
        merged = first.copy().add(second)
        self.assertEqual(merged.steps, 5)
        self.assertEqual(merged.kept, 3)
        self.assertEqual(merged.peak_used_slots, 2)

    def test_ms_per_step(self):
        self.assertIsNone(DecodeMetrics().ms_per_step)
        metrics = DecodeMetrics(steps=4, policy_seconds=0.004)
        self.assertAlmostEqual(metrics.ms_per_step, 1.0)

    def test_copy_is_independent(self):
        first = DecodeMetrics(steps=1)
        second = first.copy()
        second.steps = 5
        self.assertEqual(first.steps, 1)

    def test_from_dict_ignores_derived_fields(self):
        metrics = DecodeMetrics.from_dict({"steps": 3, "ms_per_step": 99.0})
        self.assertEqual(metrics.steps, 3)


class OverheadTest(unittest.TestCase):
    def test_exact_bytes(self):
        payload = decode_overhead_bytes(
            capacity=2,
            obs_window=3,
            num_heads=2,
            head_dim=4,
            dtype_bytes=2,
            batch_size=1,
        )
        self.assertEqual(payload["observation_tokens"], 4)
        self.assertEqual(payload["kv_bytes_per_token"], 32)
        self.assertEqual(payload["observation_bytes"], 128)
        self.assertEqual(payload["dynamic_slot_bytes"], 64)
        self.assertEqual(payload["bookkeeping_bytes"], 78)
        self.assertEqual(payload["per_layer_bytes"], 270)

    def test_batch_scales_kv_and_bookkeeping(self):
        one = decode_overhead_bytes(
            capacity=1, obs_window=1, num_heads=1, head_dim=2, batch_size=1
        )
        four = decode_overhead_bytes(
            capacity=1, obs_window=1, num_heads=1, head_dim=2, batch_size=4
        )
        self.assertEqual(four["per_layer_bytes"], 4 * one["per_layer_bytes"])

    def test_rejects_bad_values(self):
        with self.assertRaises(ValueError):
            decode_overhead_bytes(
                capacity=-1, obs_window=1, num_heads=1, head_dim=1
            )
        with self.assertRaises(ValueError):
            decode_overhead_bytes(
                capacity=1, obs_window=1, num_heads=0, head_dim=1
            )


class CollectTest(unittest.TestCase):
    def _fake_model(self):
        config = DecodePolicyConfig(capacity=1, obs_window=2)
        tracker = SimpleNamespace(
            metrics=DecodeMetrics(steps=3, decisions=3, kept=1, quantized=2),
            config=config,
            obs_window=2,
            num_heads=1,
            head_dim=2,
            dtype_bytes=2,
            batch_size=1,
        )
        attention = SimpleNamespace(
            m4_tracker=tracker,
            m4_metrics_archive=DecodeMetrics(steps=2, decisions=2, kept=1, quantized=1),
        )
        layer = SimpleNamespace(self_attn=attention)
        return SimpleNamespace(model=SimpleNamespace(layers=[layer]))

    def test_collects_archive_plus_current(self):
        payload = collect_decode_metrics(self._fake_model())
        totals = payload["totals"]
        self.assertEqual(totals["steps"], 5)
        self.assertEqual(totals["kept"], 2)
        self.assertEqual(payload["num_layers_with_m4"], 1)
        self.assertGreater(payload["overhead"]["per_layer_bytes"], 0)
        self.assertEqual(payload["layers"][0]["config"]["capacity"], 1)

    def test_unpatched_model_is_empty(self):
        layer = SimpleNamespace(self_attn=SimpleNamespace())
        model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
        payload = collect_decode_metrics(model)
        self.assertEqual(payload["num_layers_with_m4"], 0)
        self.assertIsNone(payload["overhead"])


class MergeTest(unittest.TestCase):
    def test_merge_samples(self):
        merged = merge_metric_totals(
            [
                {
                    "metrics": {"steps": 2, "kept": 1},
                    "overhead": {"per_layer_bytes": 10},
                },
                {
                    "metrics": {"steps": 3, "kept": 2},
                    "overhead": {"per_layer_bytes": 10},
                },
            ]
        )
        self.assertEqual(merged["steps"], 5)
        self.assertEqual(merged["kept"], 3)
        self.assertEqual(merged["samples"], 2)
        self.assertEqual(merged["overhead_per_layer_bytes"], 10)


if __name__ == "__main__":
    unittest.main()
