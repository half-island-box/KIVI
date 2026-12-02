# coding=utf-8
"""CPU integration tests for M4 inside the fake-quant attention forward."""

import copy
import unittest

import torch

from kivi_sink.metrics import collect_decode_metrics
from kivi_sink.prototype import (
    FAKE_CACHE_LEN,
    LayerOptions,
    enable_fake_quant,
    fake_quant_attention_forward,
)
from tests.test_prototype import _StubAttention, _StubModel


def _prefill(attention, seq_len=16, batch=2, seed=0):
    torch.manual_seed(seed)
    hidden = torch.randn(batch, seq_len, attention.hidden_size)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)
    with torch.no_grad():
        output, _, cache = fake_quant_attention_forward(
            attention, hidden, position_ids=position_ids, use_cache=True
        )
    return output, cache


def _decode(attention, cache, steps=3, seed=7):
    generator = torch.Generator().manual_seed(seed)
    outputs = []
    for _ in range(steps):
        batch = cache[0].shape[0] if cache[0] is not None else cache[2].shape[0]
        hidden = torch.randn(
            batch, 1, attention.hidden_size, generator=generator
        )
        position_ids = torch.full((batch, 1), cache[-1], dtype=torch.long)
        with torch.no_grad():
            output, _, cache = fake_quant_attention_forward(
                attention,
                hidden,
                position_ids=position_ids,
                past_key_value=cache,
                use_cache=True,
            )
        outputs.append(output.clone())
    return outputs, cache


class PolicyGatingTest(unittest.TestCase):
    def test_policy_off_has_no_tracker(self):
        attention = _StubAttention()
        attention.m2_options = LayerOptions(budget=0)
        _, cache = _prefill(attention)
        self.assertFalse(hasattr(attention, "m4_tracker"))
        _decode(attention, cache)
        self.assertFalse(hasattr(attention, "m4_tracker"))

    def test_zero_capacity_matches_policy_off(self):
        """Enabling the policy with no slots must not change any number."""
        base = _StubAttention()
        base.m2_options = LayerOptions(budget=0)
        reference_output, reference_cache = _prefill(base)
        reference_steps, reference_cache = _decode(base, reference_cache)

        patched = copy.deepcopy(base)
        patched.m2_options = LayerOptions(
            budget=0,
            decode_policy="score_rank",
            decode_slots=0,
            decode_obs_window=2,
        )
        prefill_output, cache = _prefill(patched)
        stepped, cache = _decode(patched, cache)

        self.assertTrue(torch.equal(reference_output, prefill_output))
        for expected, actual in zip(reference_steps, stepped):
            self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(reference_cache[-1], cache[-1])
        self.assertEqual(len(cache), FAKE_CACHE_LEN)
        self.assertFalse(patched.m4_tracker.dyn_mask.any())
        self.assertGreater(patched.m4_tracker.metrics.quantized, 0)


class KeepQuantizeTest(unittest.TestCase):
    def _options(self, **kwargs):
        base = dict(
            budget=0,
            decode_policy="threshold",
            decode_slots=2,
            decode_obs_window=2,
            decode_threshold=0.0,
        )
        base.update(kwargs)
        return LayerOptions(**base)

    def test_threshold_keeps_after_observation_window(self):
        attention = _StubAttention()
        attention.m2_options = self._options()
        _, cache = _prefill(attention, seq_len=16, batch=2)
        self.assertIsNotNone(attention.m4_tracker)
        _, cache = _decode(attention, cache, steps=3)
        tracker = attention.m4_tracker
        tracker.validate()
        self.assertGreaterEqual(tracker.metrics.kept, 1)
        self.assertTrue(tracker.dyn_mask.any())
        kept = tracker.dyn_pos[tracker.dyn_mask].tolist()
        self.assertTrue(all(position >= 16 for position in kept))
        self.assertEqual(len(cache), FAKE_CACHE_LEN)
        self.assertEqual(cache[-1], 19)

    def test_key_norm_score_mode_runs(self):
        attention = _StubAttention()
        attention.m2_options = self._options(
            decode_score_mode="key_norm", decode_slots=1
        )
        _, cache = _prefill(attention, seq_len=16, batch=2)
        _, cache = _decode(attention, cache, steps=3)
        tracker = attention.m4_tracker
        tracker.validate()
        self.assertGreaterEqual(tracker.metrics.kept, 1)

    def test_reorder_keeps_membership(self):
        attention = _StubAttention()
        attention.m2_options = self._options(
            decode_slots=2, decode_reorder_every=1
        )
        _, cache = _prefill(attention, seq_len=16, batch=2)
        _, cache = _decode(attention, cache, steps=4)
        tracker = attention.m4_tracker
        tracker.validate()
        self.assertGreaterEqual(tracker.metrics.reorders, 1)

    def test_decode_requires_prefill_tracker(self):
        attention = _StubAttention()
        attention.m2_options = LayerOptions(
            budget=0, decode_policy="score_rank", decode_slots=1
        )
        # Hand-build a cache with the prototype layout but no tracker.
        _, cache = _prefill(attention)
        attention.m4_tracker = None
        with self.assertRaises(RuntimeError):
            _decode(attention, cache, steps=1)


class MetricsIntegrationTest(unittest.TestCase):
    def test_collect_metrics_accumulates_across_prefills(self):
        model = _StubModel(num_layers=2)
        options = LayerOptions(
            budget=0,
            decode_policy="threshold",
            decode_slots=1,
            decode_obs_window=2,
            decode_threshold=0.0,
        )
        enable_fake_quant(model, options)
        for layer in model.model.layers:
            attention = layer.self_attn
            _, cache = _prefill(attention)
            _, cache = _decode(attention, cache, steps=3)
            # A second sequence must archive the first one's counters.
            _, cache = _prefill(attention)
            _, cache = _decode(attention, cache, steps=3)

        payload = collect_decode_metrics(model)
        self.assertEqual(payload["num_layers_with_m4"], 2)
        self.assertEqual(payload["totals"]["steps"], 12)
        # One decision per batch row per sequence (batch=2, two sequences,
        # two layers).
        self.assertEqual(payload["totals"]["decisions"], 8)
        self.assertGreater(payload["totals"]["kept"], 0)
        self.assertGreater(payload["overhead_per_layer_bytes"], 0)
        self.assertIsNotNone(payload["totals"]["ms_per_step"])

    def test_metrics_are_reset_on_enable(self):
        model = _StubModel(num_layers=1)
        options = LayerOptions(
            budget=0,
            decode_policy="threshold",
            decode_slots=1,
            decode_obs_window=1,
            decode_threshold=0.0,
        )
        enable_fake_quant(model, options)
        attention = model.model.layers[0].self_attn
        _, cache = _prefill(attention)
        _decode(attention, cache, steps=3)
        self.assertGreater(attention.m4_tracker.metrics.steps, 0)
        enable_fake_quant(model, options)
        self.assertEqual(attention.m4_metrics_archive.steps, 0)
        self.assertEqual(attention.m4_tracker, None)


if __name__ == "__main__":
    unittest.main()
