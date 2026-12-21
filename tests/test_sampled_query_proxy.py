# coding=utf-8
"""Unit tests for kivi_sink.sampled_query_proxy."""

import math
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from kivi_sink.attention_stats import causal_attention_mass
from kivi_sink.bench.calibration import SampledQueryCapture
from kivi_sink.sampled_query_proxy import (
    apply_rope_qk,
    sample_query_positions,
    sampled_query_attention_scores,
)


def _positions(batch, seq_len):
    return torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(batch, -1).clone()


class SampleQueryPositionsTest(unittest.TestCase):
    def test_stratified_window(self):
        positions = sample_query_positions(16, num_queries=4, query_fraction=0.25)
        self.assertTrue(torch.equal(positions, torch.tensor([12, 13, 14, 15])))

    def test_stratified_sparse(self):
        positions = sample_query_positions(16, num_queries=2, query_fraction=0.25)
        self.assertTrue(torch.equal(positions, torch.tensor([12, 15])))

    def test_more_queries_than_window_uses_all(self):
        positions = sample_query_positions(8, num_queries=10, query_fraction=0.25)
        self.assertTrue(torch.equal(positions, torch.tensor([6, 7])))

    def test_single_query_takes_last(self):
        self.assertTrue(
            torch.equal(
                sample_query_positions(10, num_queries=1, query_fraction=0.5),
                torch.tensor([9]),
            )
        )

    def test_last_mode(self):
        positions = sample_query_positions(
            12, num_queries=5, query_fraction=0.25, mode="last"
        )
        self.assertTrue(torch.equal(positions, torch.tensor([11])))

    def test_random_mode_deterministic_and_in_window(self):
        first = sample_query_positions(64, 5, 0.25, mode="random", seed=7)
        second = sample_query_positions(64, 5, 0.25, mode="random", seed=7)
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(len(torch.unique(first)), 5)
        self.assertTrue(bool((first >= 48).all()) and bool((first < 64).all()))
        self.assertEqual(first.numel(), 5)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            sample_query_positions(0, 4)
        with self.assertRaises(ValueError):
            sample_query_positions(8, 0)
        with self.assertRaises(ValueError):
            sample_query_positions(8, 4, 0.0)
        with self.assertRaises(ValueError):
            sample_query_positions(8, 4, 1.5)
        with self.assertRaises(ValueError):
            sample_query_positions(8, 4, mode="unknown")


class SampledQueryScoresTest(unittest.TestCase):
    def test_matches_exact_when_all_window_queries_sampled(self):
        torch.manual_seed(0)
        query = torch.randn(2, 6, 12, 8)
        key = torch.randn(2, 2, 12, 8)  # GQA: 3 query heads per KV head
        positions = _positions(2, 12)
        exact = causal_attention_mass(query, key, query_fraction=0.25)
        proxy = sampled_query_attention_scores(
            query,
            key,
            positions,
            num_queries=12,
            query_fraction=0.25,
        )
        self.assertEqual(tuple(proxy.shape), (2, 12))
        self.assertTrue(torch.allclose(proxy, exact, atol=1e-5))
        self.assertTrue(torch.allclose(proxy.sum(dim=-1), torch.ones(2), atol=1e-5))

    def test_matches_exact_full_query_fraction(self):
        torch.manual_seed(1)
        query = torch.randn(1, 4, 9, 16)
        key = torch.randn(1, 4, 9, 16)
        positions = _positions(1, 9)
        exact = causal_attention_mass(query, key, query_fraction=1.0)
        proxy = sampled_query_attention_scores(
            query, key, positions, num_queries=9, query_fraction=1.0
        )
        self.assertTrue(torch.allclose(proxy, exact, atol=1e-5))

    def test_chunked_matches_unchunked(self):
        torch.manual_seed(2)
        query = torch.randn(1, 4, 20, 8)
        key = torch.randn(1, 2, 20, 8)
        positions = _positions(1, 20)
        full = sampled_query_attention_scores(
            query, key, positions, num_queries=4, query_fraction=0.5
        )
        chunked = sampled_query_attention_scores(
            query,
            key,
            positions,
            num_queries=4,
            query_fraction=0.5,
            chunk_size=3,
        )
        self.assertTrue(torch.allclose(full, chunked, atol=1e-6))

    def test_causal_masking_keeps_future_zero_for_early_window(self):
        torch.manual_seed(3)
        query = torch.randn(1, 2, 4, 8)
        key = torch.randn(1, 2, 4, 8)
        positions = _positions(1, 4)
        scores = sampled_query_attention_scores(
            query,
            key,
            positions,
            num_queries=4,
            query_fraction=1.0,
            mode="last",  # only query 3 is sampled
        )
        self.assertTrue(torch.allclose(scores.sum(dim=-1), torch.ones(1), atol=1e-6))
        self.assertTrue((scores >= 0).all())

    def test_padding_mask(self):
        torch.manual_seed(4)
        query = torch.randn(1, 2, 6, 4)
        key = torch.randn(1, 2, 6, 4)
        positions = _positions(1, 6)
        mask = torch.tensor([[True, True, True, True, False, False]])
        proxy = sampled_query_attention_scores(
            query,
            key,
            positions,
            valid_mask=mask,
            num_queries=4,
            query_fraction=1.0,
        )
        exact = causal_attention_mass(query[:, :, :4], key[:, :, :4], query_fraction=1.0)
        self.assertTrue(torch.allclose(proxy[:, :4], exact, atol=1e-5))
        self.assertTrue(torch.equal(proxy[:, 4:], torch.zeros(1, 2)))
        self.assertAlmostEqual(float(proxy.sum()), 1.0, places=5)

    def test_scores_are_deterministic_and_positive(self):
        torch.manual_seed(5)
        query = torch.randn(1, 4, 32, 8)
        key = torch.randn(1, 4, 32, 8)
        positions = _positions(1, 32)
        kwargs = dict(num_queries=6, query_fraction=0.25)
        first = sampled_query_attention_scores(query, key, positions, **kwargs)
        second = sampled_query_attention_scores(query, key, positions, **kwargs)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue((first >= 0).all())
        self.assertTrue(torch.isfinite(first).all())

    def test_broadcasts_batch_one_positions_and_mask(self):
        torch.manual_seed(7)
        query = torch.randn(4, 4, 10, 8)
        key = torch.randn(4, 2, 10, 8)
        positions = torch.arange(10).unsqueeze(0)  # [1, T] like HF position_ids
        mask = torch.ones(1, 10, dtype=torch.bool)
        scores = sampled_query_attention_scores(
            query,
            key,
            positions,
            valid_mask=mask,
            num_queries=4,
            query_fraction=0.5,
        )
        expected = sampled_query_attention_scores(
            query,
            key,
            positions.expand(4, -1),
            valid_mask=mask.expand(4, -1),
            num_queries=4,
            query_fraction=0.5,
        )
        self.assertEqual(tuple(scores.shape), (4, 10))
        self.assertTrue(torch.allclose(scores, expected, atol=1e-6))

    def test_invalid_inputs(self):
        query = torch.zeros(1, 2, 4, 8)
        key = torch.zeros(1, 2, 4, 8)
        positions = _positions(1, 4)
        with self.assertRaises(ValueError):
            sampled_query_attention_scores(query, key, positions, num_queries=0)
        with self.assertRaises(ValueError):
            sampled_query_attention_scores(query, key, positions[:, :3])
        with self.assertRaises(ValueError):
            sampled_query_attention_scores(
                query, key, positions, valid_mask=torch.ones(1, 3, dtype=torch.bool)
            )
        with self.assertRaises(ValueError):
            sampled_query_attention_scores(query, key, positions, mode="bad")


class _StubSelfAttn(nn.Module):
    def __init__(self, num_heads=4, kv_heads=2, head_dim=8, hidden=32):
        super().__init__()
        self.q_proj = nn.Linear(hidden, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        position_embeddings=None,
    ):
        query = self.q_proj(hidden_states)
        key = self.k_proj(hidden_states)
        return query, key


class _StubCaptureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            hidden_size=32,
        )
        layer = nn.Module()
        layer.self_attn = _StubSelfAttn()
        model = nn.Module()
        model.layers = nn.ModuleList([layer])
        self.model = model


class SampledQueryCaptureTest(unittest.TestCase):
    def test_hooks_capture_post_rope_qk_scores(self):
        torch.manual_seed(10)
        model = _StubCaptureModel()
        hidden = torch.randn(1, 12, 32)
        cos = torch.ones(1, 12, 8)
        sin = torch.zeros(1, 12, 8)
        capture = SampledQueryCapture(
            model,
            num_queries=4,
            query_fraction=0.5,
            query_mode="stratified",
        )
        capture.set_context(
            valid_mask=torch.ones(1, 12, dtype=torch.bool),
        )
        capture.start()
        try:
            with torch.no_grad():
                query_raw, key_raw = model.model.layers[0].self_attn(
                    hidden,
                    attention_mask=torch.ones(1, 12, dtype=torch.long),
                    position_ids=torch.arange(12).unsqueeze(0),
                    position_embeddings=(cos, sin),
                )
        finally:
            capture.stop()
        query = query_raw.view(1, 12, 4, 8).transpose(1, 2)
        key = key_raw.view(1, 12, 2, 8).transpose(1, 2)
        expected = sampled_query_attention_scores(
            query,
            key,
            torch.arange(12).unsqueeze(0),
            valid_mask=torch.ones(1, 12, dtype=torch.bool),
            num_queries=4,
            query_fraction=0.5,
            mode="stratified",
        )[0]
        self.assertIn(0, capture.scores)
        self.assertTrue(torch.allclose(capture.scores[0], expected, atol=1e-6))

    def test_clear_resets_scores(self):
        model = _StubCaptureModel()
        capture = SampledQueryCapture(model, num_queries=2, query_fraction=1.0)
        capture.start()
        try:
            hidden = torch.randn(1, 6, 32)
            cos = torch.ones(1, 6, 8)
            sin = torch.zeros(1, 6, 8)
            with torch.no_grad():
                model.model.layers[0].self_attn(
                    hidden, position_embeddings=(cos, sin)
                )
            self.assertIn(0, capture.scores)
            capture.clear()
            self.assertEqual(capture.scores, {})
        finally:
            capture.stop()


class ApplyRopeTest(unittest.TestCase):
    def test_identity_rotation(self):
        query = torch.randn(2, 3, 5, 8)
        key = torch.randn(2, 2, 5, 8)
        cos = torch.ones(2, 5, 8)
        sin = torch.zeros(2, 5, 8)
        q_out, k_out = apply_rope_qk(query, key, cos, sin)
        self.assertTrue(torch.allclose(q_out, query))
        self.assertTrue(torch.allclose(k_out, key))

    def test_quarter_turn_matches_rotate_half(self):
        query = torch.arange(8, dtype=torch.float32).reshape(1, 1, 1, 8)
        key = query.clone()
        cos = torch.zeros(1, 1, 8)
        sin = torch.ones(1, 1, 8)
        q_out, _ = apply_rope_qk(query, key, cos, sin)
        expected = torch.cat((-query[..., 4:], query[..., :4]), dim=-1)
        self.assertTrue(torch.allclose(q_out, expected))

    def test_preserves_norm(self):
        torch.manual_seed(6)
        query = torch.randn(1, 2, 4, 16)
        key = torch.randn(1, 1, 4, 16)
        # Use actual rotation angles (paired across halves) for a norm-preserving check.
        theta_half = torch.randn(1, 4, 8)
        theta = torch.cat([theta_half, theta_half], dim=-1)
        q_out, k_out = apply_rope_qk(query, key, torch.cos(theta), torch.sin(theta))
        self.assertTrue(
            torch.allclose(
                torch.linalg.vector_norm(q_out, dim=-1),
                torch.linalg.vector_norm(query, dim=-1),
                atol=1e-5,
            )
        )
        self.assertTrue(
            torch.allclose(
                torch.linalg.vector_norm(k_out, dim=-1),
                torch.linalg.vector_norm(key, dim=-1),
                atol=1e-5,
            )
        )


if __name__ == "__main__":
    unittest.main()
