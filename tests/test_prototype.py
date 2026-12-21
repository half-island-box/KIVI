# coding=utf-8
"""CPU tests for the M2 fake-quant attention prototype (no transformers/triton).

The prototype forward only needs an attention module exposing the HF
projections, rotary module and KIVI hyper-parameters, so the tests build a
small stub instead of loading Llama.
"""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from kivi_sink.attention_stats import attention_mass_from_weights
from kivi_sink.prototype import (
    FAKE_CACHE_LEN,
    LayerOptions,
    _attend,
    _prefill_attend,
    collect_last_stats,
    disable_fake_quant,
    enable_fake_quant,
    fake_quant_attention_forward,
)


class _IdentityRotary(nn.Module):
    def forward(self, value, position_ids):
        batch, _, seq_len, head_dim = value.shape
        cos = torch.ones(batch, seq_len, head_dim, dtype=value.dtype)
        sin = torch.zeros(batch, seq_len, head_dim, dtype=value.dtype)
        return cos, sin


class _StubAttention(nn.Module):
    def __init__(
        self,
        hidden_size=32,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        group_size=8,
        residual_length=8,
        bits=2,
    ):
        super().__init__()
        self.config = SimpleNamespace(pretraining_tp=1)
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_key_value_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_key_value_groups = num_heads // num_kv_heads
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.rotary_emb = _IdentityRotary()
        self.k_bits = bits
        self.v_bits = bits
        self.group_size = group_size
        self.residual_length = residual_length
        self.m2_options = LayerOptions()


class _StubLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _StubAttention()


class _StubModel(nn.Module):
    def __init__(self, num_layers=2):
        super().__init__()
        self.model = SimpleNamespace(
            layers=nn.ModuleList([_StubLayer() for _ in range(num_layers)])
        )


def _run_prefill(attention, seq_len=16, batch=2):
    hidden = torch.randn(batch, seq_len, attention.hidden_size)
    position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)
    with torch.no_grad():
        output, _, cache = fake_quant_attention_forward(
            attention,
            hidden,
            position_ids=position_ids,
            use_cache=True,
        )
    return output, cache


def _run_decode(attention, cache, steps=1):
    hidden = torch.randn(
        cache[0].shape[0] if cache[0] is not None else 1, 1, attention.hidden_size
    )
    seq_len = cache[-1]
    position_ids = torch.full((hidden.shape[0], 1), seq_len, dtype=torch.long)
    with torch.no_grad():
        output, _, next_cache = fake_quant_attention_forward(
            attention,
            hidden,
            position_ids=position_ids,
            past_key_value=cache,
            use_cache=True,
        )
    return output, next_cache


class PrefillCacheTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.attention = _StubAttention()
        self.attention.m2_options = LayerOptions(
            budget=5, force_prefix=2, mode="attention"
        )

    def test_residual_aware_selection_excludes_v_tail(self):
        # residual_length=8, seq_len=16 -> V bound 8; no protected slot may
        # land inside KIVI's own FP residual window [8, 16).
        _, cache = _run_prefill(self.attention, seq_len=16, batch=2)
        indices = cache[6]
        mask = cache[7]
        protected = indices[mask].tolist()
        self.assertTrue(protected)
        self.assertTrue(all(position < 8 for position in protected))

    def test_residual_side_none_restores_old_interval(self):
        self.attention.m2_options = LayerOptions(
            budget=10, force_prefix=2, mode="attention", residual_side="none"
        )
        _, cache = _run_prefill(self.attention, seq_len=16, batch=2)
        indices = cache[6]
        mask = cache[7]
        protected = indices[mask].tolist()
        self.assertTrue(any(position >= 8 for position in protected))

    def test_shapes_and_cache_layout(self):
        output, cache = _run_prefill(self.attention, seq_len=16, batch=2)
        self.assertEqual(tuple(output.shape), (2, 16, 32))
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(len(cache), FAKE_CACHE_LEN)
        self.assertEqual(cache[-1], 16)
        key_quant, key_full, value_quant, value_full = cache[:4]
        self.assertEqual(tuple(key_quant.shape), (2, 2, 16, 8))
        self.assertIsNone(key_full)
        self.assertEqual(tuple(value_quant.shape), (2, 2, 8, 8))
        self.assertEqual(tuple(value_full.shape), (2, 2, 8, 8))
        key_prot, value_prot, indices, mask = cache[4:8]
        self.assertEqual(tuple(key_prot.shape), (2, 2, 5, 8))
        self.assertEqual(tuple(value_prot.shape), (2, 2, 5, 8))
        self.assertEqual(tuple(indices.shape), (2, 5))
        self.assertTrue(mask.all())
        for row in indices:
            self.assertEqual(row[:2].tolist(), [0, 1])
            self.assertEqual(len(set(row.tolist())), 5)
            self.assertTrue(all(0 <= value < 16 for value in row.tolist()))

    def test_prefix_can_be_the_whole_budget(self):
        self.attention.m2_options = LayerOptions(budget=2, force_prefix=2)
        _, cache = _run_prefill(self.attention)
        self.assertEqual(cache[6].tolist(), [[0, 1], [0, 1]])

    def test_zero_budget_has_no_protection(self):
        self.attention.m2_options = LayerOptions(budget=0)
        _, cache = _run_prefill(self.attention)
        self.assertIsNone(cache[4])
        self.assertIsNone(cache[6])

    def test_fixed_window_selection_is_positional(self):
        self.attention.m2_options = LayerOptions(
            budget=10,
            force_prefix=0,
            mode="fixed_window",
            offset=2,
            residual_side="none",
        )
        _, cache = _run_prefill(self.attention, seq_len=16, batch=2)
        self.assertEqual(
            cache[6].tolist(), [list(range(2, 12)), list(range(2, 12))]
        )

    def test_random_selection_is_seeded(self):
        options = LayerOptions(
            budget=4, force_prefix=2, mode="random", seed=11
        )
        self.attention.m2_options = options
        _, first = _run_prefill(self.attention)
        self.attention.m2_options = LayerOptions(
            budget=4, force_prefix=2, mode="random", seed=11
        )
        _, second = _run_prefill(self.attention)
        self.assertEqual(first[6].tolist(), second[6].tolist())

    def test_oracle_selection_runs(self):
        self.attention.m2_options = LayerOptions(
            budget=4, force_prefix=2, mode="oracle"
        )
        output, cache = _run_prefill(self.attention)
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(tuple(cache[6].shape), (2, 4))

    def test_sampled_query_matches_attention_when_all_queries_sampled(self):
        torch.manual_seed(21)
        attention = _StubAttention()
        hidden = torch.randn(2, 16, attention.hidden_size)
        position_ids = torch.arange(16).unsqueeze(0).expand(2, -1)
        attention.m2_options = LayerOptions(
            budget=4,
            force_prefix=2,
            mode="attention",
            query_fraction=1.0,
            residual_side="none",
        )
        with torch.no_grad():
            _, _, cache_attention = fake_quant_attention_forward(
                attention,
                hidden,
                position_ids=position_ids,
                use_cache=True,
            )
        attention.m2_options = LayerOptions(
            budget=4,
            force_prefix=2,
            mode="sampled_query",
            query_fraction=1.0,
            residual_side="none",
            proxy_num_queries=16,
        )
        with torch.no_grad():
            output, _, cache_proxy = fake_quant_attention_forward(
                attention,
                hidden,
                position_ids=position_ids,
                use_cache=True,
            )
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(
            cache_proxy[6].tolist(), cache_attention[6].tolist()
        )

    def test_sampled_query_subset_runs(self):
        attention = _StubAttention()
        attention.m2_options = LayerOptions(
            budget=4,
            force_prefix=2,
            mode="sampled_query",
            query_fraction=0.25,
            residual_side="none",
            proxy_num_queries=4,
        )
        output, cache = _run_prefill(attention, seq_len=16, batch=2)
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(tuple(cache[6].shape), (2, 4))
        for row in cache[6]:
            self.assertEqual(len(set(row.tolist())), 4)


class DecodeCacheTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.attention = _StubAttention()
        self.attention.m2_options = LayerOptions(
            budget=5, force_prefix=2, mode="attention"
        )
        _, self.cache = _run_prefill(self.attention, seq_len=16, batch=2)

    def test_decode_schedule_after_eight_steps(self):
        cache = self.cache
        for _ in range(8):
            output, cache = _run_decode(self.attention, cache)
            self.assertTrue(torch.isfinite(output).all())
        # K: prefill left no FP window, so 8 decode steps fill it and it is
        # quantised in-place -> 24 quantised tokens, no FP window.
        self.assertEqual(cache[-1], 24)
        self.assertEqual(tuple(cache[0].shape), (2, 2, 24, 8))
        self.assertIsNone(cache[1])
        # V: one FP token slides out per step -> 16 quantised + 8 FP.
        self.assertEqual(tuple(cache[2].shape), (2, 2, 16, 8))
        self.assertEqual(tuple(cache[3].shape), (2, 2, 8, 8))

    def test_protected_tokens_survive_decode(self):
        cache = self.cache
        indices = cache[6].clone()
        key_prot = cache[4].clone()
        for _ in range(4):
            _, cache = _run_decode(self.attention, cache)
        self.assertTrue(torch.equal(cache[6], indices))
        self.assertTrue(torch.equal(cache[4], key_prot))

    def test_collect_stats(self):
        self.attention.m2_options = LayerOptions(
            budget=5,
            force_prefix=2,
            mode="attention",
            collect_scores=True,
            collect_error=True,
        )
        _run_prefill(self.attention, seq_len=16, batch=2)
        self.assertEqual(tuple(self.attention.m2_last_scores.shape), (2, 16))
        error = self.attention.m2_last_error
        self.assertGreater(error["e_k"], 0.0)
        self.assertGreater(error["e_v"], 0.0)
        self.assertEqual(error["tokens"], 32)


class PatchTest(unittest.TestCase):
    def test_enable_and_disable(self):
        torch.manual_seed(2)
        model = _StubModel(num_layers=2)
        original = model.model.layers[0].self_attn.forward
        options = [
            LayerOptions(budget=4, force_prefix=2, residual_side="none"),
            LayerOptions(budget=3, force_prefix=0, residual_side="none"),
        ]
        enable_fake_quant(model, options)
        hidden = torch.randn(1, 8, 32)
        position_ids = torch.arange(8).unsqueeze(0)
        with torch.no_grad():
            output, _, cache = model.model.layers[0].self_attn(
                hidden, position_ids=position_ids, use_cache=True
            )
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(cache[-1], 8)
        self.assertEqual(tuple(cache[6].shape), (1, 4))
        stats = collect_last_stats(model)
        self.assertIn("selection", stats[0])
        disable_fake_quant(model)
        self.assertEqual(model.model.layers[0].self_attn.forward, original)
        self.assertFalse(hasattr(model.model.layers[0].self_attn, "m2_options"))

    def test_wrong_number_of_options(self):
        model = _StubModel(num_layers=2)
        with self.assertRaises(ValueError):
            enable_fake_quant(model, [LayerOptions()])

    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            LayerOptions(budget=2, force_prefix=3).validate()
        with self.assertRaises(ValueError):
            LayerOptions(budget=2, mode="nope").validate()
        with self.assertRaises(ValueError):
            LayerOptions(
                budget=10, force_prefix=2, mode="fixed_window", offset=1
            ).validate()
        LayerOptions(
            budget=10, force_prefix=2, mode="fixed_window", offset=2
        ).validate()


class MaskTest(unittest.TestCase):
    def test_prefill_with_2d_padding_mask(self):
        attention = _StubAttention()
        hidden = torch.randn(1, 8, 32)
        position_ids = torch.arange(8).unsqueeze(0)
        # The last two positions are padding and must not leak into the output.
        mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
        with torch.no_grad():
            output, _, cache = fake_quant_attention_forward(
                attention,
                hidden,
                attention_mask=mask,
                position_ids=position_ids,
                use_cache=True,
            )
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(cache[-1], 8)

    def test_prefill_with_4d_additive_mask(self):
        attention = _StubAttention()
        hidden = torch.randn(1, 4, 32)
        position_ids = torch.arange(4).unsqueeze(0)
        mask = torch.full((1, 1, 4, 4), torch.finfo(torch.float32).min)
        for row in range(4):
            mask[:, :, row, : row + 1] = 0.0
        with torch.no_grad():
            output, _, cache = fake_quant_attention_forward(
                attention,
                hidden,
                attention_mask=mask,
                position_ids=position_ids,
                use_cache=True,
            )
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(cache[-1], 4)


class ChunkedPrefillTest(unittest.TestCase):
    def test_matches_monolithic_without_mask(self):
        torch.manual_seed(0)
        query = torch.randn(2, 3, 10, 4)
        key = torch.randn(2, 3, 10, 4)
        value = torch.randn(2, 3, 10, 4)
        output, probabilities = _attend(
            query, key, value, attention_mask=None, causal=True
        )
        expected_mass = attention_mass_from_weights(probabilities, 0.4)
        chunked_output, chunked_mass = _prefill_attend(
            query, key, value, attention_mask=None, query_fraction=0.4, chunk_size=3
        )
        self.assertTrue(torch.allclose(output, chunked_output, atol=1e-5))
        self.assertTrue(torch.allclose(expected_mass, chunked_mass, atol=1e-6))

    def test_matches_monolithic_with_4d_mask(self):
        torch.manual_seed(1)
        query = torch.randn(1, 2, 9, 4)
        key = torch.randn(1, 2, 9, 4)
        value = torch.randn(1, 2, 9, 4)
        mask = torch.full((1, 1, 9, 9), torch.finfo(torch.float32).min)
        for row in range(9):
            mask[:, :, row, : row + 1] = 0.0
        output, probabilities = _attend(query, key, value, mask, causal=True)
        expected_mass = attention_mass_from_weights(probabilities, 0.5)
        chunked_output, chunked_mass = _prefill_attend(
            query, key, value, mask, query_fraction=0.5, chunk_size=4
        )
        self.assertTrue(torch.allclose(output, chunked_output, atol=1e-5))
        self.assertTrue(torch.allclose(expected_mass, chunked_mass, atol=1e-6))

    def test_chunk_size_at_or_above_length_matches(self):
        torch.manual_seed(2)
        query = torch.randn(1, 2, 6, 4)
        key = torch.randn(1, 2, 6, 4)
        value = torch.randn(1, 2, 6, 4)
        output, probabilities = _attend(query, key, value, None, causal=True)
        expected_mass = attention_mass_from_weights(probabilities, 1.0)
        chunked_output, chunked_mass = _prefill_attend(
            query, key, value, None, query_fraction=1.0, chunk_size=0
        )
        self.assertTrue(torch.allclose(output, chunked_output, atol=1e-6))
        self.assertTrue(torch.allclose(expected_mass, chunked_mass, atol=1e-6))

    def test_static_layer_options_validate(self):
        with self.assertRaises(ValueError):
            LayerOptions(budget=3, mode="static").validate()
        LayerOptions(
            budget=3, mode="static", static_positions=(2, 5, 6)
        ).validate()
        with self.assertRaises(ValueError):
            LayerOptions(budget=1, prefill_chunk=-1).validate()

    def test_short_prefill_caps_attention_budget(self):
        attention = _StubAttention(residual_length=8)
        attention.m2_options = LayerOptions(
            budget=32, force_prefix=2, mode="attention", residual_side="none"
        )
        hidden = torch.randn(1, 4, 32)
        position_ids = torch.arange(4).unsqueeze(0)
        with torch.no_grad():
            _, _, cache = fake_quant_attention_forward(
                attention, hidden, position_ids=position_ids, use_cache=True
            )
        indices = cache[6][0][cache[7][0]]
        self.assertEqual(len(indices), 4)

    def test_short_prefill_truncates_fixed_window(self):
        attention = _StubAttention(residual_length=8)
        attention.m2_options = LayerOptions(
            budget=32,
            force_prefix=0,
            mode="fixed_window",
            offset=2,
            residual_side="none",
        )
        hidden = torch.randn(1, 4, 32)
        position_ids = torch.arange(4).unsqueeze(0)
        with torch.no_grad():
            _, _, cache = fake_quant_attention_forward(
                attention, hidden, position_ids=position_ids, use_cache=True
            )
        indices = cache[6][0][cache[7][0]]
        self.assertEqual(indices.tolist(), [2, 3])

    def test_prefill_uses_static_positions(self):
        attention = _StubAttention(residual_length=8)
        attention.m2_options = LayerOptions(
            budget=3,
            mode="static",
            static_positions=(3, 5, 6),
            prefill_chunk=4,
            residual_side="none",
        )
        hidden = torch.randn(1, 8, 32)
        position_ids = torch.arange(8).unsqueeze(0)
        with torch.no_grad():
            _, _, cache = fake_quant_attention_forward(
                attention, hidden, position_ids=position_ids, use_cache=True
            )
        indices = cache[6]
        self.assertEqual(indices.tolist(), [[3, 5, 6]])


if __name__ == "__main__":
    unittest.main()
