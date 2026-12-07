# coding=utf-8
"""CPU tests for M5 segmented attention (online softmax merge)."""

import unittest

import torch

from kivi_sink.attention_stats import repeat_kv
from kivi_sink.prototype import _attend
from kivi_sink.segmented_attention import Segment, segment_to_dense, segmented_attention


def _segment(positions, batch, heads, head_dim, seed=0, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(
        (batch, heads, len(positions), head_dim), generator=generator, dtype=dtype
    )
    pos = torch.tensor(positions, dtype=torch.long).expand(batch, -1).clone()
    mask = torch.ones_like(pos, dtype=torch.bool)
    return Segment(values=values, positions=pos, mask=mask)


def _dense(segment_list, length):
    return sum(segment_to_dense(segment, length) for segment in segment_list)


def _random_query(batch, heads, query_len, head_dim, seed=7):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((batch, heads, query_len, head_dim), generator=generator)


class ReferenceEquivalenceTest(unittest.TestCase):
    def _compare(self, query, fp, quant, length, causal, mask=None):
        k_dense = _dense([fp[0], quant[0]], length)
        v_dense = _dense([fp[1], quant[1]], length)
        groups = query.shape[1] // k_dense.shape[1]
        reference, reference_probs = _attend(
            query,
            repeat_kv(k_dense, groups),
            repeat_kv(v_dense, groups),
            mask,
            causal=causal,
        )
        output, probs = segmented_attention(
            query,
            fp[0],
            fp[1],
            quant[0],
            quant[1],
            causal=causal,
            attention_mask=mask,
            query_positions=torch.arange(query.shape[-2]).unsqueeze(0).expand(
                query.shape[0], -1
            ),
            return_probabilities=True,
            key_length=length,
        )
        self.assertTrue(torch.allclose(output, reference, atol=1e-6, rtol=1e-5))
        self.assertTrue(
            torch.allclose(probs, reference_probs, atol=1e-6, rtol=1e-5)
        )
        self.assertTrue(
            torch.allclose(probs.sum(dim=-1), torch.ones_like(probs.sum(dim=-1)))
        )
        return output, probs

    def test_fp_only_matches_dense_attention(self):
        batch, kv_heads, head_dim = 2, 2, 4
        length = 7
        query = _random_query(batch, 4, 1, head_dim)
        fp_k = _segment(list(range(length)), batch, kv_heads, head_dim, seed=1)
        fp_v = _segment(list(range(length)), batch, kv_heads, head_dim, seed=2)
        quant_k = _segment([], batch, kv_heads, head_dim)
        quant_v = _segment([], batch, kv_heads, head_dim)
        self._compare(query, (fp_k, fp_v), (quant_k, quant_v), length, causal=False)

    def test_quant_only_matches_dense_attention(self):
        batch, kv_heads, head_dim = 2, 2, 4
        length = 7
        query = _random_query(batch, 2, 1, head_dim)
        fp_k = _segment([], batch, kv_heads, head_dim)
        fp_v = _segment([], batch, kv_heads, head_dim)
        quant_k = _segment(list(range(length)), batch, kv_heads, head_dim, seed=3)
        quant_v = _segment(list(range(length)), batch, kv_heads, head_dim, seed=4)
        self._compare(query, (fp_k, fp_v), (quant_k, quant_v), length, causal=False)

    def test_mixed_segments_match_dense_attention(self):
        batch, kv_heads, head_dim = 2, 2, 4
        length = 10
        query = _random_query(batch, 4, 1, head_dim, seed=11)
        fp_positions = [0, 2, 5, 8, 9]
        quant_positions = [1, 3, 4, 6, 7]
        fp_k = _segment(fp_positions, batch, kv_heads, head_dim, seed=5)
        fp_v = _segment(fp_positions, batch, kv_heads, head_dim, seed=6)
        quant_k = _segment(quant_positions, batch, kv_heads, head_dim, seed=7)
        quant_v = _segment(quant_positions, batch, kv_heads, head_dim, seed=8)
        self._compare(query, (fp_k, fp_v), (quant_k, quant_v), length, causal=False)

    def test_causal_prefill_matches_dense(self):
        batch, kv_heads, head_dim = 2, 1, 4
        length = 6
        query = _random_query(batch, 2, length, head_dim, seed=21)
        fp_positions = [0, 1, 4]
        quant_positions = [2, 3, 5]
        fp_k = _segment(fp_positions, batch, kv_heads, head_dim, seed=9)
        fp_v = _segment(fp_positions, batch, kv_heads, head_dim, seed=10)
        quant_k = _segment(quant_positions, batch, kv_heads, head_dim, seed=11)
        quant_v = _segment(quant_positions, batch, kv_heads, head_dim, seed=12)
        self._compare(query, (fp_k, fp_v), (quant_k, quant_v), length, causal=True)

    def test_gqa_matches_dense(self):
        batch, kv_heads, head_dim = 1, 1, 4
        length = 8
        query = _random_query(batch, 4, 1, head_dim, seed=31)
        fp_k = _segment([0, 3, 6], batch, kv_heads, head_dim, seed=13)
        fp_v = _segment([0, 3, 6], batch, kv_heads, head_dim, seed=14)
        quant_k = _segment([1, 2, 4, 5, 7], batch, kv_heads, head_dim, seed=15)
        quant_v = _segment([1, 2, 4, 5, 7], batch, kv_heads, head_dim, seed=16)
        self._compare(query, (fp_k, fp_v), (quant_k, quant_v), length, causal=False)

    def test_2d_padding_mask_matches_dense(self):
        batch, kv_heads, head_dim = 2, 1, 4
        length = 8
        query = _random_query(batch, 2, 1, head_dim, seed=41)
        fp_k = _segment([0, 2, 5], batch, kv_heads, head_dim, seed=17)
        fp_v = _segment([0, 2, 5], batch, kv_heads, head_dim, seed=18)
        quant_k = _segment([1, 3, 4, 6, 7], batch, kv_heads, head_dim, seed=19)
        quant_v = _segment([1, 3, 4, 6, 7], batch, kv_heads, head_dim, seed=20)
        mask = torch.ones((batch, length), dtype=torch.long)
        mask[1, 6:] = 0  # right padding on the second row
        self._compare(
            query, (fp_k, fp_v), (quant_k, quant_v), length, causal=False, mask=mask
        )

    def test_2d_left_padding_mask_matches_dense(self):
        batch, kv_heads, head_dim = 2, 1, 4
        length = 8
        query = _random_query(batch, 2, 1, head_dim, seed=71)
        fp_k = _segment([0, 3, 6], batch, kv_heads, head_dim, seed=29)
        fp_v = _segment([0, 3, 6], batch, kv_heads, head_dim, seed=30)
        quant_k = _segment([1, 2, 4, 5, 7], batch, kv_heads, head_dim, seed=31)
        quant_v = _segment([1, 2, 4, 5, 7], batch, kv_heads, head_dim, seed=32)
        mask = torch.ones((batch, length), dtype=torch.long)
        mask[1, :2] = 0  # left padding on the second row
        self._compare(
            query, (fp_k, fp_v), (quant_k, quant_v), length, causal=False, mask=mask
        )

    def test_longer_2d_mask_uses_the_last_key_length_entries(self):
        batch, kv_heads, head_dim = 1, 1, 4
        length = 4
        query = _random_query(batch, 2, 1, head_dim, seed=61)
        fp_k = _segment([0, 2], batch, kv_heads, head_dim, seed=25)
        fp_v = _segment([0, 2], batch, kv_heads, head_dim, seed=26)
        quant_k = _segment([1, 3], batch, kv_heads, head_dim, seed=27)
        quant_v = _segment([1, 3], batch, kv_heads, head_dim, seed=28)
        mask = torch.ones((batch, length + 2), dtype=torch.long)
        mask[0, -1] = 0  # padding applies to the logical last key (position 3)
        self._compare(
            query, (fp_k, fp_v), (quant_k, quant_v), length, causal=False, mask=mask
        )

    def test_4d_additive_mask_matches_dense(self):
        batch, kv_heads, head_dim = 1, 1, 4
        length = 5
        query = _random_query(batch, 2, length, head_dim, seed=51)
        fp_k = _segment([0, 2, 4], batch, kv_heads, head_dim, seed=21)
        fp_v = _segment([0, 2, 4], batch, kv_heads, head_dim, seed=22)
        quant_k = _segment([1, 3], batch, kv_heads, head_dim, seed=23)
        quant_v = _segment([1, 3], batch, kv_heads, head_dim, seed=24)
        additive = torch.full(
            (batch, 1, length, length), torch.finfo(torch.float32).min
        )
        for row in range(length):
            additive[:, :, row, : row + 1] = 0.0
        self._compare(
            query,
            (fp_k, fp_v),
            (quant_k, quant_v),
            length,
            causal=True,
            mask=additive,
        )


class EdgeCaseTest(unittest.TestCase):
    def test_empty_segments_return_zero_output(self):
        query = torch.randn((1, 2, 1, 4))
        empty_k = _segment([], 1, 1, 4)
        empty_v = _segment([], 1, 1, 4)
        output, probs = segmented_attention(
            query,
            empty_k,
            empty_v,
            empty_k,
            empty_v,
            return_probabilities=True,
            key_length=3,
        )
        self.assertTrue(torch.equal(output, torch.zeros_like(output)))
        self.assertTrue(torch.equal(probs, torch.zeros_like(probs)))

    def test_invalid_mask_rank_is_rejected(self):
        query = torch.randn((1, 1, 1, 4))
        segment = _segment([0], 1, 1, 4)
        with self.assertRaises(ValueError):
            segmented_attention(
                query,
                segment,
                segment,
                _segment([], 1, 1, 4),
                _segment([], 1, 1, 4),
                attention_mask=torch.ones((1, 1, 1)),
            )

    def test_causal_requires_query_positions(self):
        query = torch.randn((1, 1, 1, 4))
        segment = _segment([0], 1, 1, 4)
        with self.assertRaises(ValueError):
            segmented_attention(
                query,
                segment,
                segment,
                _segment([], 1, 1, 4),
                _segment([], 1, 1, 4),
                causal=True,
            )

    def test_segment_to_dense_rejects_out_of_range(self):
        segment = _segment([5], 1, 1, 4)
        with self.assertRaises(ValueError):
            segment_to_dense(segment, length=5)


if __name__ == "__main__":
    unittest.main()
