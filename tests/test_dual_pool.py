# coding=utf-8
"""CPU tests for the M5 logical dual-pool cache."""

import copy
import unittest

import torch

from kivi_sink.dual_pool_cache import (
    DualPoolCache,
    DynamicOverlay,
    dynamic_overlay_from_tracker,
)
from kivi_sink.fake_quant import fake_quantize_k, fake_quantize_v
from kivi_sink.memory_accounting import actual_tensor_bytes, dual_pool_memory
from kivi_sink.prototype import (
    LayerOptions,
    _prefill_cache,
    _read_cache,
    fake_quant_attention_forward,
)
from kivi_sink.selection import TokenSelection
from kivi_sink.segmented_attention import segment_to_dense
from tests.test_prototype import _StubAttention


def _selection(positions, batch=1):
    indices = torch.tensor(positions, dtype=torch.long).expand(batch, -1).clone()
    mask = torch.ones_like(indices, dtype=torch.bool)
    return TokenSelection(indices=indices, mask=mask, force_prefix=0)


def _tensors(seq_len=20, batch=1, attention=None, seed=0):
    attention = attention or _StubAttention()
    generator = torch.Generator().manual_seed(seed)
    key = torch.randn(
        (batch, attention.num_key_value_heads, seq_len, attention.head_dim),
        generator=generator,
    )
    value = torch.randn(
        (batch, attention.num_key_value_heads, seq_len, attention.head_dim),
        generator=generator,
    )
    return key, value, attention


def _collect_positions(segment):
    """Set of valid absolute positions per row from one Segment."""
    rows = []
    for row in range(segment.values.shape[0]):
        valid = segment.mask[row]
        rows.append(set(segment.positions[row][valid].tolist()))
    return rows


class PrefillGeometryTest(unittest.TestCase):
    def test_schedule_and_partition(self):
        key, value, attention = _tensors()
        selection = _selection([0, 1, 5, 12, 17])
        cache = DualPoolCache.from_prefill(
            key,
            value,
            selection,
            group_size=attention.group_size,
            k_bits=attention.k_bits,
            v_bits=attention.v_bits,
            residual_length=attention.residual_length,
        )
        self.assertEqual(cache.length, 20)
        self.assertEqual(cache.quant_len_k, 16)  # 20 - 20 % 8
        self.assertEqual(cache.quant_len_v, 12)  # 20 - 8
        self.assertEqual(cache.k_recent.shape[2], 4)
        self.assertEqual(cache.v_recent.shape[2], 8)

        k_layouts, v_layouts = cache.layouts()
        self.assertEqual(k_layouts[0].protected_quant.tolist(), [0, 1, 5, 12])
        self.assertEqual(k_layouts[0].protected_recent.tolist(), [17])
        self.assertEqual(v_layouts[0].protected_quant.tolist(), [0, 1, 5])
        self.assertEqual(v_layouts[0].protected_recent.tolist(), [12, 17])
        k_layouts[0].validate()
        v_layouts[0].validate()
        joint = cache.attention_layouts()[0]
        joint.validate()
        self.assertEqual(joint.quant_len, 12)
        self.assertEqual(joint.protected_quant.tolist(), [0, 1, 5])
        cache.validate()

        segments = cache.segments()
        joint_fp = {0, 1, 5} | set(range(12, 20))
        joint_quant = set(range(12)) - {0, 1, 5}
        self.assertEqual(_collect_positions(segments.k_fp)[0], joint_fp)
        self.assertEqual(_collect_positions(segments.k_quant)[0], joint_quant)
        self.assertEqual(_collect_positions(segments.v_fp)[0], joint_fp)
        self.assertEqual(_collect_positions(segments.v_quant)[0], joint_quant)
        # The union of the FP and quant segments is exactly [0, length).
        for row_fp, row_quant in zip(
            (_collect_positions(segments.k_fp)[0], _collect_positions(segments.v_fp)[0]),
            (_collect_positions(segments.k_quant)[0], _collect_positions(segments.v_quant)[0]),
        ):
            self.assertFalse(row_fp & row_quant)
            self.assertEqual(row_fp | row_quant, set(range(20)))

    def test_batch_rows_keep_independent_partitions(self):
        key, value, attention = _tensors(seq_len=20, batch=2)
        indices = torch.tensor([[0, 1, 5], [2, 7, 9]], dtype=torch.long)
        mask = torch.tensor(
            [[True, True, True], [True, False, False]], dtype=torch.bool
        )
        selection = TokenSelection(indices=indices, mask=mask, force_prefix=0)
        cache = DualPoolCache.from_prefill(
            key,
            value,
            selection,
            group_size=attention.group_size,
            k_bits=attention.k_bits,
            v_bits=attention.v_bits,
            residual_length=attention.residual_length,
        )
        self.assertEqual(cache.static_positions[0], [0, 1, 5])
        self.assertEqual(cache.static_positions[1], [2])
        cache.validate()
        segments = cache.segments()
        fp_rows = _collect_positions(segments.k_fp)
        quant_rows = _collect_positions(segments.k_quant)
        v_fp_rows = _collect_positions(segments.v_fp)
        v_quant_rows = _collect_positions(segments.v_quant)
        for row in range(2):
            self.assertEqual(fp_rows[row] | quant_rows[row], set(range(20)))
            self.assertEqual(v_fp_rows[row] | v_quant_rows[row], set(range(20)))
            self.assertFalse(fp_rows[row] & quant_rows[row])
            self.assertEqual(fp_rows[row], v_fp_rows[row])
            self.assertEqual(quant_rows[row], v_quant_rows[row])
        # Row 1 protects fewer tokens, so its quantised pool is larger.
        self.assertGreater(len(quant_rows[1]), len(quant_rows[0]))
        # The padding mask is reflected in the batched segment shapes.
        self.assertEqual(segments.k_fp.values.shape[2], len(fp_rows[0]))

    def test_quantised_codes_match_fake_quant_reference(self):
        key, value, attention = _tensors()
        selection = _selection([0, 1, 5, 12, 17])
        cache = DualPoolCache.from_prefill(
            key,
            value,
            selection,
            group_size=attention.group_size,
            k_bits=attention.k_bits,
            v_bits=attention.v_bits,
            residual_length=attention.residual_length,
        )
        expected_k = fake_quantize_k(
            key[:, :, : cache.quant_len_k], attention.group_size, attention.k_bits
        )
        expected_v = fake_quantize_v(
            value[:, :, : cache.quant_len_v], attention.group_size, attention.v_bits
        )
        for row, quant_row in enumerate(cache.k_rows):
            values = quant_row.dequantize()
            positions = quant_row.positions
            self.assertTrue(
                torch.equal(values, expected_k[row][:, positions, :])
            )
        for row, quant_row in enumerate(cache.v_rows):
            values = quant_row.dequantize()
            positions = quant_row.positions
            self.assertTrue(
                torch.equal(values, expected_v[row][:, positions, :])
            )

    def test_segments_reconstruct_the_dense_read(self):
        key, value, attention = _tensors()
        selection = _selection([0, 1, 5, 12, 17])
        cache = DualPoolCache.from_prefill(
            key,
            value,
            selection,
            group_size=attention.group_size,
            k_bits=attention.k_bits,
            v_bits=attention.v_bits,
            residual_length=attention.residual_length,
        )
        dense = _prefill_cache(attention, key, value, selection)
        dense_k = _read_cache(dense[0], dense[1], dense[4], dense[6], dense[7])
        dense_v = _read_cache(dense[2], dense[3], dense[5], dense[6], dense[7])

        segments = cache.segments()
        rebuilt_k = segment_to_dense(segments.k_fp, cache.length) + segment_to_dense(
            segments.k_quant, cache.length
        )
        rebuilt_v = segment_to_dense(segments.v_fp, cache.length) + segment_to_dense(
            segments.v_quant, cache.length
        )
        self.assertTrue(torch.allclose(rebuilt_k, dense_k, atol=0, rtol=0))
        self.assertTrue(torch.allclose(rebuilt_v, dense_v, atol=0, rtol=0))


class DecodeScheduleTest(unittest.TestCase):
    def _cache(self, seq_len=20):
        key, value, attention = _tensors(seq_len=seq_len)
        selection = _selection([0, 1, 5, 12, 17])
        return DualPoolCache.from_prefill(
            key,
            value,
            selection,
            group_size=attention.group_size,
            k_bits=attention.k_bits,
            v_bits=attention.v_bits,
            residual_length=attention.residual_length,
        ), attention

    def _step(self, cache, attention, position, seed):
        generator = torch.Generator().manual_seed(seed)
        key = torch.randn(
            (
                1,
                attention.num_key_value_heads,
                1,
                attention.head_dim,
            ),
            generator=generator,
        )
        value = torch.randn(key.shape, generator=generator)
        cache.append(key, value)
        cache.finalize_step()
        self.assertEqual(cache.length, position + 1)

    def test_k_quantises_a_full_block(self):
        cache, attention = self._cache()
        # K recent starts with 4 tokens; 4 more steps fill the block.
        for step in range(4):
            self._step(cache, attention, 20 + step, seed=step)
        self.assertEqual(cache.quant_len_k, 24)
        self.assertIsNone(cache.k_recent)
        cache.validate()

    def test_v_slides_one_token_per_step(self):
        cache, attention = self._cache()
        for step in range(5):
            self._step(cache, attention, 20 + step, seed=step)
        self.assertEqual(cache.quant_len_v, 17)
        self.assertEqual(cache.v_recent.shape[2], 8)
        cache.validate()

    def test_protected_token_moves_from_recent_to_fp_pool(self):
        key, value, attention = _tensors(seq_len=20)
        selection = _selection([12, 13, 14, 15, 16])
        cache = DualPoolCache.from_prefill(
            key,
            value,
            selection,
            group_size=attention.group_size,
            k_bits=attention.k_bits,
            v_bits=attention.v_bits,
            residual_length=attention.residual_length,
        )
        self.assertEqual(cache.k_fp[0].positions.tolist(), [12, 13, 14, 15])
        self.assertEqual(cache.v_fp[0].positions.tolist(), [])
        for step in range(10):
            self._step(cache, attention, 20 + step, seed=step)
            cache.validate()
        # Position 16 entered the quantised region and is now FP-protected.
        self.assertIn(16, cache.k_fp[0].positions.tolist())
        self.assertEqual(cache.v_fp[0].positions.tolist(), [12, 13, 14, 15, 16])

    def test_tampered_positions_are_rejected(self):
        cache, _ = self._cache()
        cache.k_rows[0].positions = cache.k_rows[0].positions[:-1]
        with self.assertRaises(AssertionError):
            cache.validate()

        cache, _ = self._cache()
        cache.k_fp[0].positions = torch.cat(
            [cache.k_fp[0].positions, cache.k_fp[0].positions[:1]]
        )
        with self.assertRaises(AssertionError):
            cache.validate()


class DualPoolOverlayTest(unittest.TestCase):
    def test_dynamic_overlay_replaces_quant_codes(self):
        key, value, attention = _tensors(seq_len=16)
        selection = _selection([0])
        cache = DualPoolCache.from_prefill(
            key,
            value,
            selection,
            group_size=attention.group_size,
            k_bits=attention.k_bits,
            v_bits=attention.v_bits,
            residual_length=attention.residual_length,
        )
        # Pretend positions 2 and 4 were kept by an M4 tracker.
        positions = torch.tensor([[2, 4]])
        mask = torch.ones_like(positions, dtype=torch.bool)
        overlay_key = torch.full(
            (1, attention.num_key_value_heads, 2, attention.head_dim), 9.0
        )
        overlay_value = torch.full_like(overlay_key, 7.0)
        overlay = DynamicOverlay(
            positions=positions, mask=mask, key=overlay_key, value=overlay_value
        )
        segments = cache.segments(overlay)
        k_fp = _collect_positions(segments.k_fp)[0]
        k_quant = _collect_positions(segments.k_quant)[0]
        self.assertIn(2, k_fp)
        self.assertIn(4, k_fp)
        self.assertNotIn(2, k_quant)
        self.assertNotIn(4, k_quant)
        # The overlay values win over the dequantised codes.
        dense_fp = segment_to_dense(segments.k_fp, cache.length)
        self.assertTrue(torch.all(dense_fp[:, :, 2, :] == 9.0))
        self.assertTrue(torch.all(dense_fp[:, :, 4, :] == 9.0))
        cache.validate(overlay)

        # An evicted dynamic slot falls back to the low-bit code.
        empty_overlay = DynamicOverlay(
            positions=torch.full_like(positions, -1),
            mask=torch.zeros_like(mask),
            key=overlay_key,
            value=overlay_value,
        )
        fallback = cache.segments(empty_overlay)
        fallback_quant = _collect_positions(fallback.k_quant)[0]
        self.assertIn(2, fallback_quant)
        self.assertIn(4, fallback_quant)
        expected = cache.k_rows[0].dequantize()
        index_2 = cache.k_rows[0].positions.tolist().index(2)
        dense_quant = segment_to_dense(fallback.k_quant, cache.length)
        self.assertTrue(
            torch.equal(
                dense_quant[:, :, 2, :],
                expected[:, index_2, :].unsqueeze(0),
            )
        )
        cache.validate(empty_overlay)


class PrototypeEquivalenceTest(unittest.TestCase):
    def _attentions(self, options_kwargs):
        base = _StubAttention()
        dense = copy.deepcopy(base)
        dual = copy.deepcopy(base)
        dense.m2_options = LayerOptions(dual_pool=False, **options_kwargs)
        dual.m2_options = LayerOptions(dual_pool=True, **options_kwargs)
        return dense, dual

    def _run(self, dense, dual, seq_len=20, steps=12):
        generator = torch.Generator().manual_seed(123)
        hidden = torch.randn((1, seq_len, dense.hidden_size), generator=generator)
        position_ids = torch.arange(seq_len).unsqueeze(0)
        with torch.no_grad():
            dense_out, _, dense_cache = fake_quant_attention_forward(
                dense, hidden, position_ids=position_ids, use_cache=True
            )
            dual_out, _, dual_cache = fake_quant_attention_forward(
                dual, hidden, position_ids=position_ids, use_cache=True
            )
        self.assertTrue(torch.equal(dense_out, dual_out))
        if dense_cache[6] is None:
            self.assertIsNone(dual_cache[6])
        else:
            self.assertTrue(torch.equal(dense_cache[6], dual_cache[6]))
        self.assertIsNotNone(dual.m5_cache)
        dual.m5_cache.validate()

        for step in range(steps):
            hidden = torch.randn(
                (1, 1, dense.hidden_size), generator=generator
            )
            position_ids = torch.full((1, 1), dual_cache[-1], dtype=torch.long)
            with torch.no_grad():
                dense_out, _, dense_cache = fake_quant_attention_forward(
                    dense,
                    hidden,
                    position_ids=position_ids,
                    past_key_value=dense_cache,
                    use_cache=True,
                )
                dual_out, _, dual_cache = fake_quant_attention_forward(
                    dual,
                    hidden,
                    position_ids=position_ids,
                    past_key_value=dual_cache,
                    use_cache=True,
                )
            self.assertEqual(dense_cache[-1], dual_cache[-1])
            self.assertTrue(
                torch.allclose(dense_out, dual_out, atol=1e-5, rtol=1e-4),
                msg=f"decode step {step} diverged",
            )
            dual.m5_cache.validate()
        return dense, dual

    def test_static_protection_matches_dense(self):
        dense, dual = self._attentions(
            dict(budget=5, force_prefix=0, mode="attention")
        )
        self._run(dense, dual)

    def test_protected_token_in_recent_window_matches_dense(self):
        dense, dual = self._attentions(
            dict(budget=5, force_prefix=0, mode="fixed_window", offset=12)
        )
        self._run(dense, dual, steps=16)

    def test_dynamic_slots_match_dense(self):
        dense, dual = self._attentions(
            dict(
                budget=0,
                force_prefix=0,
                mode="attention",
                decode_policy="threshold",
                decode_slots=2,
                decode_obs_window=2,
                decode_threshold=0.0,
            )
        )
        dense, dual = self._run(dense, dual, steps=8)
        overlay = dynamic_overlay_from_tracker(dual.m4_tracker)
        if overlay is not None:
            dual.m5_cache.validate(overlay)

    def test_decode_values_reconstruct_the_dense_read_exactly(self):
        dense, dual = self._attentions(
            dict(budget=5, force_prefix=0, mode="attention")
        )
        generator = torch.Generator().manual_seed(321)
        hidden = torch.randn((1, 20, dense.hidden_size), generator=generator)
        position_ids = torch.arange(20).unsqueeze(0)
        with torch.no_grad():
            _, _, dense_cache = fake_quant_attention_forward(
                dense, hidden, position_ids=position_ids, use_cache=True
            )
            _, _, dual_cache = fake_quant_attention_forward(
                dual, hidden, position_ids=position_ids, use_cache=True
            )
        for step in range(12):
            hidden = torch.randn(
                (1, 1, dense.hidden_size), generator=generator
            )
            position_ids = torch.full((1, 1), dual_cache[-1], dtype=torch.long)
            with torch.no_grad():
                _, _, dense_cache = fake_quant_attention_forward(
                    dense,
                    hidden,
                    position_ids=position_ids,
                    past_key_value=dense_cache,
                    use_cache=True,
                )
                _, _, dual_cache = fake_quant_attention_forward(
                    dual,
                    hidden,
                    position_ids=position_ids,
                    past_key_value=dual_cache,
                    use_cache=True,
                )
            key_quant, key_full, value_quant, value_full = dense_cache[:4]
            key_prot, value_prot, indices, mask = dense_cache[4:8]
            dense_k = _read_cache(key_quant, key_full, key_prot, indices, mask)
            dense_v = _read_cache(value_quant, value_full, value_prot, indices, mask)
            segments = dual.m5_cache.segments()
            rebuilt_k = segment_to_dense(
                segments.k_fp, dual_cache[-1]
            ) + segment_to_dense(segments.k_quant, dual_cache[-1])
            rebuilt_v = segment_to_dense(
                segments.v_fp, dual_cache[-1]
            ) + segment_to_dense(segments.v_quant, dual_cache[-1])
            self.assertTrue(
                torch.equal(rebuilt_k, dense_k),
                msg=f"K mismatch at decode step {step}",
            )
            self.assertTrue(
                torch.equal(rebuilt_v, dense_v),
                msg=f"V mismatch at decode step {step}",
            )

    def test_without_dual_pool_no_cache_is_built(self):
        attention = _StubAttention()
        attention.m2_options = LayerOptions(budget=5)
        hidden = torch.randn((1, 12, attention.hidden_size))
        position_ids = torch.arange(12).unsqueeze(0)
        with torch.no_grad():
            fake_quant_attention_forward(
                attention, hidden, position_ids=position_ids, use_cache=True
            )
        self.assertIsNone(attention.m5_cache)


class MemoryAccountingTest(unittest.TestCase):
    def test_report_matches_actual_tensor_bytes(self):
        key, value, attention = _tensors(seq_len=20)
        selection = _selection([0, 1, 5, 12, 17])
        cache = DualPoolCache.from_prefill(
            key,
            value,
            selection,
            group_size=attention.group_size,
            k_bits=attention.k_bits,
            v_bits=attention.v_bits,
            residual_length=attention.residual_length,
        )
        report = dual_pool_memory(cache)
        self.assertEqual(report["tensor_bytes"], actual_tensor_bytes(cache))
        self.assertGreaterEqual(report["total_bytes"], report["tensor_bytes"])
        self.assertEqual(
            report["quant_payload_bits"],
            sum(row.codes.numel() for row in cache.k_rows) * cache.k_bits
            + sum(row.codes.numel() for row in cache.v_rows) * cache.v_bits,
        )
        self.assertGreater(report["effective_bits_per_token"], 0.0)
        self.assertLess(
            report["stored_quant_bits_per_token"], report["fp16_bits_per_token"]
        )

    def test_report_tracks_decode_growth(self):
        key, value, attention = _tensors(seq_len=20)
        selection = _selection([0])
        cache = DualPoolCache.from_prefill(
            key,
            value,
            selection,
            group_size=attention.group_size,
            k_bits=attention.k_bits,
            v_bits=attention.v_bits,
            residual_length=attention.residual_length,
        )
        before = dual_pool_memory(cache)["quant_payload_bits"]
        generator = torch.Generator().manual_seed(5)
        for _ in range(8):
            key = torch.randn(
                (1, attention.num_key_value_heads, 1, attention.head_dim),
                generator=generator,
            )
            value = torch.randn(key.shape, generator=generator)
            cache.append(key, value)
            cache.finalize_step()
        after = dual_pool_memory(cache)["quant_payload_bits"]
        self.assertGreater(after, before)


if __name__ == "__main__":
    unittest.main()
