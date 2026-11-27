# coding=utf-8
"""Unit tests for kivi_sink.fake_quant (M2).

The pure-torch reference below is written with explicit Python loops over the
quantisation groups, independently of the vectorised implementation, so axis
mistakes (K groups along tokens, V groups along head_dim) surface here.  When
Triton is available the test additionally compares against the real
``quant/new_pack.py`` pack/unpack path.
"""

import unittest

import torch

from kivi_sink.attention_stats import repeat_kv
from kivi_sink.fake_quant import (
    apply_k_protection,
    apply_v_protection,
    fake_quantize_k,
    fake_quantize_v,
    kivi_reconstruction_error,
)

try:  # Triton is only installed on the GPU machines.
    import triton  # noqa: F401

    from quant.new_pack import (
        quant_and_pack_kcache,
        quant_and_pack_vcache,
        triton_quantize_and_pack_along_last_dim,
        unpack_and_dequant_kcache,
        unpack_and_dequant_vcache,
    )

    HAS_TRITON = True
except Exception:  # pragma: no cover - depends on the host
    HAS_TRITON = False

try:  # The fused GEMV extension needs a CUDA build of quant/.
    from quant.matmul import cuda_bmm_fA_qB_outer

    HAS_GEMV = torch.cuda.is_available()
except Exception:  # pragma: no cover - depends on the host
    HAS_GEMV = False


def _reference_k(key, group_size, bits):
    """Explicit per-channel (group along tokens) loop reference."""
    batch, heads, seq_len, head_dim = key.shape
    max_int = 2 ** bits - 1
    output = torch.empty_like(key)
    for b in range(batch):
        for h in range(heads):
            for d in range(head_dim):
                for start in range(0, seq_len, group_size):
                    group = key[b, h, start:start + group_size, d]
                    mn = group.min()
                    mx = group.max()
                    scale = (mx - mn) / max_int
                    code = ((group - mn) / scale).clamp(0, max_int).round()
                    output[b, h, start:start + group_size, d] = (
                        code.to(torch.float16) * scale + mn
                    )
    return output


def _reference_v(value, group_size, bits):
    """Explicit per-token (group along head_dim) loop reference."""
    batch, heads, seq_len, head_dim = value.shape
    max_int = 2 ** bits - 1
    output = torch.empty_like(value)
    for b in range(batch):
        for h in range(heads):
            for t in range(seq_len):
                for start in range(0, head_dim, group_size):
                    group = value[b, h, t, start:start + group_size]
                    mn = group.min()
                    mx = group.max()
                    scale = (mx - mn) / max_int
                    code = ((group - mn) / scale).clamp(0, max_int).round()
                    output[b, h, t, start:start + group_size] = (
                        code.to(torch.float16) * scale + mn
                    )
    return output


class FakeQuantReferenceTest(unittest.TestCase):
    def test_k_matches_explicit_reference(self):
        torch.manual_seed(0)
        key = torch.randn(2, 3, 16, 8, dtype=torch.float16)
        for bits in (2, 4, 8):
            with self.subTest(bits=bits):
                actual = fake_quantize_k(key, 8, bits)
                expected = _reference_k(key, 8, bits)
                self.assertTrue(torch.equal(actual, expected))

    def test_v_matches_explicit_reference(self):
        torch.manual_seed(1)
        value = torch.randn(2, 3, 7, 16, dtype=torch.float16)
        for bits in (2, 4, 8):
            with self.subTest(bits=bits):
                actual = fake_quantize_v(value, 8, bits)
                expected = _reference_v(value, 8, bits)
                self.assertTrue(torch.equal(actual, expected))

    @unittest.skipUnless(HAS_TRITON, "quant/new_pack.py needs Triton")
    def test_k_matches_kivi_pack_unpack(self):
        torch.manual_seed(2)
        key = torch.randn(2, 3, 32, 8, dtype=torch.float16)
        for bits in (2, 4, 8):
            with self.subTest(bits=bits):
                code, scale, mn = quant_and_pack_kcache(key, 8, bits)
                expected = unpack_and_dequant_kcache(code, scale, mn, 8, bits)
                self.assertTrue(
                    torch.allclose(fake_quantize_k(key, 8, bits), expected)
                )

    @unittest.skipUnless(HAS_TRITON, "quant/new_pack.py needs Triton")
    def test_v_matches_kivi_pack_unpack(self):
        torch.manual_seed(3)
        value = torch.randn(2, 3, 7, 32, dtype=torch.float16)
        for bits in (2, 4, 8):
            with self.subTest(bits=bits):
                code, scale, mn = quant_and_pack_vcache(value, 8, bits)
                expected = unpack_and_dequant_vcache(code, scale, mn, 8, bits)
                self.assertTrue(
                    torch.allclose(fake_quantize_v(value, 8, bits), expected)
                )


class FusedGemvConsistencyTest(unittest.TestCase):
    @unittest.skipUnless(
        HAS_TRITON and HAS_GEMV, "needs Triton + a CUDA build of quant/"
    )
    def test_attention_scores_match_fake_quant_matmul(self):
        """The real fused QK^T kernel vs fake-quant cache + matmul."""
        device = torch.device("cuda")
        batch, query_heads, kv_heads, head_dim = 1, 4, 2, 128
        key_len, query_len, group_size = 128, 8, 32
        torch.manual_seed(0)
        for bits in (2, 4):
            with self.subTest(bits=bits):
                query = torch.randn(
                    batch, query_heads, query_len, head_dim,
                    device=device, dtype=torch.float16,
                )
                key = torch.randn(
                    batch, kv_heads, key_len, head_dim,
                    device=device, dtype=torch.float16,
                )
                code, scale, mn = triton_quantize_and_pack_along_last_dim(
                    key.transpose(2, 3).contiguous(), group_size, bits
                )
                fused = cuda_bmm_fA_qB_outer(
                    group_size, query, code, scale, mn, bits
                )
                dequantized = fake_quantize_k(key, group_size, bits)
                reference = torch.matmul(
                    query.float(),
                    repeat_kv(
                        dequantized, query_heads // kv_heads
                    ).transpose(2, 3).float(),
                )
                relative = (
                    (fused.float() - reference).norm() / reference.norm()
                )
                self.assertLess(float(relative), 5e-2)


class ProtectionTest(unittest.TestCase):
    def test_k_protection_is_scale_preserving(self):
        torch.manual_seed(4)
        key = torch.randn(2, 2, 16, 4, dtype=torch.float16)
        dequantized = fake_quantize_k(key, 8, 2)
        indices = torch.tensor([[0, 3, 10], [1, 2, 15]])
        protected = apply_k_protection(dequantized, key, indices)
        # Protected rows are exactly the originals.
        for b in range(2):
            self.assertTrue(
                torch.equal(protected[b, :, indices[b], :], key[b, :, indices[b], :])
            )
        # Everything else is untouched.
        mask = torch.ones_like(key, dtype=torch.bool)
        for b in range(2):
            mask[b, :, indices[b], :] = False
        self.assertTrue(torch.equal(protected[mask], dequantized[mask]))

    def test_v_protection_matches_k_layout(self):
        value = torch.randn(2, 2, 8, 16, dtype=torch.float16)
        dequantized = fake_quantize_v(value, 8, 2)
        indices = torch.tensor([[0, 5], [7, 3]])
        protected = apply_v_protection(dequantized, value, indices)
        for b in range(2):
            self.assertTrue(
                torch.equal(protected[b, :, indices[b], :], value[b, :, indices[b], :])
            )

    def test_mask_skips_padding(self):
        value = torch.randn(1, 1, 4, 8, dtype=torch.float16)
        dequantized = fake_quantize_v(value, 8, 2)
        indices = torch.tensor([[1, 2]])
        mask = torch.tensor([[True, False]])
        protected = apply_v_protection(dequantized, value, indices, mask)
        self.assertTrue(torch.equal(protected[:, :, 1], value[:, :, 1]))
        self.assertTrue(torch.equal(protected[:, :, 2], dequantized[:, :, 2]))

    def test_invalid_indices(self):
        value = torch.randn(1, 1, 4, 8)
        with self.assertRaises(ValueError):
            apply_v_protection(value, value, torch.tensor([[9]]))
        with self.assertRaises(ValueError):
            apply_v_protection(value, value, torch.tensor([[0, 1]]).expand(2, -1))

    def test_does_not_mutate_inputs(self):
        key = torch.randn(1, 1, 8, 4, dtype=torch.float16)
        value = torch.randn(1, 1, 8, 8, dtype=torch.float16)
        key_before, value_before = key.clone(), value.clone()
        dequantized = fake_quantize_k(key, 8, 2)
        fake_quantize_v(value, 8, 2)
        apply_k_protection(dequantized, key, torch.tensor([[0]]))
        self.assertTrue(torch.equal(key, key_before))
        self.assertTrue(torch.equal(value, value_before))


class ReconstructionErrorTest(unittest.TestCase):
    def test_all_protected_has_zero_error(self):
        key = torch.randn(2, 2, 8, 8, dtype=torch.float16)
        value = torch.randn(2, 2, 8, 8, dtype=torch.float16)
        indices = torch.arange(8).unsqueeze(0).expand(2, -1)
        result = kivi_reconstruction_error(
            key, value, 8, 2, 2, indices=indices
        )
        self.assertTrue(
            torch.allclose(result["e_total"], torch.zeros(2), atol=1e-6)
        )

    def test_error_is_positive_without_protection(self):
        torch.manual_seed(5)
        key = torch.randn(1, 2, 16, 8, dtype=torch.float16)
        value = torch.randn(1, 2, 16, 8, dtype=torch.float16)
        result = kivi_reconstruction_error(key, value, 8, 2, 2)
        self.assertGreater(float(result["e_k"]), 0.0)
        self.assertGreater(float(result["e_v"]), 0.0)
        self.assertAlmostEqual(
            float(result["e_total"]), float(result["e_k"] + result["e_v"])
        )


class ValidationTest(unittest.TestCase):
    def test_invalid_grouping_and_bits(self):
        key = torch.randn(1, 1, 8, 4)
        value = torch.randn(1, 1, 8, 4)
        with self.assertRaises(ValueError):
            fake_quantize_k(key, 8, 3)
        with self.assertRaises(ValueError):
            fake_quantize_k(key, 7, 2)
        with self.assertRaises(ValueError):
            fake_quantize_v(value, 7, 2)
        with self.assertRaises(ValueError):
            fake_quantize_k(key.unsqueeze(0), 8, 2)


if __name__ == "__main__":
    unittest.main()
