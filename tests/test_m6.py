# coding=utf-8
"""CPU tests for M6 profiling, fused segmented kernel view and benchmark report."""

import copy
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import torch

from kivi_sink.bench.m6 import (
    ALL_SECTIONS,
    build_summary,
    hotspot_from_profile,
    profile_breakdown,
    render_markdown,
    write_summary_csv,
    write_summary_json,
)
from kivi_sink.dual_pool_cache import DualPoolCache
from kivi_sink.kernel_attention import (
    _mask_is_trivial,
    build_kernel_view,
    cache_state_signature,
    cache_state_structure,
    collect_cache_signatures,
    fused_decode_attention,
    fused_decode_step,
    signature_digest,
)
from kivi_sink.profiling import (
    SectionProfiler,
    collect_profile,
    disable_profiling,
    enable_profiling,
    merge_profiles,
)
from kivi_sink.prototype import (
    LayerOptions,
    fake_quant_attention_forward,
)
from kivi_sink.selection import TokenSelection
from tests.test_prototype import _StubAttention

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "m6_profile", REPO_ROOT / "scripts" / "m6_profile.py"
)
m6_runner = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = m6_runner
_spec.loader.exec_module(m6_runner)


def _selection(positions, batch=1):
    indices = torch.tensor(positions, dtype=torch.long).expand(batch, -1).clone()
    mask = torch.ones_like(indices, dtype=torch.bool)
    return TokenSelection(indices=indices, mask=mask, force_prefix=0)


def _cache(attention=None, seq_len=20, batch=1, protected=(0, 1, 5, 12, 17), seed=0):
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
    cache = DualPoolCache.from_prefill(
        key,
        value,
        _selection(protected, batch=batch),
        group_size=attention.group_size,
        k_bits=attention.k_bits,
        v_bits=attention.v_bits,
        residual_length=attention.residual_length,
    )
    return cache, attention, generator


def _run_prototype(attention, hidden, position_ids, past=None):
    with torch.no_grad():
        return fake_quant_attention_forward(
            attention,
            hidden,
            position_ids=position_ids,
            past_key_value=past,
            use_cache=True,
        )


class ProfilingTest(unittest.TestCase):
    def test_sections_fractions_and_merge(self):
        profiler = SectionProfiler(sync_cuda=False)
        profiler.begin_forward("decode", tokens=2)
        with profiler.section("attention"):
            time_waster = sum(range(1000))
        with profiler.section("quantize_dequantize"):
            sum(range(500))
        profiler.end_forward()
        profiler.count_step("decode", tokens=2)
        snapshot = profiler.snapshot()
        decode = snapshot["phases"]["decode"]
        self.assertEqual(set(decode["sections_seconds"]), set(ALL_SECTIONS))
        self.assertGreater(decode["forward_seconds"], 0.0)
        self.assertGreater(decode["sections_seconds"]["attention"], 0.0)
        self.assertGreaterEqual(decode["sections_seconds"]["python_overhead"], 0.0)
        self.assertEqual(decode["steps"], 1)
        self.assertEqual(decode["step_tokens"], 2)
        self.assertAlmostEqual(
            sum(decode["fractions"].values()), 1.0, places=6
        )

        other = SectionProfiler(sync_cuda=False)
        other.begin_forward("decode", tokens=3)
        with other.section("attention"):
            sum(range(2000))
        other.end_forward()
        other.count_step("decode", tokens=3)
        merged = merge_profiles([snapshot, other.snapshot()])
        self.assertEqual(merged["phases"]["decode"]["steps"], 2)
        self.assertEqual(merged["phases"]["decode"]["step_tokens"], 5)
        self.assertGreaterEqual(
            merged["phases"]["decode"]["sections_seconds"]["attention"],
            decode["sections_seconds"]["attention"],
        )

    def test_section_outside_forward_raises(self):
        profiler = SectionProfiler(sync_cuda=False)
        with self.assertRaises(RuntimeError):
            with profiler.section("attention"):
                pass

    def test_enable_collect_and_disable(self):
        attention = _StubAttention()
        attention.m2_options = LayerOptions(
            budget=5, force_prefix=1, mode="attention", dual_pool=True,
            decode_kernel="torch",
        )
        wrapper = SimpleNamespace(
            model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attention)])
        )
        profiler = enable_profiling(wrapper, sync_cuda=False)
        hidden = torch.randn(1, 20, attention.hidden_size)
        position_ids = torch.arange(20).unsqueeze(0)
        output, _, cache = _run_prototype(attention, hidden, position_ids)
        self.assertEqual(collect_profile(wrapper)["phases"]["prefill"]["forward_calls"], 1)
        profiler.reset()
        for step in range(4):
            profiler.count_step("decode", tokens=1)
            hidden = torch.randn(1, 1, attention.hidden_size)
            position = torch.full((1, 1), int(cache[-1]), dtype=torch.long)
            output, _, cache = _run_prototype(
                attention, hidden, position, past=cache
            )
        snapshot = collect_profile(wrapper)
        decode = snapshot["phases"]["decode"]
        self.assertEqual(decode["steps"], 4)
        self.assertGreater(decode["forward_seconds"], 0.0)
        self.assertEqual(decode["forward_calls"], 4)
        self.assertGreaterEqual(decode["sections_seconds"]["attention"], 0.0)
        self.assertGreaterEqual(decode["sections_seconds"]["index_maintenance"], 0.0)
        disable_profiling(wrapper)
        self.assertEqual(collect_profile(wrapper)["phases"], {})


class KernelViewTest(unittest.TestCase):
    def test_view_partitions_and_values(self):
        cache, _, _ = _cache()
        view = build_kernel_view(cache, 0, validate=True)
        fp_positions = view.fp_positions.tolist()
        quant_positions = view.quant_positions.tolist()
        self.assertFalse(set(fp_positions) & set(quant_positions))
        self.assertEqual(sorted(fp_positions + quant_positions), list(range(cache.length)))
        # Compare the compact view against the dense logical side read.
        for side, values in (("k", view.fp_k), ("v", view.fp_v)):
            dense, _ = cache._side_read(0, None, side)
            expected = dense[:, view.fp_positions, :]
            self.assertTrue(
                torch.allclose(values.float(), expected.float(), atol=1e-5),
                f"{side} FP segment mismatch",
            )

    def test_view_after_decode_steps(self):
        cache, attention, generator = _cache(seq_len=20)
        for step in range(12):
            key = torch.randn(
                (1, attention.num_key_value_heads, 1, attention.head_dim),
                generator=generator,
            )
            value = torch.randn(
                (1, attention.num_key_value_heads, 1, attention.head_dim),
                generator=generator,
            )
            cache.append(key, value)
            view = build_kernel_view(cache, 0, validate=True)
            fp = view.fp_positions.tolist()
            quant = view.quant_positions.tolist()
            self.assertFalse(set(fp) & set(quant))
            self.assertEqual(sorted(fp + quant), list(range(cache.length)))
            cache.finalize_step()
        cache.validate()

    def test_cache_state_signature_digest_stable(self):
        cache_a, _, _ = _cache(seed=3)
        cache_b, _, _ = _cache(seed=3)
        digest_a = signature_digest(cache_state_signature(cache_a))
        digest_b = signature_digest(cache_state_signature(cache_b))
        self.assertEqual(digest_a, digest_b)
        cache_c, _, _ = _cache(seed=4)
        self.assertNotEqual(
            digest_a, signature_digest(cache_state_signature(cache_c))
        )
        # Structure (positions/schedule/shapes) is independent of values.
        self.assertEqual(
            signature_digest(cache_state_structure(cache_a)),
            signature_digest(cache_state_structure(cache_c)),
        )
        self.assertNotIn(
            "k_codes", cache_state_structure(cache_a)["rows"][0]
        )


class FusedKernelTest(unittest.TestCase):
    def _assert_prototype_equivalence(
        self, base, options_kwargs, *, batch=1, seq_len=20, steps=10
    ):
        dense = copy.deepcopy(base)
        dual = copy.deepcopy(base)
        kernel = copy.deepcopy(base)
        dense.m2_options = LayerOptions(
            dual_pool=False, **{**options_kwargs, "decode_kernel": None}
        )
        dual.m2_options = LayerOptions(
            dual_pool=True, **{**options_kwargs, "decode_kernel": None}
        )
        kernel.m2_options = LayerOptions(
            dual_pool=True, **{**options_kwargs, "decode_kernel": "torch"}
        )
        generator = torch.Generator().manual_seed(7)
        hidden = torch.randn(
            batch, seq_len, base.hidden_size, generator=generator
        )
        position = torch.arange(seq_len).unsqueeze(0).expand(batch, -1)
        out_dense, _, cache_dense = _run_prototype(dense, hidden, position)
        out_dual, _, cache_dual = _run_prototype(dual, hidden, position)
        out_kernel, _, cache_kernel = _run_prototype(kernel, hidden, position)
        self.assertLess(
            float((out_dual - out_dense).abs().max()), 1e-5
        )
        self.assertLess(
            float((out_kernel - out_dense).abs().max()), 1e-5
        )
        for step in range(steps):
            hidden = torch.randn(
                batch, 1, base.hidden_size, generator=generator
            )
            position = torch.full(
                (batch, 1), int(cache_dense[-1]), dtype=torch.long
            )
            out_dense, _, cache_dense = _run_prototype(
                dense, hidden, position, past=cache_dense
            )
            out_dual, _, cache_dual = _run_prototype(
                dual, hidden, position, past=cache_dual
            )
            out_kernel, _, cache_kernel = _run_prototype(
                kernel, hidden, position, past=cache_kernel
            )
            self.assertLess(
                float((out_dual - out_dense).abs().max()), 1e-5
            )
            self.assertLess(
                float((out_kernel - out_dense).abs().max()), 1e-5
            )
        sig_dual = signature_digest(cache_state_signature(dual.m5_cache))
        sig_kernel = signature_digest(cache_state_signature(kernel.m5_cache))
        self.assertEqual(sig_dual, sig_kernel)
        return dual, kernel

    def test_gqa_protected_and_recent_boundaries(self):
        base = _StubAttention()
        self._assert_prototype_equivalence(
            base,
            {"budget": 5, "force_prefix": 1, "mode": "attention"},
            batch=2,
            seq_len=20,
            steps=12,
        )

    def test_batch_and_fixed_window_selection(self):
        base = _StubAttention()
        self._assert_prototype_equivalence(
            base,
            {"budget": 4, "force_prefix": 0, "mode": "fixed_window", "offset": 3},
            batch=2,
            seq_len=16,
            steps=8,
        )

    def test_fused_decode_attention_matches_segmented_attention(self):
        cache, attention, generator = _cache(seq_len=20)
        query = torch.randn(
            1,
            attention.num_heads,
            1,
            attention.head_dim,
            generator=generator,
        )
        output = fused_decode_attention(query, cache, kernel="torch", block_size=4)
        from kivi_sink.segmented_attention import segmented_attention

        segments = cache.segments()
        reference, _ = segmented_attention(
            query,
            segments.k_fp,
            segments.v_fp,
            segments.k_quant,
            segments.v_quant,
            causal=False,
            key_length=cache.length,
        )
        self.assertLess(float((output - reference).abs().max()), 1e-5)

    def test_fused_decode_attention_with_2d_mask(self):
        cache, attention, generator = _cache(seq_len=20)
        query = torch.randn(
            1,
            attention.num_heads,
            1,
            attention.head_dim,
            generator=generator,
        )
        mask = torch.ones((1, cache.length), dtype=torch.long)
        mask[0, 3] = 0
        output = fused_decode_attention(
            query, cache, kernel="torch", attention_mask=mask, block_size=4
        )
        from kivi_sink.segmented_attention import segmented_attention

        segments = cache.segments()
        reference, _ = segmented_attention(
            query,
            segments.k_fp,
            segments.v_fp,
            segments.k_quant,
            segments.v_quant,
            causal=False,
            attention_mask=mask,
            key_length=cache.length,
        )
        self.assertLess(float((output - reference).abs().max()), 1e-5)

    def test_mask_triviality(self):
        self.assertTrue(_mask_is_trivial(None, 10))
        self.assertTrue(_mask_is_trivial(torch.ones((1, 10), dtype=torch.long), 10))
        self.assertFalse(
            _mask_is_trivial(torch.ones((1, 10), dtype=torch.long), 11)
        )
        mask = torch.ones((1, 10), dtype=torch.long)
        mask[0, 2] = 0
        self.assertFalse(_mask_is_trivial(mask, 10))
        # HF 4D additive causal mask for a single decode query, no padding.
        additive = torch.zeros((1, 1, 1, 10), dtype=torch.float16)
        self.assertTrue(_mask_is_trivial(additive, 10))
        additive[0, 0, 0, 3] = torch.finfo(torch.float16).min
        self.assertFalse(_mask_is_trivial(additive, 10))
        self.assertFalse(_mask_is_trivial(torch.zeros((1, 1, 2, 10)), 10))

    def test_fused_decode_attention_accepts_zero_4d_mask(self):
        cache, attention, generator = _cache(seq_len=20)
        query = torch.randn(
            1,
            attention.num_heads,
            1,
            attention.head_dim,
            generator=generator,
        )
        mask = torch.zeros((1, 1, 1, cache.length), dtype=torch.float32)
        output = fused_decode_attention(
            query, cache, kernel="torch", attention_mask=mask
        )
        reference = fused_decode_attention(query, cache, kernel="torch")
        self.assertLess(float((output - reference).abs().max()), 1e-6)

    def test_fused_decode_step_matches_manual_sequence(self):
        cache, attention, generator = _cache(seq_len=16)
        query = torch.randn(
            1,
            attention.num_heads,
            1,
            attention.head_dim,
            generator=generator,
        )
        key = torch.randn(
            1,
            attention.num_key_value_heads,
            1,
            attention.head_dim,
            generator=generator,
        )
        value = torch.randn(
            1,
            attention.num_key_value_heads,
            1,
            attention.head_dim,
            generator=generator,
        )
        output, stats = fused_decode_step(
            cache, query, key, value, kernel="torch", block_size=4
        )
        # K quantises in blocks of residual_length (not yet full after one
        # append); V slides one token out of the recent window each step.
        self.assertEqual(stats["protected_k"] + stats["quantised_k"], 0)
        self.assertEqual(stats["protected_v"] + stats["quantised_v"], 1)
        self.assertEqual(output.shape, query.shape)
        cache.validate()

    def test_decode_kernel_validation(self):
        with self.assertRaises(ValueError):
            LayerOptions(decode_kernel="torch").validate()
        with self.assertRaises(ValueError):
            LayerOptions(dual_pool=True, decode_kernel="cuda").validate()
        LayerOptions(dual_pool=True, decode_kernel="torch").validate()

    def test_invalid_backend_raises(self):
        cache, attention, generator = _cache(seq_len=16)
        query = torch.randn(
            1,
            attention.num_heads,
            1,
            attention.head_dim,
            generator=generator,
        )
        with self.assertRaises(ValueError):
            fused_decode_attention(query, cache, kernel="nope")

    def test_triton_requires_cuda(self):
        cache, attention, generator = _cache(seq_len=16)
        query = torch.randn(
            1,
            attention.num_heads,
            1,
            attention.head_dim,
            generator=generator,
        )
        from kivi_sink.triton_segmented import HAS_TRITON

        if torch.cuda.is_available() and HAS_TRITON:
            self.skipTest("GPU/Triton path is covered by test_triton_matches_torch")
        with self.assertRaises(RuntimeError):
            fused_decode_attention(query, cache, kernel="triton")

    @unittest.skipUnless(
        torch.cuda.is_available(), "Triton kernel requires a CUDA device"
    )
    def test_triton_matches_torch(self):
        try:
            from kivi_sink.triton_segmented import HAS_TRITON
        except Exception:
            HAS_TRITON = False
        if not HAS_TRITON:
            self.skipTest("Triton is not installed")

        torch.manual_seed(0)
        attention = _StubAttention(num_kv_heads=2, num_heads=4, head_dim=16)
        device = torch.device("cuda")
        attention = attention.to(device=device, dtype=torch.float16)
        # Generate on CPU with an explicit CPU generator, then move to CUDA:
        # torch.Generator() defaults to CPU and cannot back a CUDA randn call.
        key = torch.randn(
            (1, attention.num_key_value_heads, 40, attention.head_dim),
            generator=torch.Generator().manual_seed(2),
            dtype=torch.float32,
        ).to(device=device, dtype=torch.float16)
        value = torch.randn(
            (1, attention.num_key_value_heads, 40, attention.head_dim),
            generator=torch.Generator().manual_seed(3),
            dtype=torch.float32,
        ).to(device=device, dtype=torch.float16)
        cache = DualPoolCache.from_prefill(
            key,
            value,
            _selection((0, 1, 5, 17, 25)),
            group_size=attention.group_size,
            k_bits=attention.k_bits,
            v_bits=attention.v_bits,
            residual_length=attention.residual_length,
        )
        query = torch.randn(
            (1, attention.num_heads, 1, attention.head_dim),
            generator=torch.Generator().manual_seed(4),
            dtype=torch.float32,
        ).to(device=device, dtype=torch.float16)
        reference = fused_decode_attention(query, cache, kernel="torch")
        result = fused_decode_attention(query, cache, kernel="triton")
        self.assertEqual(result.shape, reference.shape)
        self.assertLess(float((result.float() - reference.float()).abs().max()), 2e-2)
        # LlamaModel_KIVI.generate passes a 4D additive mask (all zeros when
        # there is no padding); the Triton path must accept it.
        mask4d = torch.zeros(
            (1, 1, 1, cache.length), dtype=torch.float16, device=device
        )
        masked = fused_decode_attention(
            query, cache, kernel="triton", attention_mask=mask4d
        )
        self.assertLess(float((masked.float() - result.float()).abs().max()), 1e-4)


class M6ReportTest(unittest.TestCase):
    def _profile(self, seconds=0.01):
        return {
            "schema_version": 1,
            "sections": list(ALL_SECTIONS),
            "phases": {
                "decode": {
                    "sections_seconds": {
                        "attention": seconds * 0.5,
                        "score_update": 0.0,
                        "index_maintenance": seconds * 0.2,
                        "quantize_dequantize": seconds * 0.1,
                        "python_overhead": seconds * 0.2,
                    },
                    "fractions": {
                        "attention": 0.5,
                        "score_update": 0.0,
                        "index_maintenance": 0.2,
                        "quantize_dequantize": 0.1,
                        "python_overhead": 0.2,
                    },
                    "forward_seconds": seconds,
                    "measured_seconds": seconds * 0.8,
                    "forward_calls": 32,
                    "forward_tokens": 32,
                    "steps": 10,
                    "step_tokens": 10,
                }
            },
        }

    def _records(self, *, kernel_state="same", backend="torch"):
        profile = self._profile()
        dense = {
            "control": "dense_dequant",
            "backend": "torch",
            "timed_steps": 10,
            "tokens": 10,
            "output_length": 130,
            "seconds": 1.0,
            "ms_per_step": 100.0,
            "tokens_per_s": 10.0,
            "peak_mem_gb": 1.0,
            "output_max_abs_diff": 0.0,
            "state_digest": None,
            "profile": profile,
            "prefill_profile": None,
            "profile_steps": 10,
        }
        dual = {
            "control": "logical_dual_pool",
            "backend": "torch",
            "timed_steps": 10,
            "tokens": 10,
            "output_length": 130,
            "seconds": 2.0,
            "ms_per_step": 200.0,
            "tokens_per_s": 5.0,
            "peak_mem_gb": 1.1,
            "output_max_abs_diff": 1e-8,
            "state_digest": "state-dual",
            "profile": profile,
            "prefill_profile": None,
            "profile_steps": 10,
        }
        kernel = {
            "control": "segmented_kernel",
            "backend": backend,
            "timed_steps": 10,
            "tokens": 10,
            "output_length": 130,
            "seconds": 1.5,
            "ms_per_step": 150.0,
            "tokens_per_s": 6.6667,
            "peak_mem_gb": 1.05,
            "output_max_abs_diff": 1e-8,
            "state_digest": "state-kernel" if kernel_state == "different" else "state-dual",
            "profile": profile,
            "prefill_profile": None,
            "profile_steps": 10,
        }
        return [dense, dual, kernel]

    def test_summary_and_markdown(self):
        summary = build_summary(
            {"mode": "synthetic", "prefill_length": 20},
            self._records(),
            tolerance=1e-4,
        )
        self.assertTrue(summary["acceptance"]["equivalence_ok"])
        self.assertTrue(summary["acceptance"]["profile_hotspot_identified"])
        self.assertEqual(summary["profile_hotspot"]["section"], "attention")
        self.assertEqual(summary["claim_scope"].split()[0], "prototype")
        self.assertTrue(summary["degradation"])
        markdown = render_markdown(summary)
        self.assertIn("Latency / tokens/s / peak memory", markdown)
        self.assertIn("python_overhead", markdown)
        self.assertIn("Degradation note", markdown)
        self.assertIn("segmented_kernel", markdown)
        self.assertAlmostEqual(summary["rows"][1]["speedup_vs_dense"], 0.5)

    def test_state_mismatch_breaks_equivalence(self):
        summary = build_summary(
            {"mode": "model"},
            self._records(kernel_state="different", backend="triton"),
            tolerance=1e-4,
        )
        self.assertTrue(summary["triton_measured"])
        self.assertFalse(summary["acceptance"]["kv_state_equivalence"])
        self.assertFalse(summary["acceptance"]["equivalence_ok"])
        self.assertFalse(summary["acceptance"]["speedup_requires_same_state"])
        self.assertFalse(summary["degradation"])
        self.assertFalse(summary["all_acceptance_passed"])

    def test_value_digest_drift_is_informational(self):
        records = self._records()
        for record in records:
            if record["control"] == "logical_dual_pool":
                record["state_value_digest"] = "value-dual"
            if record["control"] == "segmented_kernel":
                record["state_value_digest"] = "value-kernel-drift"
        summary = build_summary(
            {"mode": "model"}, records, tolerance=1e-4
        )
        self.assertTrue(summary["acceptance"]["kv_state_equivalence"])
        self.assertTrue(summary["acceptance"]["equivalence_ok"])
        kernel = [r for r in summary["rows"] if r["control"] == "segmented_kernel"][0]
        self.assertTrue(kernel["state_matches_reference"])
        self.assertFalse(kernel["state_value_matches_reference"])
        markdown = render_markdown(summary)
        self.assertIn("state (values)", markdown)

    def test_kivi_default_excluded_from_output_gate(self):
        records = self._records()
        kivi = dict(records[0])
        kivi.update(
            {
                "control": "kivi_default",
                "backend": "cuda_kivi",
                "output_max_abs_diff": 2.315,
                "state_digest": None,
                "state_value_digest": None,
            }
        )
        kivi.pop("output_comparable", None)
        records = [kivi] + records
        summary = build_summary(
            {"mode": "model"}, records, tolerance=0.1
        )
        kivi_row = [r for r in summary["rows"] if r["control"] == "kivi_default"][0]
        self.assertFalse(kivi_row["output_comparable"])
        self.assertIsNone(kivi_row["output_ok"])
        self.assertEqual(
            summary["output_controls"],
            ["dense_dequant", "logical_dual_pool", "segmented_kernel"],
        )
        self.assertTrue(summary["acceptance"]["output_equivalence"])
        self.assertTrue(summary["all_acceptance_passed"])

    def test_hotspot_and_csv_json_writers(self):
        profile = self._profile()
        hotspot = hotspot_from_profile(profile)
        self.assertEqual(hotspot["section"], "attention")
        rows = profile_breakdown(profile, "decode", steps=10)
        self.assertEqual(len(rows), len(ALL_SECTIONS))
        summary = build_summary(
            {"mode": "synthetic"}, self._records(), tolerance=1e-4
        )
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = write_summary_csv(summary, Path(tmp) / "m6.csv")
            json_path = write_summary_json(summary, Path(tmp) / "m6.json")
            self.assertIn("hotspot_section", csv_path.read_text(encoding="utf-8"))
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(len(payload["rows"]), 3)


class M6RunnerTest(unittest.TestCase):
    def test_synthetic_cli_small(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "m6.json"
            md_path = Path(tmp) / "m6.md"
            csv_path = Path(tmp) / "m6.csv"
            with redirect_stdout(io.StringIO()):
                code = m6_runner.main(
                    [
                        "--synthetic",
                        "--prefill_length", "32",
                        "--decode_steps", "6",
                        "--warmup_steps", "1",
                        "--profile_steps", "4",
                        "--residual_length", "16",
                        "--group_size", "16",
                        "--slots_per_layer", "4",
                        "--json_out", str(json_path),
                        "--md_out", str(md_path),
                        "--csv_out", str(csv_path),
                    ]
                )
            self.assertEqual(code, 0)
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertTrue(payload["all_acceptance_passed"])
            self.assertEqual(
                {row["control"] for row in payload["rows"]},
                {"dense_dequant", "logical_dual_pool", "segmented_kernel"},
            )
            self.assertEqual(
                sorted(payload["state_controls"]),
                ["logical_dual_pool", "segmented_kernel"],
            )
            self.assertTrue(payload["acceptance"]["kv_state_equivalence"])
            for row in payload["rows"]:
                if row["state_present"]:
                    self.assertIsNotNone(row["state_value_digest"])
            self.assertTrue(md_path.exists())
            self.assertTrue(csv_path.exists())

    def test_synthetic_control_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            with redirect_stdout(io.StringIO()):
                code = m6_runner.main(
                    [
                        "--synthetic",
                        "--prefill_length", "32",
                        "--decode_steps", "4",
                        "--warmup_steps", "1",
                        "--profile_steps", "2",
                        "--residual_length", "16",
                        "--group_size", "16",
                        "--slots_per_layer", "2",
                        "--controls", "dense_dequant,logical_dual_pool",
                        "--json_out", str(Path(tmp) / "a.json"),
                        "--md_out", str(Path(tmp) / "a.md"),
                        "--csv_out", str(Path(tmp) / "a.csv"),
                    ]
                )
            self.assertEqual(code, 0)

    def test_triton_rejected_on_cpu(self):
        if torch.cuda.is_available():
            self.skipTest("CPU-only check")
        with self.assertRaises(SystemExit):
            m6_runner.main(
                [
                    "--synthetic",
                    "--prefill_length", "32",
                    "--decode_steps", "4",
                    "--residual_length", "16",
                    "--group_size", "16",
                    "--kernel_backend", "triton",
                    "--json_out", "/tmp/unused.json",
                ]
            )


if __name__ == "__main__":
    unittest.main()
