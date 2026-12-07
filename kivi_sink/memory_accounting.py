# coding=utf-8
"""Logical memory accounting for the M5 dual-pool cache.

M5 reports the *logical* size of the three-segment cache, not a measured
deployment memory saving.  Every tensor that :class:`kivi_sink.dual_pool_cache.
DualPoolCache` owns is counted with ``numel * element_size``, so the report is
checkable against the live tensors:

- **FP pool**: scattered protected K/V rows, stored at the cache dtype;
- **recent window**: the contiguous latest ``residual_length`` K/V tokens;
- **quantised pool**: uint8 codes plus per-group scale/min;
- **metadata**: position/group-id indices and the Python static-position lists.

Two views of the quantised pool are reported:

``quant_codes_bytes``
    physical bytes of the uint8 code tensors (one byte per code);
``theoretical_payload_bytes``
    the payload if the codes were bit-packed at ``k_bits`` / ``v_bits``.  M5 does
    not implement packing; the number documents what a kernel layout would need.

``effective_bits_per_token`` uses the physical tensors (including FP protection
and scale/min), averaged over ``batch * length`` cached tokens, so it is directly
comparable to the KIVI FP16 baseline of ``2 * heads * head_dim * dtype_bits``
bits per token.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Tuple

__all__ = [
    "actual_tensor_bytes",
    "collect_dual_pool_memory",
    "dual_pool_memory",
    "tensor_bytes",
]


def tensor_bytes(tensor) -> int:
    """Bytes of one tensor (``numel * element_size``)."""
    return int(tensor.numel()) * int(tensor.element_size())


def _category_totals(cache) -> Dict[str, int]:
    totals = {
        "fp": 0,
        "recent": 0,
        "quant_codes": 0,
        "quant_scale": 0,
        "metadata": 0,
    }
    for category, tensor in cache.iter_tensors():
        if category not in totals:
            raise KeyError(f"unknown cache tensor category {category!r}")
        totals[category] += tensor_bytes(tensor)
    return totals


def actual_tensor_bytes(cache) -> int:
    """Sum ``numel * element_size`` over every tensor the cache owns."""
    return sum(tensor_bytes(tensor) for _, tensor in cache.iter_tensors())


def _payload_bits(cache) -> Tuple[int, int]:
    k_bits = sum(int(row.codes.numel()) * int(cache.k_bits) for row in cache.k_rows)
    v_bits = sum(int(row.codes.numel()) * int(cache.v_bits) for row in cache.v_rows)
    return k_bits, v_bits


def dual_pool_memory(cache) -> Dict[str, object]:
    """Return the logical memory breakdown for one layer's dual-pool cache."""
    totals = _category_totals(cache)
    k_payload_bits, v_payload_bits = _payload_bits(cache)
    payload_bits = k_payload_bits + v_payload_bits
    theoretical_payload_bytes = math.ceil(payload_bits / 8)

    # Python-side static position lists are real metadata the Python prototype
    # keeps but tensors do not capture.  Count one int64 per position.
    python_metadata_bytes = 8 * sum(
        len(positions) for positions in cache.static_positions
    )

    tensor_total = sum(totals.values())
    total_with_python = tensor_total + python_metadata_bytes
    tokens = max(int(cache.length), 1)
    batch = max(int(cache.batch_size), 1)
    token_count = batch * tokens

    k_quant_tokens = sum(int(row.num_tokens) for row in cache.k_rows)
    v_quant_tokens = sum(int(row.num_tokens) for row in cache.v_rows)
    fp_tokens = sum(int(row.num_tokens) for row in cache.k_fp) + sum(
        int(row.num_tokens) for row in cache.v_fp
    )
    recent_tokens = 0
    if cache.k_recent is not None:
        recent_tokens += int(cache.k_recent.shape[0] * cache.k_recent.shape[2])
    if cache.v_recent is not None:
        recent_tokens += int(cache.v_recent.shape[0] * cache.v_recent.shape[2])

    return {
        # physical tensor bytes
        "protected_fp_bytes": totals["fp"],
        "recent_fp_bytes": totals["recent"],
        "fp_bytes": totals["fp"] + totals["recent"],
        "quant_codes_bytes": totals["quant_codes"],
        "quant_scale_bytes": totals["quant_scale"],
        "quant_bytes": totals["quant_codes"] + totals["quant_scale"],
        "metadata_bytes": totals["metadata"] + python_metadata_bytes,
        "tensor_bytes": tensor_total,
        "total_bytes": total_with_python,
        # packed-payload view
        "k_payload_bits": k_payload_bits,
        "v_payload_bits": v_payload_bits,
        "quant_payload_bits": payload_bits,
        "theoretical_payload_bytes": theoretical_payload_bytes,
        # token counts
        "batch_size": int(cache.batch_size),
        "length": int(cache.length),
        "num_heads": int(cache.num_heads),
        "head_dim": int(cache.head_dim),
        "k_quant_len": int(cache.quant_len_k),
        "v_quant_len": int(cache.quant_len_v),
        "k_quant_tokens": k_quant_tokens,
        "v_quant_tokens": v_quant_tokens,
        "fp_protected_tokens": fp_tokens,
        "recent_tokens": recent_tokens,
        # derived per-token measures
        "effective_bits_per_token": 8.0 * total_with_python / float(token_count),
        "stored_quant_bits_per_token": 8.0
        * totals["quant_codes"]
        / float(token_count),
        "quant_payload_bits_per_token": float(payload_bits) / float(token_count),
        "fp16_bits_per_token": 2 * int(cache.num_heads) * int(cache.head_dim) * 16,
    }


def _sum_field(reports: Iterable[Dict[str, object]], field: str) -> int:
    total = 0
    for report in reports:
        value = report.get(field)
        if isinstance(value, (int, float)):
            total += int(value)
    return total


def collect_dual_pool_memory(model) -> Dict[str, object]:
    """Read ``m5_cache`` from every patched layer and total the accounting."""
    layers = []
    for index, layer in enumerate(model.model.layers):
        cache = getattr(layer.self_attn, "m5_cache", None)
        if cache is None:
            continue
        report = dual_pool_memory(cache)
        report["layer"] = index
        layers.append(report)
    totals = {
        field: _sum_field(layers, field)
        for field in (
            "protected_fp_bytes",
            "recent_fp_bytes",
            "fp_bytes",
            "quant_codes_bytes",
            "quant_scale_bytes",
            "quant_bytes",
            "metadata_bytes",
            "tensor_bytes",
            "total_bytes",
            "quant_payload_bits",
            "theoretical_payload_bytes",
            "k_quant_tokens",
            "v_quant_tokens",
            "fp_protected_tokens",
            "recent_tokens",
        )
    }
    return {
        "layers": layers,
        "num_layers": len(layers),
        "totals": totals,
    }
