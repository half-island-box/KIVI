# coding=utf-8
"""Triton decode kernel over the compact dual-pool view (M6 prototype).

This is the GPU backend of :mod:`kivi_sink.kernel_attention`.  It consumes the
same :class:`~kivi_sink.kernel_attention.KernelRowView` as the torch
reference and fuses both segments into one online-softmax pass:

1. the compact **FP segment** (scattered protected rows + recent window),
   already gathered by absolute position;
2. the compact **quantised segment**, whose K per-channel codes and V
   per-token codes are dequantised tile-by-tile inside the kernel.

It performs no dense ``[length]`` reconstruction and never materialises a
full dequantised K/V tensor.  Decode slot updates (append / block quantise /
V slide-out) remain on the cache schedule in this prototype; the fused
attention read is the kernel piece.

Trition is optional: on CPU-only machines or environments without Triton the
module still imports, and :func:`triton_segmented_attention` raises a clear
error; :mod:`kivi_sink.kernel_attention` uses its torch reference instead.
"""

from __future__ import annotations

from typing import Optional

import torch

__all__ = [
    "HAS_TRITON",
    "triton_segmented_attention",
]

try:  # pragma: no cover - exercised only on GPU machines with Triton
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environment
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:  # pragma: no cover - requires Triton/CUDA to run

    @triton.jit
    def _segmented_decode_kernel(
        q_ptr,
        q_stride_h,
        q_stride_d,
        out_ptr,
        out_stride_h,
        out_stride_d,
        # compact FP segment
        fp_k_ptr,
        fp_v_ptr,
        fp_k_stride_h,
        fp_k_stride_n,
        fp_v_stride_h,
        fp_v_stride_n,
        fp_count,
        # compact quantised segment
        k_codes_ptr,
        k_scale_ptr,
        k_mn_ptr,
        k_group_ptr,
        k_c_stride_h,
        k_c_stride_d,
        k_c_stride_n,
        k_s_stride_h,
        k_s_stride_d,
        k_s_stride_g,
        v_codes_ptr,
        v_scale_ptr,
        v_mn_ptr,
        v_c_stride_h,
        v_c_stride_n,
        v_c_stride_d,
        v_s_stride_h,
        v_s_stride_n,
        v_s_stride_g,
        quant_count,
        scale,
        group_size: tl.constexpr,
        head_dim: tl.constexpr,
        GROUPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)  # query head
        kv_head = pid // GROUPS

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < head_dim
        q = tl.load(
            q_ptr + pid * q_stride_h + offs_d * q_stride_d,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)

        m_i = tl.zeros((1,), dtype=tl.float32) - float("inf")
        l_i = tl.zeros((1,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        # --- FP segment (protected pool + recent window) -------------------
        for start in range(0, fp_count, BLOCK_N):
            offs_n = start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < fp_count
            mask_nd = mask_n[:, None] & mask_d[None, :]

            k_ptrs = (
                fp_k_ptr
                + kv_head * fp_k_stride_h
                + offs_n[:, None] * fp_k_stride_n
                + offs_d[None, :]
            )
            k = tl.load(k_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
            qk = tl.sum(k * q[None, :], axis=1) * scale
            qk = tl.where(mask_n, qk, float("-inf"))

            block_max = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, block_max)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha

            v_ptrs = (
                fp_v_ptr
                + kv_head * fp_v_stride_h
                + offs_n[:, None] * fp_v_stride_n
                + offs_d[None, :]
            )
            v = tl.load(v_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
            acc += tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        # --- quantised segment (fused dequant + online softmax) ------------
        group_offs = offs_d // group_size
        for start in range(0, quant_count, BLOCK_N):
            offs_n = start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < quant_count
            mask_nd = mask_n[:, None] & mask_d[None, :]

            # K: codes [Hkv, D, N] per-channel, scaled per token group
            kc_ptrs = (
                k_codes_ptr
                + kv_head * k_c_stride_h
                + offs_d[:, None] * k_c_stride_d
                + offs_n[None, :] * k_c_stride_n
            )
            kc = tl.load(
                kc_ptrs, mask=mask_d[:, None] & mask_n[None, :], other=0
            ).to(tl.float32)
            gids = tl.load(k_group_ptr + offs_n, mask=mask_n, other=0)
            ks_ptrs = (
                k_scale_ptr
                + kv_head * k_s_stride_h
                + offs_d[:, None] * k_s_stride_d
                + gids[None, :] * k_s_stride_g
            )
            km_ptrs = (
                k_mn_ptr
                + kv_head * k_s_stride_h
                + offs_d[:, None] * k_s_stride_d
                + gids[None, :] * k_s_stride_g
            )
            k_scale = tl.load(
                ks_ptrs, mask=mask_d[:, None] & mask_n[None, :], other=0.0
            ).to(tl.float32)
            k_mn = tl.load(
                km_ptrs, mask=mask_d[:, None] & mask_n[None, :], other=0.0
            ).to(tl.float32)
            k_dequant = kc * k_scale + k_mn  # [BLOCK_D, BLOCK_N]
            qk = tl.sum(k_dequant * q[:, None], axis=0) * scale
            qk = tl.where(mask_n, qk, float("-inf"))

            block_max = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, block_max)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha

            # V: codes [Hkv, N, D] per-token, scaled per head-dim group
            vc_ptrs = (
                v_codes_ptr
                + kv_head * v_c_stride_h
                + offs_n[:, None] * v_c_stride_n
                + offs_d[None, :] * v_c_stride_d
            )
            vc = tl.load(vc_ptrs, mask=mask_nd, other=0).to(tl.float32)
            vs_ptrs = (
                v_scale_ptr
                + kv_head * v_s_stride_h
                + offs_n[:, None] * v_s_stride_n
                + group_offs[None, :] * v_s_stride_g
            )
            vm_ptrs = (
                v_mn_ptr
                + kv_head * v_s_stride_h
                + offs_n[:, None] * v_s_stride_n
                + group_offs[None, :] * v_s_stride_g
            )
            v_scale = tl.load(vs_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
            v_mn = tl.load(vm_ptrs, mask=mask_nd, other=0.0).to(tl.float32)
            v_dequant = vc * v_scale + v_mn
            acc += tl.sum(p[:, None] * v_dequant, axis=0)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / tl.where(l_i > 0.0, l_i, 1.0), 0.0)
        out = acc * tl.sum(inv_l, axis=0)
        tl.store(
            out_ptr + pid * out_stride_h + offs_d * out_stride_d,
            out,
            mask=mask_d,
        )


def triton_segmented_attention(
    view,
    query_row: torch.Tensor,
    *,
    scale: Optional[float] = None,
    block_n: int = 32,
) -> torch.Tensor:
    """Run the Triton decode kernel for one batch row.

    Args:
        view: a :class:`~kivi_sink.kernel_attention.KernelRowView`.
        query_row: ``[1, query_heads, 1, head_dim]`` CUDA tensor.
        scale: logit scale (defaults to ``head_dim ** -0.5``).
        block_n: token tile size.

    Returns:
        ``[1, query_heads, 1, head_dim]`` tensor with the view's dtype.
    """
    if not HAS_TRITON:
        raise RuntimeError(
            "Triton is not available; use kernel='torch' for the reference path"
        )
    if query_row.dim() != 4 or query_row.shape[0] != 1 or query_row.shape[2] != 1:
        raise ValueError(
            "triton_segmented_attention expects query [1, heads, 1, head_dim], "
            f"got {tuple(query_row.shape)}"
        )
    if not query_row.is_cuda:
        raise RuntimeError("triton_segmented_attention requires CUDA tensors")
    if block_n < 1:
        raise ValueError("block_n must be >= 1")

    head_dim = int(view.head_dim)
    kv_heads = int(view.num_kv_heads)
    query = query_row.reshape(query_row.shape[1], head_dim).contiguous()
    query_heads = int(query.shape[0])
    if query_heads % kv_heads != 0:
        raise ValueError("query heads must be a multiple of KV heads")
    groups = query_heads // kv_heads
    scale_value = (
        float(head_dim) ** -0.5 if scale is None else float(scale)
    )

    # Compute in float32 and cast in the wrapper, matching the torch reference.
    output = torch.empty(
        query.shape, dtype=torch.float32, device=query.device
    )
    block_d = triton.next_power_of_2(head_dim)

    # Make the small FP tensors contiguous; the (large) K code slice keeps its
    # strides and is addressed with explicit stride arguments.
    fp_k = view.fp_k.contiguous()
    fp_v = view.fp_v.contiguous()
    k_codes = view.k_codes
    k_scale = view.k_scale.contiguous()
    k_mn = view.k_mn.contiguous()
    k_groups = view.k_group_ids.contiguous()
    v_codes = view.v_codes.contiguous()
    v_scale = view.v_scale.contiguous()
    v_mn = view.v_mn.contiguous()

    grid = (query_heads,)
    _segmented_decode_kernel[grid](
        query,
        query.stride(0),
        query.stride(1),
        output,
        output.stride(0),
        output.stride(1),
        fp_k,
        fp_v,
        fp_k.stride(0),
        fp_k.stride(1),
        fp_v.stride(0),
        fp_v.stride(1),
        int(view.fp_tokens),
        k_codes,
        k_scale,
        k_mn,
        k_groups,
        k_codes.stride(0),
        k_codes.stride(1),
        k_codes.stride(2),
        k_scale.stride(0),
        k_scale.stride(1),
        k_scale.stride(2),
        v_codes,
        v_scale,
        v_mn,
        v_codes.stride(0),
        v_codes.stride(1),
        v_codes.stride(2),
        v_scale.stride(0),
        v_scale.stride(1),
        v_scale.stride(2),
        int(view.quant_tokens),
        float(scale_value),
        int(view.group_size),
        head_dim,
        groups,
        block_d,
        int(block_n),
        num_warps=4,
    )
    return output.view(1, query_heads, 1, head_dim).to(view.dtype)
