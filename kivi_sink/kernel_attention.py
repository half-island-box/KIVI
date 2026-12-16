# coding=utf-8
"""Fused segmented decode attention prototype (M6).

M5's logical dual-pool cache reads through :meth:`DualPoolCache.segments`,
which reconstructs a dense ``[batch, heads, length, head_dim]`` read tensor per
side and then pads the FP / quantised segments for ``segmented_attention``.
This module is the M6 *kernel prototype*: it reads the compact cache storage
directly, without rebuilding the dense length axis, and merges the FP and
quantised segments with one online softmax.

Two backends share the same read layout:

``torch``
    Pure-PyTorch reference (works on CPU and GPU).  It is chunked over tokens
    and dequantises the quantised K/V tile on the fly, mirroring the dataflow
    of a fused kernel.  It is the CPU oracle for the Triton kernel and the
    fallback used when Triton/CUDA is unavailable.
``triton``
    GPU Triton kernel in :mod:`kivi_sink.triton_segmented` (optional import).

The read surface is :class:`KernelRowView`:

- ``fp_k / fp_v``: the joint FP segment (``protected pool + recent window``,
  plus the dequantised counterpart for positions that are FP on one side only),
  aligned by absolute position and stored compactly;
- ``k_codes / v_codes`` and their scale/min: the joint quantised segment,
  stored compacted with the original KIVI code layout;
- explicit absolute positions for every token.

Decode slot updates stay in the cache schedule (``DualPoolCache.append`` /
``finalize_step``); :func:`fused_decode_step` composes append -> fused
attention -> finalize for standalone use.  The prototype keeps the 9-tuple
dense cache in ``prototype.py`` for the outer contract, so these timings are a
prototype comparison, not a deployment memory claim.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from kivi_sink.profiling import profile_section
from kivi_sink.segmented_attention import _mask_terms, _merge_logits

__all__ = [
    "KERNEL_BACKENDS",
    "KernelRowView",
    "build_kernel_view",
    "cache_state_signature",
    "cache_state_structure",
    "collect_cache_signatures",
    "fused_decode_attention",
    "fused_decode_step",
    "signature_digest",
]

KERNEL_BACKENDS = ("torch", "triton")


@dataclass
class KernelRowView:
    """Compact per-row read layout for the fused segmented decode kernel."""

    fp_k: torch.Tensor  # [kv_heads, fp_tokens, head_dim]
    fp_v: torch.Tensor  # [kv_heads, fp_tokens, head_dim]
    fp_positions: torch.Tensor  # [fp_tokens] long
    quant_positions: torch.Tensor  # [quant_tokens] long
    k_codes: torch.Tensor  # [kv_heads, head_dim, quant_tokens] uint8
    k_scale: torch.Tensor  # [kv_heads, head_dim, k_groups] dtype
    k_mn: torch.Tensor  # [kv_heads, head_dim, k_groups] dtype
    k_group_ids: torch.Tensor  # [quant_tokens] long
    v_codes: torch.Tensor  # [kv_heads, quant_tokens, head_dim] uint8
    v_scale: torch.Tensor  # [kv_heads, quant_tokens, v_groups] dtype
    v_mn: torch.Tensor  # [kv_heads, quant_tokens, v_groups] dtype
    length: int
    group_size: int
    k_bits: int
    v_bits: int
    dtype: torch.dtype

    @property
    def num_kv_heads(self) -> int:
        return int(self.fp_k.shape[0])

    @property
    def head_dim(self) -> int:
        return int(self.fp_k.shape[2])

    @property
    def fp_tokens(self) -> int:
        return int(self.fp_positions.numel())

    @property
    def quant_tokens(self) -> int:
        return int(self.quant_positions.numel())


def _match_sorted(sorted_positions: torch.Tensor, positions: torch.Tensor):
    """Return ``(index, found)`` for each ``position`` in a sorted tensor."""
    if sorted_positions.numel() == 0:
        return (
            torch.zeros_like(positions, dtype=torch.long),
            torch.zeros(positions.shape, dtype=torch.bool),
        )
    index = torch.searchsorted(sorted_positions, positions)
    clamped = index.clamp(max=sorted_positions.numel() - 1)
    found = sorted_positions[clamped] == positions
    return clamped, found


def _gather_side_values(
    cache,
    row: int,
    side: str,
    positions: torch.Tensor,
    value_dtype: torch.dtype,
) -> torch.Tensor:
    """Gather one side's K or V values at explicit absolute positions.

    Sources are the FP pool, the recent FP window and the compacted quantised
    row (dequantised only for the requested positions).  This is the
    "scattered FP indices + FP/quantised dual format" part of the kernel read.
    """
    if side == "k":
        fp_row = cache.k_fp[row]
        quant_row = cache.k_rows[row]
        recent = cache.k_recent
        quant_len = int(cache.quant_len_k)
    elif side == "v":
        fp_row = cache.v_fp[row]
        quant_row = cache.v_rows[row]
        recent = cache.v_recent
        quant_len = int(cache.quant_len_v)
    else:
        raise ValueError(f"side must be 'k' or 'v', got {side!r}")

    heads, head_dim = int(cache.num_heads), int(cache.head_dim)
    count = int(positions.numel())
    out = torch.zeros(
        (heads, count, head_dim), dtype=value_dtype, device=cache.device
    )
    if count == 0:
        return out
    filled = torch.zeros(count, dtype=torch.bool, device=cache.device)

    # 1) scattered FP pool
    fp_index, fp_found = _match_sorted(fp_row.positions, positions)
    if bool(fp_found.any()):
        out[:, fp_found, :] = fp_row.values[:, fp_index[fp_found], :].to(value_dtype)
        filled |= fp_found

    # 2) recent FP window: contiguous positions [quant_len, length)
    if recent is not None and int(recent.shape[2]) > 0:
        recent_count = int(recent.shape[2])
        recent_mask = (
            (~filled)
            & (positions >= quant_len)
            & (positions < quant_len + recent_count)
        )
        if bool(recent_mask.any()):
            local = positions[recent_mask] - quant_len
            gathered = recent[row].index_select(1, local).to(value_dtype)
            out[:, recent_mask, :] = gathered
            filled |= recent_mask

    # 3) compacted quantised row: dequantise only the requested tokens
    remaining = ~filled
    if bool(remaining.any()):
        wanted = positions[remaining]
        quant_index, quant_found = _match_sorted(quant_row.positions, wanted)
        if not bool(quant_found.all()):
            missing = wanted[~quant_found].tolist()
            raise ValueError(
                f"row {row} {side}: positions {missing} are in no cache segment"
            )
        if side == "k":
            codes = quant_row.codes[:, :, quant_index]  # [H, D, m]
            group_ids = quant_row.group_ids[quant_index]
            scale = quant_row.scale.index_select(-1, group_ids)
            mn = quant_row.mn.index_select(-1, group_ids)
            values = (codes.to(torch.float16) * scale + mn).transpose(1, 2)
        else:
            codes = quant_row.codes[:, quant_index, :]  # [H, m, D]
            scale = quant_row.scale[:, quant_index, :]
            mn = quant_row.mn[:, quant_index, :]
            groups = head_dim // int(quant_row.group_size)
            data = codes.reshape(
                heads, int(quant_index.numel()), groups, int(quant_row.group_size)
            ).to(torch.float16)
            values = (data * scale.unsqueeze(-1) + mn.unsqueeze(-1)).reshape(
                heads, int(quant_index.numel()), head_dim
            )
        out[:, remaining, :] = values.to(value_dtype)
        filled |= remaining

    if not bool(filled.all()):
        raise AssertionError("kernel view gather left positions unfilled")
    return out


def build_kernel_view(
    cache, row: int, *, validate: bool = False
) -> KernelRowView:
    """Build the compact fused-kernel read layout for one batch row.

    Raises ``ValueError`` if K and V quantised pools do not share the same
    compacted position list.  In the static three-segment cache they always do
    (the same static protected set is removed from both sides and positions are
    appended in order), but a caller using an unsupported cache state should
    fall back to ``DualPoolCache.segments()``.
    """
    if cache.length < 1:
        raise ValueError("cache must have at least one token")
    value_dtype = cache.value_dtype
    joint_quant_len = min(int(cache.quant_len_k), int(cache.quant_len_v))
    k_row = cache.k_rows[row]
    v_row = cache.v_rows[row]

    v_positions = v_row.positions
    k_mask = k_row.positions < joint_quant_len
    k_subset_positions = k_row.positions[k_mask]
    if k_subset_positions.numel() != v_positions.numel() or not torch.equal(
        k_subset_positions, v_positions
    ):
        raise ValueError(
            "fused kernel view requires K/V quantised pools to share the same "
            "compacted positions; got K="
            f"{k_subset_positions.tolist()[:8]}... V={v_positions.tolist()[:8]}..."
        )
    quant_count = int(v_positions.numel())
    k_codes = k_row.codes[:, :, :quant_count]
    k_group_ids = k_row.group_ids[:quant_count]

    # Joint FP positions: FP on K (protected pool or recent) or FP on V.
    fp_parts: List[torch.Tensor] = []
    if cache.k_fp[row].num_tokens:
        fp_parts.append(cache.k_fp[row].positions)
    if cache.k_recent is not None and int(cache.k_recent.shape[2]) > 0:
        fp_parts.append(
            torch.arange(
                int(cache.quant_len_k),
                int(cache.length),
                dtype=torch.long,
                device=cache.device,
            )
        )
    if cache.v_fp[row].num_tokens:
        fp_parts.append(cache.v_fp[row].positions)
    if cache.v_recent is not None and int(cache.v_recent.shape[2]) > 0:
        fp_parts.append(
            torch.arange(
                int(cache.quant_len_v),
                int(cache.length),
                dtype=torch.long,
                device=cache.device,
            )
        )
    if fp_parts:
        fp_positions = torch.unique(torch.cat(fp_parts), sorted=True)
    else:
        fp_positions = torch.empty(0, dtype=torch.long, device=cache.device)

    if validate:
        covered = torch.unique(
            torch.cat([fp_positions, v_positions]), sorted=True
        )
        expected = torch.arange(
            int(cache.length), dtype=torch.long, device=cache.device
        )
        if covered.numel() != int(cache.length) or not torch.equal(covered, expected):
            raise AssertionError(
                "kernel view segments do not partition [0, length)"
            )
        if fp_positions.numel() and v_positions.numel():
            if bool(torch.isin(fp_positions, v_positions).any()):
                raise AssertionError("kernel view FP and quantised segments overlap")

    fp_k = _gather_side_values(cache, row, "k", fp_positions, value_dtype)
    fp_v = _gather_side_values(cache, row, "v", fp_positions, value_dtype)
    return KernelRowView(
        fp_k=fp_k,
        fp_v=fp_v,
        fp_positions=fp_positions,
        quant_positions=v_positions,
        k_codes=k_codes,
        k_scale=k_row.scale,
        k_mn=k_row.mn,
        k_group_ids=k_group_ids,
        v_codes=v_row.codes,
        v_scale=v_row.scale,
        v_mn=v_row.mn,
        length=int(cache.length),
        group_size=int(cache.group_size),
        k_bits=int(cache.k_bits),
        v_bits=int(cache.v_bits),
        dtype=value_dtype,
    )


# ---------------------------------------------------------------------------
# torch reference kernel
# ---------------------------------------------------------------------------


def _torch_row_attention(
    view: KernelRowView,
    query_row: torch.Tensor,
    *,
    attention_mask_row: Optional[torch.Tensor],
    scale: float,
    causal: bool,
    query_positions_row: Optional[torch.Tensor],
    block_size: int,
) -> torch.Tensor:
    """Chunked online-softmax attention over one row's compact view."""
    _, query_heads, query_len, head_dim = query_row.shape
    kv_heads = view.num_kv_heads
    if query_heads % kv_heads != 0:
        raise ValueError(
            f"query heads {query_heads} is not a multiple of KV heads {kv_heads}"
        )
    if head_dim != view.head_dim:
        raise ValueError("query head_dim does not match the kernel view")
    groups = query_heads // kv_heads
    key_length = view.length
    q_float = query_row.float()

    accumulator = torch.zeros(
        (1, query_heads, query_len, head_dim),
        dtype=torch.float32,
        device=query_row.device,
    )
    running_sum = torch.zeros(
        (1, query_heads, query_len),
        dtype=torch.float32,
        device=query_row.device,
    )
    running_max = torch.full(
        (1, query_heads, query_len),
        float("-inf"),
        dtype=torch.float32,
        device=query_row.device,
    )

    def _merge_chunk(
        positions: torch.Tensor,
        k_values: torch.Tensor,
        v_values: torch.Tensor,
    ) -> None:
        nonlocal accumulator, running_sum, running_max
        if positions.numel() == 0:
            return
        visible, bias = _mask_terms(
            attention_mask_row, positions.unsqueeze(0), query_len, key_length
        )
        if visible is None:
            visible = torch.ones(
                (1, 1, 1, int(positions.numel())),
                dtype=torch.bool,
                device=query_row.device,
            )
        if causal:
            if query_positions_row is None:
                raise ValueError("causal=True requires query_positions")
            key_positions = positions.unsqueeze(0).unsqueeze(0)  # [1,1,n]
            causal_visible = key_positions <= query_positions_row[:, :, None]
            visible = visible & causal_visible[:, None, :, :]
        k_rep = k_values.unsqueeze(0)
        v_rep = v_values.unsqueeze(0)
        k_rep = (
            k_rep[:, :, None, :, :]
            .expand(1, kv_heads, groups, int(positions.numel()), head_dim)
            .reshape(1, query_heads, int(positions.numel()), head_dim)
        )
        v_rep = (
            v_rep[:, :, None, :, :]
            .expand(1, kv_heads, groups, int(positions.numel()), head_dim)
            .reshape(1, query_heads, int(positions.numel()), head_dim)
        )
        logits = (
            torch.matmul(q_float, k_rep.float().transpose(2, 3)) * float(scale)
        )
        if bias is not None:
            logits = logits + bias
        logits = logits.masked_fill(~visible, float("-inf"))
        accumulator, running_sum, running_max = _merge_logits(
            accumulator, running_sum, running_max, logits, v_rep
        )

    # Segment order mirrors M5's segmented_attention: FP segment first, then
    # the quantised segment.  Each segment is tiled to BOUND the temporary
    # K/V tile and logits to ``block_size`` tokens.
    fp_count = view.fp_tokens
    for start in range(0, fp_count, block_size):
        end = min(start + block_size, fp_count)
        _merge_chunk(
            view.fp_positions[start:end],
            view.fp_k[:, start:end, :],
            view.fp_v[:, start:end, :],
        )

    quant_count = view.quant_tokens
    groups_v = head_dim // view.group_size
    for start in range(0, quant_count, block_size):
        end = min(start + block_size, quant_count)
        chunk = end - start
        positions = view.quant_positions[start:end]
        gids = view.k_group_ids[start:end]
        k_codes = view.k_codes[:, :, start:end]
        k_scale = view.k_scale.index_select(-1, gids)
        k_mn = view.k_mn.index_select(-1, gids)
        k_dequant = (k_codes.to(torch.float16) * k_scale + k_mn).transpose(1, 2)
        v_codes = view.v_codes[:, start:end, :]
        v_scale = view.v_scale[:, start:end, :]
        v_mn = view.v_mn[:, start:end, :]
        v_data = v_codes.reshape(
            kv_heads, chunk, groups_v, view.group_size
        ).to(torch.float16)
        v_dequant = (
            v_data * v_scale.unsqueeze(-1) + v_mn.unsqueeze(-1)
        ).reshape(kv_heads, chunk, head_dim)
        _merge_chunk(
            positions,
            k_dequant.to(view.dtype),
            v_dequant.to(view.dtype),
        )

    safe_sum = running_sum.clamp_min(1e-20)
    output = torch.where(
        running_sum[..., None] > 0,
        accumulator / safe_sum[..., None],
        torch.zeros_like(accumulator),
    )
    return output.to(view.dtype)


# ---------------------------------------------------------------------------
# public entry points
# ---------------------------------------------------------------------------


def _validate_query(query: torch.Tensor, cache) -> None:
    if query.dim() != 4:
        raise ValueError(
            f"query must be [batch, heads, query, head_dim], got {tuple(query.shape)}"
        )
    if query.shape[0] != int(cache.batch_size):
        raise ValueError("query batch does not match the cache batch")
    if query.shape[-1] != int(cache.head_dim):
        raise ValueError("query head_dim does not match the cache head_dim")
    if query.shape[1] % int(cache.num_heads) != 0:
        raise ValueError(
            f"query heads {query.shape[1]} is not a multiple of KV heads "
            f"{cache.num_heads}"
        )


def _mask_is_trivial(
    attention_mask: Optional[torch.Tensor], key_length: Optional[int] = None
) -> bool:
    """Whether ``attention_mask`` hides no cached token for a single query.

    Supported trivial forms:

    - ``None``;
    - 2D HF padding mask (0/1) whose relevant tail has no zeros;
    - 4D additive causal mask for a single query (``shape[-2] == 1``), as
      ``LlamaModel_KIVI`` builds when ``generate`` passes a 2D attention mask:
      with no padding every entry is 0 (allowed); masked entries are negative
      (-inf / min dtype).
    """
    if attention_mask is None:
        return True
    if attention_mask.dim() == 2:
        view = attention_mask
        if key_length is not None:
            if int(view.shape[-1]) < int(key_length):
                return False
            view = view[:, -int(key_length) :]
        return bool((view != 0).all())
    if attention_mask.dim() == 4:
        if int(attention_mask.shape[-2]) != 1:
            return False
        view = attention_mask
        if key_length is not None:
            if int(view.shape[-1]) < int(key_length):
                return False
            view = view[:, :, :, -int(key_length) :]
        if view.dtype == torch.bool:
            return bool(view.all())
        return bool((view == 0).all())
    return False


def fused_decode_attention(
    query: torch.Tensor,
    cache,
    *,
    kernel: str = "torch",
    attention_mask: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    causal: bool = False,
    query_positions: Optional[torch.Tensor] = None,
    block_size: int = 64,
    triton_block_n: int = 32,
    profiler=None,
) -> torch.Tensor:
    """Attention over the M5 dual-pool cache using the fused kernel layout.

    Args:
        query: ``[batch, query_heads, query_len, head_dim]``.
        cache: a :class:`kivi_sink.dual_pool_cache.DualPoolCache`.
        kernel: ``"torch"`` (chunked reference) or ``"triton"`` (GPU kernel).
        attention_mask: HF 2D ``[batch, key]`` or 4D mask.  The Triton path
            supports no mask, an all-visible 2D mask, or an all-zero 4D
            additive decode mask (HF ``generate`` with no padding); padded
            masks must use ``kernel="torch"``.
        causal / query_positions: same semantics as ``segmented_attention``.
        block_size: token tile size of the torch reference.
        profiler: optional :class:`kivi_sink.profiling.SectionProfiler`.

    Returns:
        ``[batch, query_heads, query_len, head_dim]`` attention output.
    """
    if kernel not in KERNEL_BACKENDS:
        raise ValueError(
            f"kernel must be one of {KERNEL_BACKENDS}, got {kernel!r}"
        )
    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    _validate_query(query, cache)
    if int(cache.length) < 1:
        raise ValueError("cache must have at least one token")
    scale_value = (
        float(query.shape[-1]) ** -0.5 if scale is None else float(scale)
    )
    if causal and query_positions is None:
        raise ValueError("causal=True requires query_positions")
    batch = int(query.shape[0])

    if kernel == "triton":
        if query.shape[2] != 1:
            raise ValueError("the Triton decode kernel supports query_len == 1")
        if not _mask_is_trivial(attention_mask, int(cache.length)):
            raise ValueError(
                "the Triton decode kernel supports only no mask, an "
                "all-visible 2D mask, or an all-zero 4D additive decode mask; "
                "use kernel='torch' for padded batches"
            )
        if causal:
            raise ValueError("the Triton decode kernel assumes decode visibility")
        if not query.is_cuda:
            raise RuntimeError("the Triton decode kernel requires a CUDA tensor")
        mask_row = None
    else:
        mask_row = attention_mask

    outputs = []
    with profile_section(profiler, "index_maintenance"):
        views = [build_kernel_view(cache, row) for row in range(batch)]
    with profile_section(profiler, "attention"):
        if kernel == "torch":
            for row, view in enumerate(views):
                row_mask = (
                    None if mask_row is None else mask_row[row : row + 1]
                )
                row_positions = (
                    None
                    if query_positions is None
                    else query_positions[row : row + 1]
                )
                outputs.append(
                    _torch_row_attention(
                        view,
                        query[row : row + 1],
                        attention_mask_row=row_mask,
                        scale=scale_value,
                        causal=causal,
                        query_positions_row=row_positions,
                        block_size=block_size,
                    )
                )
        else:
            from kivi_sink.triton_segmented import triton_segmented_attention

            for row, view in enumerate(views):
                outputs.append(
                    triton_segmented_attention(
                        view,
                        query[row : row + 1],
                        scale=scale_value,
                        block_n=triton_block_n,
                    )
                )
    if len(outputs) == 1:
        return outputs[0]
    return torch.cat(outputs, dim=0)


def fused_decode_step(
    cache,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    kernel: str = "torch",
    attention_mask: Optional[torch.Tensor] = None,
    block_size: int = 64,
    triton_block_n: int = 32,
    profiler=None,
) -> Tuple[torch.Tensor, Dict[str, int]]:
    """One decode step: ``append -> fused attention -> finalize_step``."""
    with profile_section(profiler, "index_maintenance"):
        cache.append(key, value)
    output = fused_decode_attention(
        query,
        cache,
        kernel=kernel,
        attention_mask=attention_mask,
        block_size=block_size,
        triton_block_n=triton_block_n,
        profiler=profiler,
    )
    with profile_section(profiler, "quantize_dequantize"):
        stats = cache.finalize_step()
    return output, stats


# ---------------------------------------------------------------------------
# cache state signatures (equivalence checks)
# ---------------------------------------------------------------------------


def _tensor_digest(tensor: Optional[torch.Tensor]) -> Optional[str]:
    if tensor is None:
        return None
    if tensor.numel() == 0:
        return "empty"
    flat = tensor.detach().to("cpu").contiguous().reshape(-1)
    if flat.dtype == torch.bool:
        flat = flat.to(torch.uint8)
    raw = flat.numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()[:16]


def cache_state_structure(cache) -> Dict[str, object]:
    """Structural KV-state layout, independent of tensor values.

    Two dual-pool caches produced by the same schedule must share:

    - length, K/V quantised lengths and recent-window shapes;
    - every row's quantised/FP position lists and K group ids;
    - head/group/bit configuration and storage tensor shapes.

    Tensor *values* are deliberately excluded: in fp16 teacher-forced decode
    tiny attention rounding differences propagate into the next step's
    projected K/V, so value digests can drift even when the logical cache state
    is identical.  Compare this structure strictly and keep the value digest
    (:func:`cache_state_signature`) as an informational check.
    """
    rows: List[Dict[str, object]] = []
    for row in range(int(cache.batch_size)):
        k_row = cache.k_rows[row]
        v_row = cache.v_rows[row]
        rows.append(
            {
                "k_quant_positions": k_row.positions.tolist(),
                "k_group_ids": k_row.group_ids.tolist(),
                "v_quant_positions": v_row.positions.tolist(),
                "k_fp_positions": cache.k_fp[row].positions.tolist(),
                "v_fp_positions": cache.v_fp[row].positions.tolist(),
                "k_codes_shape": list(k_row.codes.shape),
                "k_scale_shape": list(k_row.scale.shape),
                "k_mn_shape": list(k_row.mn.shape),
                "v_codes_shape": list(v_row.codes.shape),
                "v_scale_shape": list(v_row.scale.shape),
                "v_mn_shape": list(v_row.mn.shape),
                "k_fp_values_shape": list(cache.k_fp[row].values.shape),
                "v_fp_values_shape": list(cache.v_fp[row].values.shape),
            }
        )
    return {
        "batch_size": int(cache.batch_size),
        "length": int(cache.length),
        "quant_len_k": int(cache.quant_len_k),
        "quant_len_v": int(cache.quant_len_v),
        "num_heads": int(cache.num_heads),
        "head_dim": int(cache.head_dim),
        "group_size": int(cache.group_size),
        "k_bits": int(cache.k_bits),
        "v_bits": int(cache.v_bits),
        "k_recent_shape": (
            None if cache.k_recent is None else list(cache.k_recent.shape)
        ),
        "v_recent_shape": (
            None if cache.v_recent is None else list(cache.v_recent.shape)
        ),
        "rows": rows,
    }


def cache_state_signature(cache) -> Dict[str, object]:
    """Serialisable digest of every value/position in a ``DualPoolCache``."""
    rows: List[Dict[str, object]] = []
    for row in range(int(cache.batch_size)):
        k_row = cache.k_rows[row]
        v_row = cache.v_rows[row]
        rows.append(
            {
                "k_quant_positions": k_row.positions.tolist(),
                "k_group_ids": k_row.group_ids.tolist(),
                "v_quant_positions": v_row.positions.tolist(),
                "k_fp_positions": cache.k_fp[row].positions.tolist(),
                "v_fp_positions": cache.v_fp[row].positions.tolist(),
                "k_codes": _tensor_digest(k_row.codes),
                "k_scale": _tensor_digest(k_row.scale),
                "k_mn": _tensor_digest(k_row.mn),
                "k_fp_values": _tensor_digest(cache.k_fp[row].values),
                "v_codes": _tensor_digest(v_row.codes),
                "v_scale": _tensor_digest(v_row.scale),
                "v_mn": _tensor_digest(v_row.mn),
                "v_fp_values": _tensor_digest(cache.v_fp[row].values),
            }
        )
    return {
        "batch_size": int(cache.batch_size),
        "length": int(cache.length),
        "quant_len_k": int(cache.quant_len_k),
        "quant_len_v": int(cache.quant_len_v),
        "k_recent_shape": (
            None if cache.k_recent is None else list(cache.k_recent.shape)
        ),
        "v_recent_shape": (
            None if cache.v_recent is None else list(cache.v_recent.shape)
        ),
        "k_recent": _tensor_digest(cache.k_recent),
        "v_recent": _tensor_digest(cache.v_recent),
        "rows": rows,
    }


def signature_digest(signature: Optional[Dict[str, object]]) -> Optional[str]:
    if signature is None:
        return None
    encoded = json.dumps(signature, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def collect_cache_signatures(model) -> Dict[str, object]:
    """Digest the final ``m5_cache`` state of every layer on ``model``.

    Returns both a strict **structure** digest (positions/schedule/shapes,
    used for the equivalence gate) and an informational **value** digest
    (tensor bytes hashed; may drift with fp16 attention rounding in a
    teacher-forced loop).  ``combined`` keeps its original meaning as the
    value-digest aggregate.
    """
    layers = []
    value_digests = []
    structure_digests = []
    try:
        module_layers = list(model.model.layers)
    except AttributeError:
        module_layers = []
    for index, layer in enumerate(module_layers):
        cache = getattr(layer.self_attn, "m5_cache", None)
        if cache is None:
            layers.append(
                {
                    "layer": index,
                    "present": False,
                    "digest": None,
                    "structure_digest": None,
                }
            )
            value_digests.append(None)
            structure_digests.append(None)
            continue
        structure_digest = signature_digest(cache_state_structure(cache))
        value_digest = signature_digest(cache_state_signature(cache))
        layers.append(
            {
                "layer": index,
                "present": True,
                "digest": value_digest,
                "structure_digest": structure_digest,
                "length": int(cache.length),
                "quant_len_k": int(cache.quant_len_k),
                "quant_len_v": int(cache.quant_len_v),
            }
        )
        value_digests.append(value_digest)
        structure_digests.append(structure_digest)
    present = [digest for digest in value_digests if digest is not None]
    combined = hashlib.sha256(
        json.dumps(value_digests, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    structure_combined = hashlib.sha256(
        json.dumps(structure_digests, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "num_layers": len(module_layers),
        "num_with_cache": len(present),
        "combined": combined,
        "structure_combined": structure_combined,
        "layers": layers,
    }
