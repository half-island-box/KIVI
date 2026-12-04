# coding=utf-8
"""Segmented attention over the logical dual-pool cache (M5).

The M2/M3 prototype materialises one dense read tensor
``[quantised-with-FP-overwrites, recent FP window]`` and runs a single softmax.
M5 keeps the FP and quantised segments separate and merges them with an *online
softmax*: each segment produces its own float32 logits, part, running maximum
and running sum, and the merge keeps ``m = max(m, m_seg)`` while rescaling the
previous accumulator.  This is mathematically identical to the dense softmax and
is the operation a segmented kernel would implement.

Positions are explicit.  Each :class:`Segment` carries absolute token
positions, so segment order never matters: causal masking and the HF attention
mask are applied by position.  This is what lets the quantised pool be stored
compacted, with protected tokens living in a separate FP pool.

The module is pure PyTorch with no model imports.  ``repeat_kv`` handles GQA; the
caller passes KV-head tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from kivi_sink.attention_stats import repeat_kv

__all__ = [
    "Segment",
    "segment_to_dense",
    "segmented_attention",
]


@dataclass
class Segment:
    """A set of K/V tokens with explicit absolute positions.

    Args:
        values: ``[batch, kv_heads, tokens, head_dim]``.
        positions: ``[batch, tokens]`` absolute cache positions; ignored where
            ``mask`` is ``False`` (``-1`` is the usual padding value).
        mask: ``[batch, tokens]`` boolean validity mask.
    """

    values: torch.Tensor
    positions: torch.Tensor
    mask: torch.Tensor

    def __post_init__(self) -> None:
        if self.values.dim() != 4:
            raise ValueError(
                "values must be [batch, heads, tokens, head_dim], got "
                f"{tuple(self.values.shape)}"
            )
        if self.positions.dim() != 2 or self.mask.dim() != 2:
            raise ValueError(
                "positions and mask must be [batch, tokens], got "
                f"{tuple(self.positions.shape)} and {tuple(self.mask.shape)}"
            )
        if self.positions.shape != self.mask.shape:
            raise ValueError(
                f"positions {tuple(self.positions.shape)} and mask "
                f"{tuple(self.mask.shape)} must match"
            )
        if self.positions.shape[0] != self.values.shape[0]:
            raise ValueError("positions batch does not match values batch")
        if self.positions.shape[1] != self.values.shape[2]:
            raise ValueError("positions tokens do not match values tokens")
        if self.mask.dtype != torch.bool:
            raise ValueError(f"mask must be bool, got {self.mask.dtype}")

    @property
    def batch_size(self) -> int:
        return int(self.values.shape[0])

    @property
    def num_heads(self) -> int:
        return int(self.values.shape[1])

    @property
    def num_tokens(self) -> int:
        return int(self.values.shape[2])

    @property
    def head_dim(self) -> int:
        return int(self.values.shape[3])

    @property
    def empty(self) -> bool:
        return self.num_tokens == 0 or not bool(self.mask.any())

    @property
    def dtype(self) -> torch.dtype:
        return self.values.dtype


def _mask_terms(
    attention_mask: Optional[torch.Tensor],
    positions: torch.Tensor,
    query_len: int,
    key_length: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Turn an HF 2D/4D attention mask into per-token visibility or logit bias.

    The dense prototype slices the *last* ``key_length`` mask entries; M5
    gathers by absolute position from the same tail, so a mask that is longer
    than the logical cache still matches.

    Returns ``(visible [B, 1, 1, N] bool | None, bias [B, 1, Q, N] | None)``.
    """
    if attention_mask is None:
        return None, None
    positional = positions.clamp(min=0, max=max(key_length - 1, 0))
    if attention_mask.dim() == 2:
        mask_key_len = int(attention_mask.shape[-1])
        if mask_key_len < key_length:
            raise ValueError(
                f"2D attention mask has {mask_key_len} keys, expected at least "
                f"key_length={key_length}"
            )
        valid = attention_mask[:, -key_length:].to(torch.bool)
        gathered = torch.gather(valid, 1, positional)
        gathered = gathered & (positions >= 0) & (positions < key_length)
        return gathered[:, None, None, :], None
    if attention_mask.dim() == 4:
        mask_key_len = int(attention_mask.shape[-1])
        if mask_key_len < key_length:
            raise ValueError(
                f"4D attention mask has {mask_key_len} keys, expected at least "
                f"key_length={key_length}"
            )
        query_axis = int(attention_mask.shape[-2])
        bias = attention_mask[
            :, :, max(query_axis - query_len, 0) :, -key_length:
        ]
        batch, _, q_rows, _ = bias.shape
        index = positional[:, None, None, :].expand(batch, 1, q_rows, -1)
        gathered = torch.gather(bias, 3, index)
        invalid = (positions < 0) | (positions >= key_length)
        gathered = gathered.masked_fill(invalid[:, None, None, :], float("-inf"))
        return None, gathered.to(torch.float32)
    raise ValueError(
        "attention_mask must be 2D [batch, key] or 4D "
        f"[batch, 1, query, key], got {tuple(attention_mask.shape)}"
    )


def _segment_logits(
    query: torch.Tensor,
    key: Segment,
    query_positions: Optional[torch.Tensor],
    causal: bool,
    visible_extra: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    scale: float,
) -> torch.Tensor:
    """Float32 logits ``[B, Hq, Q, N]`` with invisible keys set to -inf."""
    if key.num_tokens == 0:
        return query.new_empty(
            (query.shape[0], query.shape[1], query.shape[2], 0), dtype=torch.float32
        )
    values = repeat_kv(key.values, query.shape[1] // key.num_heads)
    logits = torch.matmul(
        query.float(), values.float().transpose(2, 3)
    ) * float(scale)
    visible = key.mask[:, None, None, :]  # [B, 1, 1, N]
    if causal:
        if query_positions is None:
            raise ValueError("causal=True requires query_positions")
        key_positions = key.positions[:, None, :]  # [B, 1, N]
        causal_visible = key_positions <= query_positions[:, :, None]  # [B, Q, N]
        visible = visible & causal_visible[:, None, :, :]
    if visible_extra is not None:
        visible = visible & visible_extra
    if bias is not None:
        logits = logits + bias
    return logits.masked_fill(~visible, float("-inf"))


def _merge_logits(
    acc: torch.Tensor,
    running_sum: torch.Tensor,
    running_max: torch.Tensor,
    logits: torch.Tensor,
    values: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge one segment into the online-softmax accumulator."""
    if logits.shape[-1] == 0:
        return acc, running_sum, running_max
    segment_max = logits.max(dim=-1).values
    valid = torch.isfinite(segment_max)
    safe_max = torch.where(valid, segment_max, torch.zeros_like(segment_max))
    weights = torch.exp(logits - safe_max[..., None])
    segment_sum = weights.sum(dim=-1)
    segment_acc = torch.matmul(weights, values.float())

    new_max = torch.where(valid, torch.maximum(running_max, safe_max), running_max)
    alpha = torch.where(valid, torch.exp(running_max - new_max), torch.ones_like(new_max))
    beta = torch.where(valid, torch.exp(safe_max - new_max), torch.zeros_like(new_max))
    new_sum = running_sum * alpha + segment_sum * beta
    new_acc = acc * alpha[..., None] + segment_acc * beta[..., None]
    return new_acc, new_sum, new_max


def segmented_attention(
    query: torch.Tensor,
    fp_key: Segment,
    fp_value: Segment,
    quant_key: Segment,
    quant_value: Segment,
    *,
    query_positions: Optional[torch.Tensor] = None,
    causal: bool = False,
    attention_mask: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    return_probabilities: bool = False,
    key_length: Optional[int] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Attention over a FP segment and a dequantised segment.

    Args:
        query: ``[batch, query_heads, query_len, head_dim]``.
        fp_key / fp_value: FP segment (protected pool + recent window).
        quant_key / quant_value: dequantised quantised pool.
        query_positions: ``[batch, query_len]`` absolute query positions.
            Required for ``causal=True``; otherwise unused.
        causal: apply ``key_position <= query_position``.
        attention_mask: HF 2D ``[batch, key]`` or 4D
            ``[batch, 1, query, key]`` mask.  It is applied by absolute
            position, so it composes with the compacted segments.
        scale: logit scale; defaults to ``head_dim ** -0.5``.
        return_probabilities: also return dense ``[B, Hq, Q, key_length]``
            probabilities (used by the M4 score accumulator).
        key_length: dense key axis length for the returned probabilities.

    Returns:
        ``(output [B, Hq, Q, head_dim], probabilities or None)``.
    """
    if query.dim() != 4:
        raise ValueError(
            f"query must be [batch, heads, query, head_dim], got {tuple(query.shape)}"
        )
    if fp_key.num_heads != quant_key.num_heads:
        raise ValueError("FP and quantised segments have different KV head counts")
    if fp_key.head_dim != query.shape[-1] or quant_key.head_dim != query.shape[-1]:
        raise ValueError("segment head_dim does not match query head_dim")
    if query.shape[1] % fp_key.num_heads != 0:
        raise ValueError(
            f"query heads {query.shape[1]} is not a multiple of KV heads "
            f"{fp_key.num_heads}"
        )
    if fp_key.batch_size != query.shape[0] or quant_key.batch_size != query.shape[0]:
        raise ValueError("segment batch does not match query batch")
    if fp_key.positions.shape != fp_value.positions.shape or not torch.equal(
        fp_key.mask, fp_value.mask
    ):
        raise ValueError("FP key/value segment shapes are inconsistent")
    if quant_key.positions.shape != quant_value.positions.shape or not torch.equal(
        quant_key.mask, quant_value.mask
    ):
        raise ValueError("quantised key/value segment shapes are inconsistent")
    if fp_value.num_heads != fp_key.num_heads or quant_value.num_heads != quant_key.num_heads:
        raise ValueError("key and value segment head counts must match")
    if fp_value.num_tokens != fp_key.num_tokens or quant_value.num_tokens != quant_key.num_tokens:
        raise ValueError("key and value segment token counts must match")

    batch, query_heads, query_len, head_dim = query.shape
    scale = head_dim ** -0.5 if scale is None else float(scale)

    # Dense probabilities need a concrete key axis.  Derive it from positions
    # when the caller does not know the logical length.
    if key_length is None:
        max_position = -1
        for segment in (fp_key, quant_key):
            if segment.num_tokens and bool(segment.mask.any()):
                max_position = max(
                    max_position, int(segment.positions[segment.mask].max())
                )
        key_length = max_position + 1
    key_length = int(key_length)

    visible_fp, bias_fp = _mask_terms(
        attention_mask, fp_key.positions, query_len, key_length
    )
    visible_quant, bias_quant = _mask_terms(
        attention_mask, quant_key.positions, query_len, key_length
    )

    fp_logits = _segment_logits(
        query, fp_key, query_positions, causal, visible_fp, bias_fp, scale
    )
    quant_logits = _segment_logits(
        query, quant_key, query_positions, causal, visible_quant, bias_quant, scale
    )

    accumulator = torch.zeros(
        (batch, query_heads, query_len, head_dim),
        dtype=torch.float32,
        device=query.device,
    )
    running_sum = torch.zeros(
        (batch, query_heads, query_len),
        dtype=torch.float32,
        device=query.device,
    )
    running_max = torch.full(
        (batch, query_heads, query_len),
        float("-inf"),
        dtype=torch.float32,
        device=query.device,
    )
    group_rep = query_heads // fp_key.num_heads
    accumulator, running_sum, running_max = _merge_logits(
        accumulator,
        running_sum,
        running_max,
        fp_logits,
        repeat_kv(fp_value.values, group_rep),
    )
    accumulator, running_sum, running_max = _merge_logits(
        accumulator,
        running_sum,
        running_max,
        quant_logits,
        repeat_kv(quant_value.values, group_rep),
    )

    safe_sum = running_sum.clamp_min(1e-20)
    output = torch.where(
        running_sum[..., None] > 0,
        accumulator / safe_sum[..., None],
        torch.zeros_like(accumulator),
    )
    output = output.to(fp_value.values.dtype)

    probabilities = None
    if return_probabilities:
        if key_length < 1:
            raise ValueError("return_probabilities requires key_length >= 1")
        probabilities = torch.zeros(
            (batch, query_heads, query_len, key_length),
            dtype=torch.float32,
            device=query.device,
        )
        for logits, segment in ((fp_logits, fp_key), (quant_logits, quant_key)):
            if logits.shape[-1] == 0:
                continue
            weights = torch.exp(logits - running_max[..., None]) / safe_sum[..., None]
            weights = torch.where(
                running_sum[..., None] > 0, weights, torch.zeros_like(weights)
            )
            index = segment.positions.clamp(min=0, max=key_length - 1)
            index = index[:, None, None, :].expand(
                batch, query_heads, query_len, segment.num_tokens
            )
            weights = weights.masked_fill(~segment.mask[:, None, None, :], 0.0)
            probabilities.scatter_add_(3, index, weights)
    return output, probabilities


def segment_to_dense(segment: Segment, length: int) -> torch.Tensor:
    """Scatter a segment's values into a dense ``[B, H, length, D]`` tensor.

    Positions that are invalid in the segment are left at zero.  This helper is
    used by the reference tests and by the M5 validation script; the runtime
    path never densifies.
    """
    batch, heads, _, head_dim = segment.values.shape
    dense = torch.zeros(
        (batch, heads, length, head_dim),
        dtype=segment.values.dtype,
        device=segment.values.device,
    )
    for row in range(batch):
        valid = segment.mask[row]
        if not bool(valid.any()):
            continue
        positions = segment.positions[row][valid]
        if int(positions.min()) < 0 or int(positions.max()) >= length:
            raise ValueError("segment position falls outside the dense length")
        dense[row, :, positions, :] = segment.values[row, :, valid, :]
    return dense
