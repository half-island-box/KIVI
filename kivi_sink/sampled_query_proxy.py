# coding=utf-8
"""Sampled-query attention proxy for flash-compatible sink calibration.

The exact token sink score averages attention probabilities over *all* prefill
queries, which requires materialising the ``[heads, T, T]`` causal attention
matrix (the ``exact`` mode in M1).  This module keeps the exact definition and
attention math unchanged and only replaces "average over every query" with
"average over a small deterministic subset of queries":

    scores_i = (1 / |S|) * sum_{q in S} mean_h softmax_j(q_q . k_j / sqrt(d))

Each sampled query row is still computed exactly over all keys (causal-masked),
so no attention weights need to be returned by flash attention / SDPA.  Only
post-RoPE ``Q`` and ``K`` are required; they already exist inside the attention
forward before the flash-attention call.  Cost and memory are linear in ``T``
instead of quadratic.

See ``docs/sampled_query_proxy.md`` for the full design and rollout plan.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from kivi_sink.attention_stats import repeat_kv, select_query_count

__all__ = [
    "QUERY_SAMPLE_MODES",
    "apply_rope_qk",
    "sample_query_positions",
    "sampled_query_attention_scores",
]

QUERY_SAMPLE_MODES = ("stratified", "last", "random")


def _validate_common(seq_len: int, num_queries: int, query_fraction: float) -> None:
    if not isinstance(seq_len, int) or isinstance(seq_len, bool) or seq_len < 1:
        raise ValueError(f"seq_len must be a positive int, got {seq_len}")
    if (
        not isinstance(num_queries, int)
        or isinstance(num_queries, bool)
        or num_queries < 1
    ):
        raise ValueError(f"num_queries must be a positive int, got {num_queries}")
    if not (0.0 < float(query_fraction) <= 1.0):
        raise ValueError(f"query_fraction must be in (0, 1], got {query_fraction}")


def sample_query_positions(
    seq_len: int,
    num_queries: int = 16,
    query_fraction: float = 0.25,
    mode: str = "stratified",
    seed: int = 0,
) -> torch.Tensor:
    """Choose the query positions used by the sampled-query proxy.

    The query window is the last ``ceil(seq_len * query_fraction)`` positions,
    matching :func:`kivi_sink.attention_stats.causal_attention_mass`.

    Args:
        seq_len: number of valid tokens in the sequence.
        num_queries: desired sample size ``s``.
        query_fraction: fraction of the *last* queries that form the window.
        mode: ``stratified`` (deterministic evenly spaced positions), ``last``
            (the last query only) or ``random`` (deterministic local RNG).
        seed: local seed for ``mode='random'``; the global RNG is untouched.

    Returns:
        Sorted 1-D ``torch.long`` tensor of absolute positions in
        ``[0, seq_len)``.
    """
    _validate_common(seq_len, num_queries, query_fraction)
    if mode not in QUERY_SAMPLE_MODES:
        raise ValueError(
            f"mode must be one of {QUERY_SAMPLE_MODES}, got {mode!r}"
        )
    window = select_query_count(seq_len, float(query_fraction))
    start = seq_len - window
    if mode == "last":
        return torch.tensor([seq_len - 1], dtype=torch.long)
    if num_queries >= window:
        return torch.arange(start, seq_len, dtype=torch.long)
    if mode == "random":
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        order = torch.randperm(window, generator=generator)[:num_queries]
        return torch.sort(order + start).values
    # stratified: deterministic evenly spaced positions including both ends
    if num_queries == 1:
        return torch.tensor([seq_len - 1], dtype=torch.long)
    offsets = [
        (k * (window - 1)) // (num_queries - 1) for k in range(num_queries)
    ]
    unique = sorted(set(start + offset for offset in offsets))
    return torch.tensor(unique, dtype=torch.long)


def apply_rope_qk(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply HF-style RoPE to ``query`` and ``key``.

    ``cos`` / ``sin`` are accepted as ``[B, T, head_dim]`` (transformers 4.43
    rotary embedding output), ``[B, 1, T, head_dim]`` or ``[T, head_dim]``.
    The rotation matches ``transformers.models.llama.modeling_llama``.
    """

    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def _expand(tensor: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        if tensor.dim() == 2:
            tensor = tensor.unsqueeze(0).unsqueeze(1)
        elif tensor.dim() == 3:
            tensor = tensor.unsqueeze(1)
        elif tensor.dim() != 4:
            raise ValueError(
                f"cos/sin must be 2D, 3D or 4D, got {tuple(tensor.shape)}"
            )
        return tensor.to(device=like.device, dtype=like.dtype)

    cos_q = _expand(cos, query)
    sin_q = _expand(sin, query)
    cos_k = _expand(cos, key)
    sin_k = _expand(sin, key)
    q_embed = query * cos_q + _rotate_half(query) * sin_q
    k_embed = key * cos_k + _rotate_half(key) * sin_k
    return q_embed, k_embed


def _repeat_kv(key_row: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Repeat ``[Hkv, T, d]`` to ``[Hq, T, d]`` (GQA)."""
    num_kv_heads = key_row.shape[0]
    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"query heads {num_heads} must be a multiple of KV heads "
            f"{num_kv_heads}"
        )
    if num_heads == num_kv_heads:
        return key_row
    return repeat_kv(key_row.unsqueeze(0), num_heads // num_kv_heads).squeeze(0)


def _masked_softmax(logits: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
    """Softmax over the last dim with ``-inf`` entries; all-masked rows -> 0."""
    masked = logits.masked_fill(~visible, float("-inf"))
    row_max = masked.max(dim=-1).values
    finite = torch.isfinite(row_max)
    safe_max = torch.where(finite, row_max, torch.zeros_like(row_max))
    weights = torch.where(
        finite.unsqueeze(-1),
        torch.exp(masked - safe_max.unsqueeze(-1)),
        torch.zeros_like(masked),
    )
    denom = weights.sum(dim=-1, keepdim=True)
    return torch.where(
        finite.unsqueeze(-1) & (denom > 0),
        weights / denom.clamp_min(1e-20),
        torch.zeros_like(weights),
    )


def _query_mass_row(
    query_row: torch.Tensor,
    key_row: torch.Tensor,
    key_positions: torch.Tensor,
    visible_keys: torch.Tensor,
    query_index: int,
    query_position: int,
    chunk_size: Optional[int],
) -> torch.Tensor:
    """Attention mass over keys for one query row, averaged over heads.

    Args:
        query_row: ``[Hq, T, d]`` post-RoPE queries.
        key_row: ``[Hq, T, d]`` post-RoPE keys (KV heads repeated).
        key_positions: ``[T]`` absolute key positions.
        visible_keys: ``[T]`` bool validity mask for keys.
        query_index: sequence index of the sampled query.
        query_position: absolute position of the sampled query.
        chunk_size: optional key-axis chunk size for lower peak memory.

    Returns:
        ``[T]`` float32 attention mass averaged over query heads.
    """
    num_heads, seq_len, head_dim = query_row.shape
    scale = 1.0 / math.sqrt(head_dim)
    q = query_row[:, query_index, :].float()  # [Hq, d]
    causal_visible = key_positions <= query_position
    visible = visible_keys & causal_visible

    if chunk_size is None or chunk_size >= seq_len:
        key = key_row.float()
        logits = torch.matmul(q.unsqueeze(1), key.transpose(1, 2)).squeeze(1) * scale
        probs = _masked_softmax(logits, visible.unsqueeze(0))
        return probs.mean(dim=0)

    chunk_size = int(chunk_size)
    # Pass 1: per-head running max and normaliser over key chunks.
    running_max = torch.full(
        (num_heads,), float("-inf"), dtype=torch.float32, device=q.device
    )
    running_sum = torch.zeros(num_heads, dtype=torch.float32, device=q.device)
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        key_block = key_row[:, start:end, :].float()
        logits = (
            torch.matmul(q.unsqueeze(1), key_block.transpose(1, 2)).squeeze(1)
            * scale
        )
        block_visible = visible[start:end].unsqueeze(0)
        logits = logits.masked_fill(~block_visible, float("-inf"))
        block_max = logits.max(dim=-1).values
        valid = torch.isfinite(block_max)
        safe_block_max = torch.where(valid, block_max, torch.zeros_like(block_max))
        new_max = torch.where(
            valid, torch.maximum(running_max, safe_block_max), running_max
        )
        alpha = torch.where(
            torch.isfinite(running_max),
            torch.exp(running_max - new_max),
            torch.zeros_like(running_max),
        )
        beta = torch.where(
            valid, torch.exp(safe_block_max - new_max), torch.zeros_like(new_max)
        )
        weights = torch.where(
            valid.unsqueeze(-1),
            torch.exp(logits - safe_block_max.unsqueeze(-1)),
            torch.zeros_like(logits),
        )
        running_sum = running_sum * alpha + weights.sum(dim=-1) * beta
        running_max = new_max

    safe_max = torch.where(
        torch.isfinite(running_max), running_max, torch.zeros_like(running_max)
    )
    safe_sum = running_sum.clamp_min(1e-20)
    has_mass = torch.isfinite(running_max) & (running_sum > 0)
    scores = torch.zeros(seq_len, dtype=torch.float32, device=q.device)
    # Pass 2: normalised probabilities per chunk, averaged over heads.
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        key_block = key_row[:, start:end, :].float()
        logits = (
            torch.matmul(q.unsqueeze(1), key_block.transpose(1, 2)).squeeze(1)
            * scale
        )
        block_visible = visible[start:end].unsqueeze(0)
        logits = logits.masked_fill(~block_visible, float("-inf"))
        weights = torch.where(
            has_mass.unsqueeze(-1),
            torch.exp(logits - safe_max.unsqueeze(-1)),
            torch.zeros_like(logits),
        )
        probs = weights / safe_sum.unsqueeze(-1)
        scores[start:end] = probs.mean(dim=0)
    return scores


def sampled_query_attention_scores(
    query: torch.Tensor,
    key: torch.Tensor,
    query_positions: torch.Tensor,
    *,
    valid_mask: Optional[torch.Tensor] = None,
    num_queries: int = 16,
    query_fraction: float = 0.25,
    mode: str = "stratified",
    seed: int = 0,
    chunk_size: Optional[int] = None,
) -> torch.Tensor:
    """Flash-compatible token sink scores from sampled query attention rows.

    Args:
        query: ``[B, Hq, T, d]`` post-RoPE queries.
        key: ``[B, Hkv, T, d]`` post-RoPE keys.
        query_positions: ``[B, T]`` absolute positions of query/key tokens
            (prefill self-attention has the same layout for both).
        valid_mask: optional ``[B, T]`` bool mask of valid tokens.
        num_queries: sample size ``s`` per sequence.
        query_fraction: fraction of the last valid queries forming the window.
        mode: ``stratified`` / ``last`` / ``random`` (see
            :func:`sample_query_positions`).
        seed: local seed for ``mode='random'``.
        chunk_size: optional key-axis chunk size for lower peak memory.

    Returns:
        ``[B, T]`` float32 scores.  Invalid positions are zero; each valid row
        sums to one (for non-empty sequences) and matches
        :func:`kivi_sink.attention_stats.causal_attention_mass` when every query
        in the window is sampled.
    """
    if query.dim() != 4 or key.dim() != 4:
        raise ValueError(
            "query and key must be [B, H, T, d] tensors, got "
            f"{tuple(query.shape)} and {tuple(key.shape)}"
        )
    if query.shape[0] != key.shape[0]:
        raise ValueError("query and key must share the batch size")
    if query.shape[-1] != key.shape[-1]:
        raise ValueError("query and key head_dim must match")
    if query.shape[-2] != key.shape[-2]:
        raise ValueError(
            "query and key sequence lengths must match, got "
            f"{query.shape[-2]} and {key.shape[-2]}"
        )
    batch, num_heads, seq_len, _ = query.shape
    if query_positions.dim() == 1:
        query_positions = query_positions.unsqueeze(0)
    if query_positions.shape == (1, seq_len) and batch > 1:
        query_positions = query_positions.expand(batch, seq_len)
    if query_positions.shape != (batch, seq_len):
        raise ValueError(
            f"query_positions must be [{batch}, {seq_len}], got "
            f"{tuple(query_positions.shape)}"
        )
    if valid_mask is not None:
        if valid_mask.dim() == 1:
            valid_mask = valid_mask.unsqueeze(0)
        if valid_mask.shape == (1, seq_len) and batch > 1:
            valid_mask = valid_mask.expand(batch, seq_len)
        if valid_mask.shape != (batch, seq_len):
            raise ValueError(
                f"valid_mask must be [{batch}, {seq_len}], got "
                f"{tuple(valid_mask.shape)}"
            )
        valid_mask = valid_mask.to(torch.bool)

    scores = torch.zeros(
        (batch, seq_len), dtype=torch.float32, device=query.device
    )
    for row in range(batch):
        if valid_mask is None:
            valid_indices = torch.arange(seq_len, dtype=torch.long)
        else:
            valid_indices = torch.nonzero(valid_mask[row], as_tuple=False).flatten()
        valid_len = int(valid_indices.numel())
        if valid_len == 0:
            continue
        relative = sample_query_positions(
            valid_len,
            num_queries=num_queries,
            query_fraction=query_fraction,
            mode=mode,
            seed=int(seed) + row,
        )
        chosen = valid_indices.to(relative.device)[relative]
        key_row = _repeat_kv(key[row].float(), num_heads)
        query_row = query[row].float()
        key_positions = query_positions[row].to(query.device)
        visible_keys = (
            torch.ones(seq_len, dtype=torch.bool, device=query.device)
            if valid_mask is None
            else valid_mask[row].to(query.device)
        )
        row_scores = torch.zeros(seq_len, dtype=torch.float32, device=query.device)
        for index in chosen:
            query_index = int(index)
            row_scores += _query_mass_row(
                query_row,
                key_row,
                key_positions,
                visible_keys,
                query_index,
                int(key_positions[query_index]),
                chunk_size,
            )
        scores[row] = row_scores / float(len(chosen))
    return scores
