# coding=utf-8
"""Fake-quant KIVI attention prototype (M2).

This module replaces a layer's ``self_attn.forward`` with a plain-PyTorch
attention that reproduces the KIVI cache schedule *numerically* without the
CUDA kernels:

- prefill attention reads the freshly projected full-precision K/V (as KIVI
  does); the cache is then built with K quantised up to the last
  ``residual_length`` boundary and V quantised up to the last
  ``residual_length`` tokens;
- decode attention reads a fake-quantised cache: K/V groups that KIVI would
  have packed are replaced by ``fake_quantize_*`` values, while the recent FP
  window and the selected protected tokens stay full precision;
- protected tokens are selected **online at prefill** by
  :mod:`kivi_sink.selection` (attention, key-norm proxy, oracle or random).

Nothing here is imported by ``models/``.  The runner calls
:func:`enable_fake_quant`, which monkeypatches each attention instance, so the
real KIVI path and its ``use_flash`` assertion are untouched.

The cache tuple is prototype-local (not the 9/11-tuple KIVI cache)::

    (k_quant, k_full, v_quant, v_full, k_prot, v_prot,
     protect_idx, protect_mask, kv_seq_len)

``kv_seq_len`` stays last so ``LlamaModel_KIVI.forward`` can read
``past_key_values[0][-1]`` unchanged.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from types import MethodType
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from kivi_sink.attention_stats import (
    attention_mass_from_weights,
    key_norm_scores,
    repeat_kv,
    select_query_count,
)
from kivi_sink.decode_policy import DecodePolicyConfig, normalize_policy
from kivi_sink.dual_pool_cache import DualPoolCache, dynamic_overlay_from_tracker
from kivi_sink.dynamic_slots import DynamicSlotTracker
from kivi_sink.fake_quant import fake_quantize_k, fake_quantize_v
from kivi_sink.metrics import DecodeMetrics
from kivi_sink.segmented_attention import segmented_attention
from kivi_sink.selection import (
    SELECTION_MODES,
    TokenSelection,
    oracle_token_scores,
    select_tokens,
)

__all__ = [
    "LayerOptions",
    "collect_last_stats",
    "disable_fake_quant",
    "enable_fake_quant",
    "fake_quant_attention_forward",
]

FAKE_CACHE_LEN = 9
_K_QUANT, _K_FULL, _V_QUANT, _V_FULL = 0, 1, 2, 3
_K_PROT, _V_PROT, _PROT_IDX, _PROT_MASK, _SEQ_LEN = 4, 5, 6, 7, 8


# 每层的选项
@dataclass
class LayerOptions:
    """Per-layer selection and simulation options."""

    budget: int = 0 # 高精度预算
    force_prefix: int = 0 # 强制保留前缀
    mode: str = "attention"
    query_fraction: float = 0.25 # 用最后多少比例 query 算分数
    seed: int = 0
    offset: int = 0 # fixed_window 模式的绝对起始位置
    collect_scores: bool = False
    collect_error: bool = False
    # M3 static top-k ablation: residual positions frozen on calibration.
    static_positions: Optional[Sequence[int]] = None
    # M3 long-context prefill: chunk the eager attention over queries to cap
    # the [B, heads, q, T] score tensor (0 disables chunking).
    prefill_chunk: int = 0
    # M5 logical dual-pool cache: keep the FP protected pool, quantised codes and
    # recent window as separate segments and merge them with segmented
    # attention.  Off by default so M3/M4 numerics are untouched.
    dual_pool: bool = False
    # M4 decode-time delayed quantization.  ``decode_policy=None`` keeps the
    # M3 behaviour exactly: no observation buffer, no dynamic slots.
    decode_policy: Optional[str] = None
    decode_slots: int = 0
    decode_obs_window: Optional[int] = None
    decode_threshold: float = 0.0
    decode_score_mode: str = "attention"
    decode_score_decay: float = 1.0
    decode_reorder_every: int = 0

    def decode_config(self, residual_length: int) -> Optional[DecodePolicyConfig]:
        """Resolve the M4 config, or ``None`` when the policy is disabled."""
        policy = normalize_policy(self.decode_policy)
        if policy is None:
            return None
        return DecodePolicyConfig(
            policy=policy,
            score_mode=self.decode_score_mode,
            obs_window=self.decode_obs_window,
            capacity=self.decode_slots,
            threshold=self.decode_threshold,
            score_decay=self.decode_score_decay,
            reorder_every=self.decode_reorder_every,
        ).validate(residual_length=residual_length)

    def validate(self) -> "LayerOptions":
        if not isinstance(self.dual_pool, bool):
            raise ValueError(f"dual_pool must be a bool, got {self.dual_pool!r}")
        if self.budget < 0:
            raise ValueError(f"budget must be >= 0, got {self.budget}")
        if self.force_prefix < 0:
            raise ValueError(f"force_prefix must be >= 0, got {self.force_prefix}")
        if self.force_prefix > self.budget:
            raise ValueError(
                f"force_prefix={self.force_prefix} exceeds budget={self.budget}"
            )
        if self.mode not in SELECTION_MODES:
            raise ValueError(
                f"mode must be one of {SELECTION_MODES}, got {self.mode!r}"
            )
        if self.offset < 0:
            raise ValueError(f"offset must be >= 0, got {self.offset}")
        if self.mode == "fixed_window" and self.offset < self.force_prefix:
            raise ValueError(
                f"fixed_window offset={self.offset} overlaps the forced "
                f"prefix ({self.force_prefix} positions)"
            )
        if self.mode == "static" and self.static_positions is None:
            raise ValueError("mode='static' requires static_positions")
        if self.prefill_chunk < 0:
            raise ValueError(
                f"prefill_chunk must be >= 0, got {self.prefill_chunk}"
            )
        if not (0.0 < self.query_fraction <= 1.0):
            raise ValueError(
                f"query_fraction must be in (0, 1], got {self.query_fraction}"
            )
        policy = normalize_policy(self.decode_policy)
        self.decode_policy = policy
        if policy is None:
            if self.decode_slots != 0:
                raise ValueError(
                    "decode_slots > 0 requires an enabled decode_policy"
                )
            if self.decode_obs_window is not None:
                raise ValueError(
                    "decode_obs_window requires an enabled decode_policy"
                )
        else:
            DecodePolicyConfig(
                policy=policy,
                score_mode=self.decode_score_mode,
                obs_window=self.decode_obs_window,
                capacity=self.decode_slots,
                threshold=self.decode_threshold,
                score_decay=self.decode_score_decay,
                reorder_every=self.decode_reorder_every,
            ).validate()
        return self


# ---------------------------------------------------------------------------
# small tensor helpers (kept local so the prototype has no model imports)
# ---------------------------------------------------------------------------


def _rotate_half(tensor: torch.Tensor) -> torch.Tensor:
    half = tensor.shape[-1] // 2
    first, second = tensor[..., :half], tensor[..., half:]
    return torch.cat((-second, first), dim=-1)


def _apply_rotary(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """RoPE application matching transformers 4.43's cos/sin layout."""
    if cos.dim() == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    elif cos.dim() == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    query = query * cos + _rotate_half(query) * sin
    key = key * cos + _rotate_half(key) * sin
    return query, key


def _additive_mask(
    scores: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    causal: bool,
) -> torch.Tensor:
    """Apply a HF 4D additive mask or a 2D padding mask to logits."""
    query_len, key_len = scores.shape[-2], scores.shape[-1]
    if attention_mask is None:
        if not causal:
            return scores
        triangle = torch.ones(
            query_len, key_len, dtype=torch.bool, device=scores.device
        ).tril(diagonal=key_len - query_len)
        return scores.masked_fill(~triangle, torch.finfo(scores.dtype).min)
    if attention_mask.dim() == 4:
        if attention_mask.shape[-2:] != (query_len, key_len):
            raise ValueError(
                f"4D attention mask {tuple(attention_mask.shape)} does not match "
                f"logits {(query_len, key_len)}"
            )
        return scores + attention_mask.to(scores.dtype)
    if attention_mask.dim() == 2:
        if attention_mask.shape[-1] < key_len:
            raise ValueError(
                f"2D attention mask has {attention_mask.shape[-1]} keys, logits "
                f"have {key_len}"
            )
        visible = attention_mask[:, -key_len:].to(torch.bool)
        if causal:
            triangle = torch.ones(
                query_len, key_len, dtype=torch.bool, device=scores.device
            ).tril(diagonal=key_len - query_len)
            visible = visible[:, None, :] & triangle[None, None, :, :]
        else:
            visible = visible[:, None, None, :]
        return scores.masked_fill(~visible, torch.finfo(scores.dtype).min)
    raise ValueError(
        f"attention_mask must be 2D or 4D, got {tuple(attention_mask.shape)}"
    )


def _attend(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    causal: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scaled dot-product attention; returns ``(output, probabilities)``.

    Probabilities stay float32 (the token scores / selection are computed from
    them); only the output matmul is cast back to the value dtype.  This keeps
    the monolithic and chunked prefill paths numerically consistent.
    """
    scale = query.shape[-1] ** -0.5
    scores = torch.matmul(query.float(), key.float().transpose(2, 3)) * scale
    scores = _additive_mask(scores, attention_mask, causal)
    probabilities = torch.softmax(scores, dim=-1)
    output = torch.matmul(probabilities.to(value.dtype), value)
    return output, probabilities


def _prefill_attend(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    query_fraction: float,
    chunk_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Causal prefill attention, optionally chunked over queries (M3).

    Returns ``(output, scores)`` where ``scores`` is the same token mass as
    :func:`attention_mass_from_weights` but accumulated per chunk, so peak
    memory is ``O(batch * heads * chunk * T)`` instead of
    ``O(batch * heads * T**2)``.  Needed for 4k LongBench / NIAH prefill on a
    24GB card.  ``chunk_size <= 0`` falls back to the monolithic path.
    """
    batch, heads, query_len, head_dim = query.shape
    if chunk_size <= 0 or chunk_size >= query_len:
        output, probabilities = _attend(
            query, key, value, attention_mask, causal=True
        )
        return output, attention_mass_from_weights(probabilities, query_fraction)

    scale = head_dim ** -0.5
    num_scored = select_query_count(query_len, query_fraction)
    first_scored = query_len - num_scored
    mass_sum = torch.zeros(
        (batch, query_len), dtype=torch.float32, device=query.device
    )
    output = torch.empty(
        (batch, heads, query_len, head_dim), dtype=value.dtype, device=value.device
    )
    for start in range(0, query_len, chunk_size):
        end = min(start + chunk_size, query_len)
        query_chunk = query[:, :, start:end]
        key_chunk = key[:, :, :end]
        value_chunk = value[:, :, :end]
        logits = torch.matmul(
            query_chunk.float(), key_chunk.float().transpose(2, 3)
        ) * scale
        if attention_mask is None:
            visible = torch.ones(
                end - start, end, dtype=torch.bool, device=logits.device
            ).tril(diagonal=start)
            logits = logits.masked_fill(~visible, torch.finfo(logits.dtype).min)
        elif attention_mask.dim() == 4:
            logits = logits + attention_mask[..., start:end, :end].to(logits.dtype)
        elif attention_mask.dim() == 2:
            visible = attention_mask[:, :end].to(torch.bool)[:, None, None, :]
            triangle = torch.ones(
                end - start, end, dtype=torch.bool, device=logits.device
            ).tril(diagonal=start)
            logits = logits.masked_fill(
                ~(visible & triangle), torch.finfo(logits.dtype).min
            )
        else:
            raise ValueError(
                f"attention_mask must be 2D or 4D, got {tuple(attention_mask.shape)}"
            )
        probabilities = torch.softmax(logits, dim=-1)
        output[:, :, start:end] = torch.matmul(
            probabilities.to(value.dtype), value_chunk
        )
        scored = max(start, first_scored)
        if scored < end:
            mass_sum[:, :end] += probabilities[
                :, :, scored - start : end - start, :
            ].sum(dim=(1, 2))
    return output, mass_sum / float(num_scored * heads)


def _project(
    self, hidden_states: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """q/k/v projections, including the ``pretraining_tp`` sharding path."""
    pretraining_tp = int(getattr(self.config, "pretraining_tp", 1) or 1)
    if pretraining_tp > 1:
        key_value_slicing = (
            self.num_key_value_heads * self.head_dim
        ) // pretraining_tp
        query_slices = self.q_proj.weight.split(
            (self.num_heads * self.head_dim) // pretraining_tp, dim=0
        )
        key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
        value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)
        query = torch.cat(
            [F.linear(hidden_states, query_slices[i]) for i in range(pretraining_tp)],
            dim=-1,
        )
        key = torch.cat(
            [F.linear(hidden_states, key_slices[i]) for i in range(pretraining_tp)],
            dim=-1,
        )
        value = torch.cat(
            [F.linear(hidden_states, value_slices[i]) for i in range(pretraining_tp)],
            dim=-1,
        )
        return query, key, value
    return (
        self.q_proj(hidden_states),
        self.k_proj(hidden_states),
        self.v_proj(hidden_states),
    )

# 按每个 batch 的保护 token 索引，
# 把对应 token 在每个 head 上的全精度 K/V 行抽出来，拼成一个独立的保护池。
def _gather_tokens(
    tensor: torch.Tensor,
    indices: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Gather ``[B, nh, P, D]`` token rows at ``indices [B, P]``."""
    if indices is None or indices.shape[-1] == 0:
        return None
    batch, heads, _, head_dim = tensor.shape
    positions = max(int(indices.shape[-1]), 1)
    safe = indices.clamp_min(0)
    index = safe[:, None, :, None].expand(batch, heads, positions, head_dim)
    gathered = torch.gather(tensor, 2, index)
    if mask is None:
        return gathered
    return gathered * mask[:, None, :, None].to(gathered.dtype)


def _replace_protected(
    quantized: Optional[torch.Tensor],
    protected: Optional[torch.Tensor],
    indices: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Overwrite protected positions inside the quantised pool with FP values."""
    if (
        quantized is None
        or protected is None
        or indices is None
        or indices.shape[-1] == 0
    ):
        return quantized
    output = quantized.clone()
    quant_len = quantized.shape[2]
    for batch_index in range(quantized.shape[0]):
        valid = indices[batch_index] < quant_len
        if mask is not None:
            valid = valid & mask[batch_index]
        positions = indices[batch_index][valid]
        if positions.numel():
            output[batch_index, :, positions, :] = protected[
                batch_index, :, valid, :
            ].to(output.dtype)
    return output

# 读出"量化 + 保护覆盖 + 全精度窗口"的 K/V。
def _read_cache(
    quantized: Optional[torch.Tensor],
    full: Optional[torch.Tensor],
    protected: Optional[torch.Tensor],
    indices: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
) -> torch.Tensor:
    quantized = _replace_protected(quantized, protected, indices, mask)
    if quantized is None:
        if full is None:
            raise RuntimeError("cache has neither quantised nor full KV")
        return full
    if full is None:
        return quantized
    return torch.cat([quantized, full], dim=2)


def _empty_selection(batch: int, device: torch.device) -> TokenSelection:
    indices = torch.empty((batch, 0), dtype=torch.long, device=device)
    return TokenSelection(indices=indices, mask=indices.bool(), force_prefix=0)


# ---------------------------------------------------------------------------
# cache construction / update
# ---------------------------------------------------------------------------

# 将token选择落到cache构建/更新
# 全部量化一个pool、保留的高精度token一个pool
def _prefill_cache(
    self,
    key: torch.Tensor,
    value: torch.Tensor,
    selection: TokenSelection,
) -> Tuple:
    batch, _, seq_len, _ = key.shape
    residual = int(self.residual_length)
    group_size = int(self.group_size)
    if residual < 1:
        raise ValueError("residual_length must be >= 1")
    if residual % group_size != 0:
        raise ValueError(
            f"residual_length={residual} must be a multiple of group_size="
            f"{group_size}"
        )

    # K的量化范围
    key_quant_len = seq_len - (seq_len % residual) # 最近的残差窗口不进行量化
    if key_quant_len > 0:
        if key_quant_len % group_size != 0:
            raise ValueError("quantised K length must be a multiple of group_size")
        key_quant = fake_quantize_k(
            key[:, :, :key_quant_len], group_size, self.k_bits
        )
        key_full = key[:, :, key_quant_len:] if key_quant_len < seq_len else None
    else:
        key_quant = None
        key_full = key

    # V的量化范围
    value_quant_len = max(0, seq_len - residual)
    if value_quant_len > 0:
        value_quant = fake_quantize_v(
            value[:, :, :value_quant_len], group_size, self.v_bits
        )
        value_full = (
            value[:, :, value_quant_len:] if value_quant_len < seq_len else None
        )
    else:
        value_quant = None
        value_full = value

    # 保护token的索引和mask
    indices = selection.indices
    mask = selection.mask
    if indices is not None and indices.numel() == 0:
        indices, mask = None, None
    key_prot = _gather_tokens(key, indices, mask)
    value_prot = _gather_tokens(value, indices, mask)
    return (
        key_quant,
        key_full,
        value_quant,
        value_full,
        key_prot,
        value_prot,
        indices,
        mask,
        seq_len,
    )


def _update_decode_cache(
    self,
    key_quant: Optional[torch.Tensor],
    key_full: Optional[torch.Tensor],
    value_quant: Optional[torch.Tensor],
    value_full: Optional[torch.Tensor],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    residual = int(self.residual_length)
    group_size = int(self.group_size)
    if key_full is not None and key_full.shape[2] == residual:
        if residual % group_size != 0:
            raise ValueError(
                f"residual_length={residual} must be a multiple of group_size="
                f"{group_size}"
            )
        new_key = fake_quantize_k(key_full, group_size, self.k_bits)
        key_quant = (
            torch.cat([key_quant, new_key], dim=2)
            if key_quant is not None
            else new_key
        )
        key_full = None
    if value_full is not None and value_full.shape[2] > residual:
        if value_full.shape[2] != residual + 1:
            raise RuntimeError(
                f"expected one sliding V token, got {value_full.shape[2]}"
            )
        new_value = fake_quantize_v(
            value_full[:, :, :1, :], group_size, self.v_bits
        )
        value_quant = (
            torch.cat([value_quant, new_value], dim=2)
            if value_quant is not None
            else new_value
        )
        value_full = value_full[:, :, 1:, :].contiguous()
    return key_quant, key_full, value_quant, value_full


# ---------------------------------------------------------------------------
# token scores / errors / selection
# ---------------------------------------------------------------------------

# token的量化误差计算
def _token_quant_errors(
    self, key: torch.Tensor, value: torch.Tensor
) -> torch.Tensor:
    """Per-token K+V squared fake-quant error under the prefill schedule."""
    residual = int(self.residual_length)
    group_size = int(self.group_size)
    seq_len = key.shape[2]
    key_error = torch.zeros(
        key.shape[:1] + (seq_len,), dtype=torch.float32, device=key.device
    )
    value_error = torch.zeros_like(key_error)
    key_quant_len = seq_len - (seq_len % residual)
    if key_quant_len > 0:
        key_hat = fake_quantize_k(
            key[:, :, :key_quant_len], group_size, self.k_bits
        )
        key_error[:, :key_quant_len] = (
            (key_hat.float() - key[:, :, :key_quant_len].float()) ** 2
        ).sum(dim=(1, 3))
    value_quant_len = max(0, seq_len - residual)
    if value_quant_len > 0:
        value_hat = fake_quantize_v(
            value[:, :, :value_quant_len], group_size, self.v_bits
        )
        value_error[:, :value_quant_len] = (
            (value_hat.float() - value[:, :, :value_quant_len].float()) ** 2
        ).sum(dim=(1, 3))
    return key_error + value_error

# prefill 结束时，根据当前层的分数和模式，
# 决定这层哪些 token 进保护池
def _select_for_layer(
    self,
    options: Optional[LayerOptions],
    attention_scores: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> TokenSelection:
    batch = key.shape[0]
    if options is None or options.budget == 0:
        return _empty_selection(batch, key.device)
    options.validate()

    # 按模式算token分数
    if options.mode in ("attention", "oracle"):
        scores = attention_scores
    elif options.mode == "key_norm":
        scores = key_norm_scores(key)
    else:
        scores = torch.zeros(
            (batch, key.shape[2]), dtype=torch.float32, device=key.device
        )
    if options.mode == "oracle":
        scores = oracle_token_scores(scores, _token_quant_errors(self, key, value))
    selection_mode = options.mode
    if selection_mode == "key_norm":
        selection_mode = "attention"

    # LongBench prompts can be shorter than the planned budget.  Protect what
    # fits instead of failing the whole run: cap the slot count to the current
    # prefill length and truncate the fixed window when it would run past it.
    seq_len = int(key.shape[2])
    slots = min(options.budget, seq_len)
    prefix = min(options.force_prefix, slots)
    if selection_mode == "fixed_window" and slots > prefix:
        window_room = max(0, seq_len - options.offset)
        slots = prefix + min(slots - prefix, window_room)
    return select_tokens(
        scores,
        slots,
        force_prefix=prefix,
        mode=selection_mode,
        seed=options.seed,
        offset=options.offset,
        frozen=options.static_positions,
    )


def _record_stats(
    self,
    options: Optional[LayerOptions],
    attention_scores: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> None:
    if options is None:
        return
    if options.collect_scores:
        self.m2_last_scores = attention_scores.detach()
    if options.collect_error:
        residual = int(self.residual_length)
        group_size = int(self.group_size)
        seq_len = key.shape[2]
        key_quant_len = seq_len - (seq_len % residual)
        error_k = 0.0
        if key_quant_len > 0:
            key_hat = fake_quantize_k(
                key[:, :, :key_quant_len], group_size, self.k_bits
            )
            error_k = float(
                (
                    ((key_hat.float() - key[:, :, :key_quant_len].float()) ** 2).sum()
                    / (key.float() ** 2).sum().clamp_min(1e-12)
                ).detach()
            )
        value_quant_len = max(0, seq_len - residual)
        error_v = 0.0
        if value_quant_len > 0:
            value_hat = fake_quantize_v(
                value[:, :, :value_quant_len], group_size, self.v_bits
            )
            error_v = float(
                (
                    ((value_hat.float() - value[:, :, :value_quant_len].float()) ** 2).sum()
                    / (value.float() ** 2).sum().clamp_min(1e-12)
                ).detach()
            )
        self.m2_last_error = {
            "e_k": error_k,
            "e_v": error_v,
            "tokens": int(key.shape[0] * seq_len),
        }


# ---------------------------------------------------------------------------
# M4 tracker lifecycle
# ---------------------------------------------------------------------------


def _archive_m4_metrics(attention) -> None:
    """Move the previous sequence's counters into the module-level archive."""
    tracker = getattr(attention, "m4_tracker", None)
    if tracker is None:
        return
    archive = getattr(attention, "m4_metrics_archive", None)
    if not isinstance(archive, DecodeMetrics):
        archive = DecodeMetrics()
    archive.add(tracker.metrics)
    attention.m4_metrics_archive = archive
    config = tracker.config
    attention.m4_config_archive = {
        "policy": config.policy,
        "score_mode": config.score_mode,
        "capacity": config.capacity,
        "obs_window": tracker.obs_window,
    }
    attention.m4_tracker = None


def _start_m4_tracker(attention, options, key: torch.Tensor, seq_len: int) -> None:
    """Archive the old tracker and create a fresh one for this prefill."""
    _archive_m4_metrics(attention)
    if options is None or options.decode_policy is None:
        return
    config = options.decode_config(int(attention.residual_length))
    if config is None:
        return
    attention.m4_tracker = DynamicSlotTracker(
        config,
        residual_length=int(attention.residual_length),
        batch_size=int(key.shape[0]),
        num_heads=int(key.shape[1]),
        head_dim=int(key.shape[3]),
        device=key.device,
        dtype=key.dtype,
        prefill_length=int(seq_len),
    )


# ---------------------------------------------------------------------------
# attention forward
# ---------------------------------------------------------------------------

# 核心的fake-quant注意力
def fake_quant_attention_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Tuple] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple]]:
    """Drop-in replacement for ``LlamaAttention_KIVI.forward``."""
    batch, query_len, _ = hidden_states.size()
    query_raw, key_raw, value_raw = _project(self, hidden_states)

    query = query_raw.view(
        batch, query_len, self.num_heads, self.head_dim
    ).transpose(1, 2)
    key = key_raw.view(
        batch, query_len, self.num_key_value_heads, self.head_dim
    ).transpose(1, 2)
    value = value_raw.view(
        batch, query_len, self.num_key_value_heads, self.head_dim
    ).transpose(1, 2)

    kv_seq_len = key.shape[2]
    if past_key_value is not None:
        kv_seq_len += past_key_value[_SEQ_LEN]
    cos, sin = self.rotary_emb(value, position_ids)
    query, key = _apply_rotary(query, key, cos, sin)

    options = getattr(self, "m2_options", None)
    num_groups = getattr(self, "num_key_value_groups", 1)

    # prefill分支
    if past_key_value is None:
        key_rep = repeat_kv(key, num_groups)
        value_rep = repeat_kv(value, num_groups)
        # KIVI prefill reads the freshly projected full-precision K/V.
        query_fraction = (
            options.query_fraction if options is not None else 1.0
        )
        prefill_chunk = options.prefill_chunk if options is not None else 0

        # 拿到attention输出，以及[B, T]，代表每个token被多少注意力质量打到
        output, attention_scores = _prefill_attend(
            query,
            key_rep,
            value_rep,
            attention_mask,
            query_fraction,
            prefill_chunk,
        )
        # 在线选保护的token
        selection = _select_for_layer(self, options, attention_scores, key, value)
        _record_stats(self, options, attention_scores, key, value)
        self.m2_last_selection = selection
        # 建立cache
        cache = _prefill_cache(self, key, value, selection)
        # M5: build the logical dual-pool cache from the same prefill tensors.
        self.m5_cache = None
        if options is not None and options.dual_pool:
            self.m5_cache = DualPoolCache.from_prefill(
                key,
                value,
                selection,
                group_size=int(self.group_size),
                k_bits=int(self.k_bits),
                v_bits=int(self.v_bits),
                residual_length=int(self.residual_length),
            )
        # M4: reset the decode tracker for this sequence.
        _start_m4_tracker(self, options, key, seq_len=int(key.shape[2]))
    # decode分支
    else:
        (
            key_quant,
            key_full,
            value_quant,
            value_full,
            key_prot,
            value_prot,
            protect_idx,
            protect_mask,
            _,
        ) = past_key_value
        tracker = getattr(self, "m4_tracker", None)
        if options is not None and options.decode_policy is not None and tracker is None:
            raise RuntimeError(
                "decode policy is enabled but no prefill tracker exists; run a "
                "prefill (past_key_value=None) first"
            )
        if tracker is not None and query_len != 1:
            raise RuntimeError(
                "M4 decode supports one new token per step, got "
                f"query_len={query_len}"
            )
        policy_started = time.perf_counter()
        if tracker is not None:
            tracker.append(
                key,
                value,
                torch.full(
                    (batch,), kv_seq_len - 1, dtype=torch.long, device=key.device
                ),
            )
        dual_cache = getattr(self, "m5_cache", None)
        if dual_cache is not None:
            # Append before reading: the dense KIVI path also lets the new token
            # attend as FP before finalize_step() quantises it.
            dual_cache.append(key, value)
            if int(dual_cache.length) != int(kv_seq_len):
                raise RuntimeError(
                    f"M5 dual-pool cache length {dual_cache.length} does not "
                    f"match kv_seq_len {kv_seq_len}; the cache is out of sync"
                )
        key_full = (
            key if key_full is None else torch.cat([key_full, key], dim=2)
        )
        value_full = (
            value if value_full is None else torch.cat([value_full, value], dim=2)
        )
        if dual_cache is not None:
            overlay = dynamic_overlay_from_tracker(tracker)
            segments = dual_cache.segments(overlay)
            output, probabilities = segmented_attention(
                query,
                segments.k_fp,
                segments.v_fp,
                segments.k_quant,
                segments.v_quant,
                causal=False,
                attention_mask=attention_mask,
                return_probabilities=tracker is not None,
                key_length=int(kv_seq_len),
            )
        else:
            key_read = _read_cache(
                key_quant, key_full, key_prot, protect_idx, protect_mask
            )
            value_read = _read_cache(
                value_quant, value_full, value_prot, protect_idx, protect_mask
            )
            if tracker is not None:
                key_read = tracker.protect(key_read, side="k")
                value_read = tracker.protect(value_read, side="v")
            output, probabilities = _attend(
                query,
                repeat_kv(key_read, num_groups),
                repeat_kv(value_read, num_groups),
                attention_mask,
                causal=False,
            )
        if tracker is not None:
            tracker.accumulate_attention(probabilities) # 窗口内token叠加上最近的query分数
            tracker.finalize_step(observed_len=kv_seq_len) # 超出窗口的token进行决策
            tracker.add_policy_seconds(time.perf_counter() - policy_started)
        # 更新调度
        key_quant, key_full, value_quant, value_full = _update_decode_cache(
            self, key_quant, key_full, value_quant, value_full
        )
        if dual_cache is not None:
            dual_cache.finalize_step()
        cache = (
            key_quant,
            key_full,
            value_quant,
            value_full,
            key_prot,
            value_prot,
            protect_idx,
            protect_mask,
            kv_seq_len,
        )

    output = output.transpose(1, 2).contiguous().reshape(
        batch, query_len, self.hidden_size
    )
    pretraining_tp = int(getattr(self.config, "pretraining_tp", 1) or 1)
    if pretraining_tp > 1:
        output = output.split(self.hidden_size // pretraining_tp, dim=2)
        slices = self.o_proj.weight.split(
            self.hidden_size // pretraining_tp, dim=1
        )
        output = sum(F.linear(output[i], slices[i]) for i in range(pretraining_tp))
    else:
        output = self.o_proj(output)
    return output, None, cache if use_cache else None


# ---------------------------------------------------------------------------
# patching
# ---------------------------------------------------------------------------


def _normalise_options(
    options: Union[LayerOptions, Sequence[LayerOptions], Mapping[int, LayerOptions], None],
    num_layers: int,
) -> List[LayerOptions]:
    if options is None:
        return [LayerOptions() for _ in range(num_layers)]
    def _copy(value) -> LayerOptions:
        if isinstance(value, LayerOptions):
            return LayerOptions(**value.__dict__)
        return LayerOptions(**dict(value))

    if isinstance(options, LayerOptions):
        return [_copy(options) for _ in range(num_layers)]
    if isinstance(options, Mapping):
        return [
            _copy(options.get(index, LayerOptions()))
            for index in range(num_layers)
        ]
    values = list(options)
    if len(values) != num_layers:
        raise ValueError(
            f"expected {num_layers} layer options, got {len(values)}"
        )
    return [_copy(value) for value in values]

# 开启fake-quant
def enable_fake_quant(
    model,
    options: Union[
        LayerOptions, Sequence[LayerOptions], Mapping[int, LayerOptions], None
    ] = None,
) -> "object":
    """Patch every decoder layer's attention with the fake-quant forward."""
    layers = list(model.model.layers)
    resolved = _normalise_options(options, len(layers))
    for layer, layer_options in zip(layers, resolved):
        layer_options.validate()
        attention = layer.self_attn
        if not hasattr(attention, "_m2_original_forward"):
            attention._m2_original_forward = attention.forward
        # A new patch starts a new measurement window for M4.
        attention.m4_tracker = None
        attention.m4_metrics_archive = DecodeMetrics()
        attention.m4_config_archive = None
        attention.m5_cache = None
        attention.m2_options = layer_options
        attention.forward = MethodType(fake_quant_attention_forward, attention)
    return model


def disable_fake_quant(model) -> "object":
    """Restore the original attention forward (for tests / repeated runs)."""
    for layer in model.model.layers:
        attention = layer.self_attn
        if hasattr(attention, "_m2_original_forward"):
            attention.forward = attention._m2_original_forward
            del attention._m2_original_forward
        if hasattr(attention, "m2_options"):
            del attention.m2_options
        for name in (
            "m4_tracker",
            "m4_metrics_archive",
            "m4_config_archive",
            "m5_cache",
        ):
            if hasattr(attention, name):
                delattr(attention, name)
    return model


def collect_last_stats(model) -> Dict[int, Dict[str, object]]:
    """Read the per-layer score/error attributes left by the last prefill."""
    stats: Dict[int, Dict[str, object]] = {}
    for index, layer in enumerate(model.model.layers):
        attention = layer.self_attn
        entry: Dict[str, object] = {}
        if hasattr(attention, "m2_last_scores"):
            entry["scores"] = attention.m2_last_scores
        if hasattr(attention, "m2_last_error"):
            entry["error"] = attention.m2_last_error
        if hasattr(attention, "m2_last_selection"):
            entry["selection"] = attention.m2_last_selection
        if entry:
            stats[index] = entry
    return stats
