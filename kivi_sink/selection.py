# coding=utf-8
"""prefill阶段的在线token选择(在线prefill).

The offline plan decides *how many* slots each layer gets (``P_l``); this module
decides *which* tokens fill them for the current sequence.  The leading
``force_prefix`` positions are always selected (BOS / chat-template header),
the remaining ``total_slots - force_prefix`` slots are chosen from the residual
positions.

Supported score sources:

``attention`` / ``oracle``
    Current-sequence attention mass.  In the M2 prototype the prefill attention
    weights are available, so this is the exact (oracle) score; a realistic
    flash-compatible run would pass the same array from a separate pass.
``key_norm``
    RoPE-invariant key norm, the flash-compatible proxy from M1.
``random`` / ``first``
    Chance and positional baselines.
``fixed_window``
    The same contiguous window ``[offset, offset + slots)`` in every layer,
    chosen without any token score.  Used as the layer-uniform control.
``static``
    The M3 "static top-k" ablation: positions are frozen once on a calibration
    prefill (same attention scores as the online version) and reused for every
    evaluation sequence.  Out-of-range frozen positions are dropped; missing
    slots are backfilled by position order, deterministically.

Selection is per batch row and deterministic for tied scores (stable sort).
The returned indices are sorted by position; padding never appears in the
selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch

from kivi_sink.attention_stats import attention_mass_from_weights, key_norm_scores
from kivi_sink.sink_score import top_m_indices

__all__ = [
    "TokenSelection",
    "attention_token_scores",
    "key_norm_token_scores",
    "oracle_token_scores",
    "residual_tail_length",
    "residual_upper_bound",
    "select_tokens",
]


def residual_tail_length(length: int, residual_length: int, side: str = "v") -> int:
    """FP residual-window length KIVI keeps for ``side`` at prefill length.

    Mirrors ``models/llama_kivi.py``: V keeps the last ``R`` tokens (all of them
    when ``T <= R``); K keeps the last ``T % R`` tokens, all of them when
    ``T < R``, and none when ``T`` is a multiple of ``R``.
    """
    if length < 0:
        raise ValueError(f"length must be >= 0, got {length}")
    if residual_length <= 0:
        return 0
    if side == "v":
        return min(length, residual_length)
    if side == "k":
        if length < residual_length:
            return length
        return length % residual_length
    raise ValueError(f"side must be 'k' or 'v', got {side!r}")


def residual_upper_bound(
    length: int, residual_length: int, side: str = "v"
) -> int:
    """Exclusive upper bound of useful protection positions ``T - tail_side``."""
    return length - residual_tail_length(length, residual_length, side)

SELECTION_MODES = (
    "attention",
    "oracle",
    "key_norm",
    "sampled_query",
    "random",
    "first",
    "fixed_window",
    "static",
)


@dataclass
class TokenSelection:
    """Per-row protected token indices.

    ``indices`` is ``[batch, slots]`` with ``-1`` in unused entries and
    ``mask`` marks the real ones.  ``force_prefix`` records how many leading
    positions were forced (useful for reporting and tests).
    """

    indices: torch.Tensor
    mask: torch.Tensor
    force_prefix: int = 0

    @property
    def batch_size(self) -> int:
        return int(self.indices.shape[0])

    @property
    def slots(self) -> int:
        return int(self.indices.shape[1])

    def row(self, index: int) -> torch.Tensor:
        return self.indices[index][self.mask[index]]


def _prepare_scores(
    scores: Union[torch.Tensor, Sequence[float]],
    lengths: Optional[Sequence[int]] = None,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    tensor = scores if torch.is_tensor(scores) else torch.as_tensor(scores)
    if tensor.dtype in (torch.float16, torch.bfloat16):
        tensor = tensor.float()
    elif not torch.is_floating_point(tensor):
        tensor = tensor.float()
    if not torch.isfinite(tensor).all():
        raise ValueError("scores must be finite")
    if (tensor < 0).any():
        raise ValueError("scores must be non-negative")
    single = tensor.dim() == 1
    if single:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 2:
        raise ValueError(f"scores must be 1D or 2D, got {tuple(tensor.shape)}")
    batch, seq_len = tensor.shape
    if lengths is None:
        lengths_tensor = torch.full((batch,), seq_len, dtype=torch.long)
    else:
        lengths_tensor = torch.as_tensor(lengths, dtype=torch.long)
        if lengths_tensor.numel() != batch:
            raise ValueError(
                f"lengths has {lengths_tensor.numel()} entries, expected {batch}"
            )
        if (lengths_tensor < 0).any() or (lengths_tensor > seq_len).any():
            raise ValueError(f"lengths must be in [0, {seq_len}]")
    return tensor, lengths_tensor, single

# 每个seq、逐层、在线、top-k选择token
def select_tokens(
    scores: Union[torch.Tensor, Sequence[float]],
    total_slots: int,
    force_prefix: int = 0,
    lengths: Optional[Sequence[int]] = None,
    mode: str = "attention",
    seed: int = 0,
    offset: int = 0,
    frozen: Optional[Sequence[int]] = None,
    max_position: Optional[int] = None,
) -> TokenSelection:
    """Select ``total_slots`` tokens per row.

    Args:
        scores: current-sequence token scores ``[T]`` or ``[B, T]``.
        total_slots: protected slots **including** ``force_prefix``.
        force_prefix: leading positions that are always protected.
        lengths: valid token counts for right-padded batches.
        mode: ``attention``/``oracle``/``key_norm`` (top score), ``random``,
            ``first`` (positional baseline), ``fixed_window`` (the
            contiguous window starting at ``offset``) or ``static`` (frozen
            calibration positions, see ``frozen``).
        seed: local RNG seed for ``random`` (global RNG is untouched).
        offset: absolute start position for ``fixed_window``.  Must not
            overlap the forced prefix; unused by the other modes.
        frozen: residual (post-prefix) absolute positions for ``static``.
            Positions outside ``[force_prefix, length)`` are dropped; if too
            few remain, the missing slots are filled with the lowest unselected
            positions so the protected count is always ``total_slots``.
        max_position: exclusive upper bound on eligible residual positions
            (M4.5).  Callers pass :func:`residual_upper_bound` so protected
            slots never land inside KIVI's own FP residual window; positions in
            ``[force_prefix, max_position)`` are eligible.  ``None`` keeps the
            full ``[force_prefix, length)`` interval.

    Returns:
        :class:`TokenSelection` with absolute positions.  Rows are sorted by
        position; ``indices == -1`` wherever ``mask`` is ``False``.
    """
    if mode not in SELECTION_MODES:
        raise ValueError(f"mode must be one of {SELECTION_MODES}, got {mode!r}")
    if not isinstance(total_slots, int) or isinstance(total_slots, bool) or total_slots < 0:
        raise ValueError(f"total_slots must be a non-negative int, got {total_slots}")
    if not isinstance(force_prefix, int) or isinstance(force_prefix, bool) or force_prefix < 0:
        raise ValueError(f"force_prefix must be a non-negative int, got {force_prefix}")
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValueError(f"offset must be a non-negative int, got {offset}")
    if force_prefix > total_slots:
        raise ValueError(
            f"force_prefix={force_prefix} exceeds total_slots={total_slots}"
        )
    if max_position is not None:
        if (
            not isinstance(max_position, int)
            or isinstance(max_position, bool)
            or max_position < 0
        ):
            raise ValueError(
                f"max_position must be a non-negative int, got {max_position}"
            )
        if max_position < force_prefix:
            raise ValueError(
                f"max_position={max_position} is below force_prefix="
                f"{force_prefix}; no residual slots are eligible"
            )

    tensor, lengths_tensor, single = _prepare_scores(scores, lengths)
    batch, seq_len = tensor.shape
    if total_slots > int(lengths_tensor.min()):
        raise ValueError(
            f"total_slots={total_slots} exceeds the shortest valid sequence "
            f"({int(lengths_tensor.min())})"
        )
    if max_position is not None and total_slots > max_position:
        raise ValueError(
            f"total_slots={total_slots} exceeds max_position={max_position}"
        )
    if mode == "fixed_window" and total_slots > force_prefix:
        if offset < force_prefix:
            raise ValueError(
                f"fixed_window offset={offset} overlaps the forced prefix "
                f"({force_prefix} positions)"
            )
        window_end = offset + total_slots - force_prefix
        window_limit = int(lengths_tensor.min())
        if max_position is not None:
            window_limit = min(window_limit, max_position)
        if window_end > window_limit:
            raise ValueError(
                f"fixed_window [{offset}, {window_end}) exceeds the eligible "
                f"prefix ({window_limit})"
            )
    frozen_positions: list[int] = []
    if mode == "static":
        if frozen is None:
            raise ValueError("mode='static' requires the frozen positions")
        for value in frozen:
            position = int(value)
            if position < 0:
                raise ValueError(
                    f"frozen positions must be non-negative, got {position}"
                )
            if position not in frozen_positions:
                frozen_positions.append(position)
        frozen_positions.sort()

    generator = torch.Generator()
    generator.manual_seed(int(seed))

    rows = []
    for batch_index in range(batch):
        length = int(lengths_tensor[batch_index])
        prefix_count = min(force_prefix, length)
        eligible_end = length if max_position is None else min(length, max_position)
        row_indices = list(range(prefix_count))
        remaining = total_slots - prefix_count # 在总slots中，减去强制前缀后，还剩多少个token需要选择
        if remaining > 0:
            if eligible_end - prefix_count < remaining:
                raise ValueError(
                    f"row {batch_index}: {remaining} residual slots requested "
                    f"but only {max(0, eligible_end - prefix_count)} eligible "
                    f"positions in [{prefix_count}, {eligible_end})"
                )
            eligible = torch.arange(
                prefix_count, eligible_end, device=tensor.device, dtype=torch.long
            )
            if mode in ("attention", "oracle", "key_norm", "sampled_query"):
                row_scores = tensor[batch_index, prefix_count:eligible_end]
                selected = top_m_indices(row_scores, remaining) # 拿到top-m的token索引
                chosen = eligible[selected]
            elif mode == "first":
                chosen = eligible[:remaining]
            elif mode == "fixed_window":
                start = offset - prefix_count
                if start + remaining > eligible.numel():
                    raise ValueError(
                        f"row {batch_index}: fixed_window [{offset}, "
                        f"{offset + remaining}) exceeds length {length}"
                    )
                chosen = eligible[start : start + remaining]
            elif mode == "static":
                usable = [
                    position
                    for position in frozen_positions
                    if prefix_count <= position < eligible_end
                ]
                selected = set(usable[:remaining])
                if len(selected) < remaining:
                    # Deterministic positional backfill for short sequences:
                    # frozen positions may be beyond the current prefill or
                    # inside KIVI's residual window.
                    for position in range(prefix_count, eligible_end):
                        if len(selected) >= remaining:
                            break
                        if position not in selected:
                            selected.add(position)
                if len(selected) < remaining:
                    raise ValueError(
                        f"row {batch_index}: static selection can only fill "
                        f"{len(selected)}/{remaining} residual slots at length "
                        f"{length}"
                    )
                chosen = torch.tensor(
                    sorted(selected), dtype=torch.long, device=eligible.device
                )
            else:  # random
                order = torch.randperm(
                    eligible.numel(), generator=generator
                ).to(eligible.device)
                chosen = eligible[order[:remaining]]
            row_indices.extend(int(value) for value in chosen.cpu())
        if len(row_indices) != total_slots:
            raise RuntimeError(
                f"row {batch_index}: selected {len(row_indices)} tokens, expected "
                f"{total_slots}"
            )
        rows.append(sorted(row_indices))

    indices = torch.tensor(rows, dtype=torch.long, device=tensor.device)
    mask = torch.ones_like(indices, dtype=torch.bool)
    if single:
        indices = indices[0]
        mask = mask[0]
    return TokenSelection(indices=indices, mask=mask, force_prefix=force_prefix)


def attention_token_scores(
    attention_weights: torch.Tensor,
    query_fraction: float = 0.25,
) -> torch.Tensor:
    """Token scores from ``[B, heads, q, T]`` prefill attention probabilities."""
    return attention_mass_from_weights(attention_weights, query_fraction)


def key_norm_token_scores(key: torch.Tensor) -> torch.Tensor:
    """Token scores from post-RoPE keys ``[B, nh, T, D]`` (RoPE-invariant)."""
    return key_norm_scores(key)


def oracle_token_scores(
    attention_scores: torch.Tensor,
    token_errors: torch.Tensor,
    eps: float = 0.0,
) -> torch.Tensor:
    """Oracle score = attention mass × per-token quantisation error.

    Protecting token ``i`` removes roughly ``attention_i × error_i`` of the
    output error, so ranking by this product targets the protection objective
    rather than attention alone.  ``token_errors`` is ``[T]`` or ``[B, T]``
    (e.g. the per-token K/V squared reconstruction error summed over heads).
    """
    attention = attention_scores if torch.is_tensor(attention_scores) else torch.as_tensor(attention_scores)
    errors = token_errors if torch.is_tensor(token_errors) else torch.as_tensor(token_errors)
    errors = errors.float()
    if errors.dim() == 1 and attention.dim() == 2:
        errors = errors.unsqueeze(0)
    if errors.shape != attention.shape:
        raise ValueError(
            f"token_errors {tuple(errors.shape)} must match attention scores "
            f"{tuple(attention.shape)}"
        )
    if not torch.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("token_errors must be finite and non-negative")
    return attention.float() * (errors + float(eps))
