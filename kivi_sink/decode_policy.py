# coding=utf-8
"""Decode-time keep/quantize policy (M4) — **retired, kept for the record**.

M4.5 closed this direction: KIVI's residual window already provides 128 steps
of FP reading, and the observation window plus one dynamic slot per layer showed
no measurable gain (``docs/project_pivot.md`` §1).  Nothing in the main path
imports this module; it is retained only so the archived M4 scripts/results can
be reproduced.  New code should use the static family in
:mod:`kivi_sink.bench.m4`.

Original description follows.

M4 asks whether a newly generated token needs an observation window before it

M4 asks whether a newly generated token needs an observation window before it
is committed to the low-bit cache.  Every decode token starts in FP; when it
leaves that window the policy makes one **irreversible** decision:

``keep``
    copy the token's FP K/V into a dynamic FP slot;
``quantize``
    leave it on the KIVI schedule (its quantised copy already exists, or will
    be produced by the normal KIVI block/slide update).

Two first-version policies are provided:

``threshold``
    keep when the score clears an absolute threshold and a free slot exists;
    when the slots are full the candidate is quantised (no replacement).

``score_rank``
    keep if a free slot exists, otherwise replace the lowest-score dynamic
    token when the candidate outranks it.

Scores come from one of:

``attention``
    cumulative attention probability received by the token during its
    observation window (exact when the eager prototype is used);
``key_norm``
    RoPE-invariant key norm of the buffered FP K row (a flash-compatible proxy).

This module is pure: it does not own cache tensors (see
:mod:`kivi_sink.dynamic_slots`) and does not mutate its inputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from kivi_sink.attention_stats import key_norm_scores

__all__ = [
    "DECODE_POLICIES",
    "SCORE_MODES",
    "DecodePolicyConfig",
    "gather_attention_scores",
    "key_norm_token_scores",
    "normalize_policy",
    "normalize_score_mode",
    "rank_decisions",
    "reorder_order",
    "threshold_decisions",
    "update_running_scores",
]

DECODE_POLICIES = ("threshold", "score_rank")
SCORE_MODES = ("attention", "key_norm")

_POLICY_ALIASES = {
    "threshold": "threshold",
    "threshold_only": "threshold",
    "threshold-only": "threshold",
    "score_rank": "score_rank",
    "score-rank": "score_rank",
    "rank": "score_rank",
    "rank_replacement": "score_rank",
}

_SCORE_ALIASES = {
    "attention": "attention",
    "exact": "attention",
    "key_norm": "key_norm",
    "key-norm": "key_norm",
    "keynorm": "key_norm",
    "proxy": "key_norm",
}


def normalize_policy(policy: Optional[str]) -> Optional[str]:
    """Map CLI aliases to a policy name; ``None`` / ``off`` disables M4."""
    if policy is None:
        return None
    key = str(policy).strip().lower()
    if key in ("", "none", "off", "disabled", "false", "0"):
        return None
    if key not in _POLICY_ALIASES:
        raise ValueError(
            f"unknown decode policy {policy!r}; choose from "
            f"{list(DECODE_POLICIES)} or 'off'"
        )
    return _POLICY_ALIASES[key]


def normalize_score_mode(score_mode: str) -> str:
    key = str(score_mode).strip().lower()
    if key not in _SCORE_ALIASES:
        raise ValueError(
            f"unknown decode score mode {score_mode!r}; choose from "
            f"{list(SCORE_MODES)}"
        )
    return _SCORE_ALIASES[key]


@dataclass(frozen=True)
class DecodePolicyConfig:
    """Per-layer M4 configuration.

    ``obs_window`` is the number of FP tokens held in the observation buffer;
    ``None`` means "use the KIVI recent window ``residual_length``", which
    aligns the decision step with the V slide-out.  ``0`` decides the token in
    the same step it is generated (the no-observation ablation).
    """

    policy: str = "score_rank"
    score_mode: str = "attention"
    obs_window: Optional[int] = None
    capacity: int = 0
    threshold: float = 0.0
    score_decay: float = 1.0
    reorder_every: int = 0

    def __post_init__(self) -> None:
        normalized = normalize_policy(self.policy)
        if normalized is None:
            raise ValueError("a DecodePolicyConfig requires an enabled policy")
        object.__setattr__(self, "policy", normalized)
        object.__setattr__(
            self, "score_mode", normalize_score_mode(self.score_mode)
        )

    def validate(self, residual_length: Optional[int] = None) -> "DecodePolicyConfig":
        if self.policy not in DECODE_POLICIES:
            raise ValueError(
                f"policy must be one of {list(DECODE_POLICIES)}, got "
                f"{self.policy!r}"
            )
        if not isinstance(self.capacity, int) or isinstance(self.capacity, bool):
            raise ValueError(f"capacity must be an int, got {self.capacity!r}")
        if self.capacity < 0:
            raise ValueError(f"capacity must be >= 0, got {self.capacity}")
        if self.obs_window is not None:
            if not isinstance(self.obs_window, int) or isinstance(
                self.obs_window, bool
            ):
                raise ValueError(
                    f"obs_window must be an int or None, got {self.obs_window!r}"
                )
            if self.obs_window < 0:
                raise ValueError(
                    f"obs_window must be >= 0, got {self.obs_window}"
                )
        if residual_length is not None and residual_length < 0:
            raise ValueError(
                f"residual_length must be >= 0, got {residual_length}"
            )
        if not math.isfinite(float(self.threshold)) or self.threshold < 0:
            raise ValueError(
                f"threshold must be finite and >= 0, got {self.threshold}"
            )
        if not (0.0 < float(self.score_decay) <= 1.0):
            raise ValueError(
                f"score_decay must be in (0, 1], got {self.score_decay}"
            )
        if not isinstance(self.reorder_every, int) or isinstance(
            self.reorder_every, bool
        ):
            raise ValueError(
                f"reorder_every must be an int, got {self.reorder_every!r}"
            )
        if self.reorder_every < 0:
            raise ValueError(
                f"reorder_every must be >= 0, got {self.reorder_every}"
            )
        return self

    def resolved_obs_window(self, residual_length: int) -> int:
        """Concrete buffer size: ``obs_window`` or the recent FP window."""
        self.validate(residual_length=residual_length)
        return int(residual_length if self.obs_window is None else self.obs_window)


# ---------------------------------------------------------------------------
# score collection
# ---------------------------------------------------------------------------


def gather_attention_scores(
    probabilities: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Gather the newest-query attention mass at ``positions``.

    Args:
        probabilities: decode attention ``[batch, heads, query, key]``.  The
            last query is the newly generated token.
        positions: absolute key positions ``[batch, slots]`` (``[batch]`` is
            promoted to one slot).  Invalid positions may be any value; use
            :func:`update_running_scores` with a valid mask to ignore them.

    Returns:
        ``[batch, slots]`` float32 probabilities averaged over heads.
    """
    if probabilities.dim() != 4:
        raise ValueError(
            f"probabilities must be [batch, heads, query, key], got "
            f"{tuple(probabilities.shape)}"
        )
    if probabilities.shape[-2] < 1:
        raise ValueError("probabilities have no query rows")
    newest = probabilities[:, :, -1, :]
    batch, heads, key_len = newest.shape
    if positions.dim() == 1:
        positions = positions.unsqueeze(0)
    if positions.dim() != 2 or positions.shape[0] != batch:
        raise ValueError(
            f"positions must be [batch, slots] or [batch], got "
            f"{tuple(positions.shape)} for batch={batch}"
        )
    if (positions < 0).any() or (positions >= key_len).any():
        raise ValueError(
            f"positions must be in [0, {key_len}), got "
            f"[{int(positions.min())}, {int(positions.max())}]"
        )
    index = positions.clamp_min(0)[:, None, :].expand(batch, heads, -1)
    gathered = torch.gather(newest, 2, index)
    return gathered.mean(dim=1).float()


def update_running_scores(
    previous: torch.Tensor,
    contribution: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    decay: float = 1.0,
) -> torch.Tensor:
    """Exponential moving accumulation used inside the observation window."""
    if previous.shape != contribution.shape:
        raise ValueError(
            f"previous {tuple(previous.shape)} and contribution "
            f"{tuple(contribution.shape)} must match"
        )
    if not (0.0 < float(decay) <= 1.0):
        raise ValueError(f"decay must be in (0, 1], got {decay}")
    if valid is None:
        return previous * float(decay) + contribution
    if valid.shape != previous.shape:
        raise ValueError(
            f"valid {tuple(valid.shape)} must match scores "
            f"{tuple(previous.shape)}"
        )
    updated = previous * float(decay) + contribution
    return torch.where(valid, updated, previous)


def key_norm_token_scores(key: torch.Tensor) -> torch.Tensor:
    """Proxy score for ``[batch, kv_heads, slots, head_dim]`` keys.

    Returns ``[batch, slots]``; the norm is RoPE-invariant and head-averaged,
    matching :func:`kivi_sink.attention_stats.key_norm_scores`.
    """
    if key.dim() != 4:
        raise ValueError(
            f"key must be [batch, heads, slots, head_dim], got "
            f"{tuple(key.shape)}"
        )
    return key_norm_scores(key).float()


# ---------------------------------------------------------------------------
# decisions
# ---------------------------------------------------------------------------


def threshold_decisions(
    scores: torch.Tensor,
    has_free: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """Boolean keep mask for the threshold-only policy."""
    scores = torch.as_tensor(scores)
    has_free = torch.as_tensor(has_free, dtype=torch.bool)
    if scores.dim() != 1 or has_free.dim() != 1:
        raise ValueError("scores and has_free must be 1D tensors")
    if scores.shape != has_free.shape:
        raise ValueError(
            f"scores {tuple(scores.shape)} and has_free "
            f"{tuple(has_free.shape)} must match"
        )
    if not torch.isfinite(scores).all():
        raise ValueError("scores must be finite")
    return (scores >= float(threshold)) & has_free


def rank_decisions(
    scores: torch.Tensor,
    slot_scores: torch.Tensor,
    slot_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Score-rank decisions for one batch.

    Args:
        scores: candidate scores ``[batch]``.
        slot_scores: dynamic-slot scores ``[batch, capacity]``.
        slot_mask: ``True`` where a slot holds a token ``[batch, capacity]``.

    Returns:
        ``(keep, evict)``.  ``keep`` is ``[batch]`` bool.  ``evict`` is
        ``[batch]`` long; ``-1`` means "use a free slot" (or "do not keep").
    """
    scores = torch.as_tensor(scores).float()
    slot_scores = torch.as_tensor(slot_scores).float()
    slot_mask = torch.as_tensor(slot_mask, dtype=torch.bool)
    if scores.dim() != 1:
        raise ValueError(f"scores must be 1D, got {tuple(scores.shape)}")
    if slot_scores.dim() != 2 or slot_mask.shape != slot_scores.shape:
        raise ValueError(
            f"slot_scores {tuple(slot_scores.shape)} and slot_mask "
            f"{tuple(slot_mask.shape)} must both be [batch, capacity]"
        )
    if slot_scores.shape[0] != scores.shape[0]:
        raise ValueError(
            f"scores batch {scores.shape[0]} != slot batch "
            f"{slot_scores.shape[0]}"
        )
    if not torch.isfinite(scores).all():
        raise ValueError("candidate scores must be finite")
    if not torch.isfinite(slot_scores[slot_mask]).all():
        raise ValueError("slot scores must be finite where masked in")
    if slot_scores.shape[1] == 0:
        return torch.zeros_like(scores, dtype=torch.bool), torch.full_like(
            scores, -1, dtype=torch.long
        )

    free = ~slot_mask.all(dim=1)
    masked_min = torch.where(
        slot_mask,
        slot_scores,
        torch.full_like(slot_scores, float("inf")),
    )
    min_score, argmin = masked_min.min(dim=1)
    outranks = scores > min_score
    keep = free | outranks
    evict = torch.where(
        free,
        torch.full_like(argmin, -1),
        torch.where(keep, argmin, torch.full_like(argmin, -1)),
    )
    return keep, evict


def reorder_order(
    slot_scores: torch.Tensor,
    slot_mask: torch.Tensor,
) -> torch.Tensor:
    """Stable descending order for low-frequency slot compaction.

    Unused slots sort last.  Calls never change slot membership, only layout.
    """
    slot_scores = torch.as_tensor(slot_scores).float()
    slot_mask = torch.as_tensor(slot_mask, dtype=torch.bool)
    if slot_scores.shape != slot_mask.shape:
        raise ValueError(
            f"slot_scores {tuple(slot_scores.shape)} and slot_mask "
            f"{tuple(slot_mask.shape)} must match"
        )
    if slot_scores.dim() != 2:
        raise ValueError("slot scores must be [batch, capacity]")
    key = torch.where(
        slot_mask, slot_scores, torch.full_like(slot_scores, float("-inf"))
    )
    # ``stable=True`` keeps deterministic order for tied scores.
    return torch.argsort(key, dim=1, descending=True, stable=True)
