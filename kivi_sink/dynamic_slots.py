# coding=utf-8
"""Tensor-indexed dynamic FP slots and the decode observation window (M4).

**Retired in M4.5.**  The main path no longer imports this module; it is kept
only to reproduce the archived M4 negative result.  See
``docs/project_pivot.md`` §1 and :mod:`kivi_sink.bench.m4` (static family).

The tracker is the *state machine* behind M4.  It owns, per attention layer and
batch row:

- an observation ring holding the FP K/V of the newest ``obs_window`` decode
  tokens plus one overflow slot, so the outgoing token can still attend the
  current query before it is decided;
- ``capacity`` dynamic FP slots, each storing a kept token's FP K/V, position,
  score and validity mask;
- a per-row ``decided`` history that enforces the one-way rule: a token is
  decided exactly once and a quantised/evicted token is never admitted again.

Reads never dequantise: :meth:`DynamicSlotTracker.protect` overwrites the
already-materialised quantised K/V at the dynamic positions, exactly like the
static protection pool in :mod:`kivi_sink.prototype`.

The cache tuple of the prototype is unchanged (still 9 elements).  The tracker
lives on the attention module and is reset by each prefill; the prototype
archives its counters before resetting so metrics cover every window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from kivi_sink.decode_policy import (
    DecodePolicyConfig,
    gather_attention_scores,
    key_norm_token_scores,
    rank_decisions,
    reorder_order,
    threshold_decisions,
    update_running_scores,
)
from kivi_sink.metrics import DecodeMetrics, decode_overhead_bytes

__all__ = ["DecideEvent", "DynamicSlotTracker"]


@dataclass(frozen=True)
class DecideEvent:
    """One token's irreversible keep/quantize decision."""

    row: int
    position: int
    score: float
    action: str
    slot: int = -1
    evicted_position: int = -1
    evicted_score: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "row": self.row,
            "position": self.position,
            "score": self.score,
            "action": self.action,
            "slot": self.slot,
            "evicted_position": self.evicted_position,
            "evicted_score": self.evicted_score,
        }

# decode滑动窗口追踪器
class DynamicSlotTracker:
    """Observation buffer + dynamic FP slots for one layer."""

    def __init__(
        self,
        config: DecodePolicyConfig,
        *,
        residual_length: int,
        batch_size: int,
        num_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.float16,
        prefill_length: int = 0,
    ) -> None:
        config.validate(residual_length=residual_length)
        if batch_size < 1 or num_heads < 1 or head_dim < 1:
            raise ValueError(
                "batch_size, num_heads and head_dim must be >= 1, got "
                f"{batch_size}, {num_heads}, {head_dim}"
            )
        if prefill_length < 0:
            raise ValueError(f"prefill_length must be >= 0, got {prefill_length}")
        self.config = config
        self.residual_length = int(residual_length)
        self.obs_window = config.resolved_obs_window(self.residual_length)
        self.capacity = int(config.capacity)
        self.batch_size = int(batch_size)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.device = device
        self.dtype = dtype
        self.dtype_bytes = torch.empty((), dtype=dtype).element_size()
        self.prefill_length = int(prefill_length)

        slots = self.obs_window + 1
        self.obs_k = torch.zeros(
            (batch_size, num_heads, slots, head_dim), dtype=dtype, device=device
        )
        self.obs_v = torch.zeros_like(self.obs_k)
        self.obs_pos = torch.full(
            (batch_size, slots), -1, dtype=torch.long, device=device
        )
        self.obs_score = torch.zeros(
            (batch_size, slots), dtype=torch.float32, device=device
        )
        self.obs_valid = torch.zeros(
            (batch_size, slots), dtype=torch.bool, device=device
        )
        self.obs_head = 0
        self.obs_count = 0

        self.dyn_k = torch.zeros(
            (batch_size, num_heads, self.capacity, head_dim),
            dtype=dtype,
            device=device,
        )
        self.dyn_v = torch.zeros_like(self.dyn_k)
        self.dyn_pos = torch.full(
            (batch_size, self.capacity), -1, dtype=torch.long, device=device
        )
        self.dyn_score = torch.zeros(
            (batch_size, self.capacity), dtype=torch.float32, device=device
        )
        self.dyn_mask = torch.zeros(
            (batch_size, self.capacity), dtype=torch.bool, device=device
        )

        self.decided: List[set] = [set() for _ in range(batch_size)]
        self.admitted: List[set] = [set() for _ in range(batch_size)]
        self.last_position = torch.full(
            (batch_size,), int(prefill_length) - 1, dtype=torch.long, device=device
        )
        self.metrics = DecodeMetrics()
        self.events: List[DecideEvent] = []

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------
    @property
    def observation_size(self) -> int:
        return self.obs_window + 1

    def used_slots(self) -> torch.Tensor:
        """``[batch]`` number of dynamic slots in use."""
        return self.dyn_mask.sum(dim=1)

    def overhead_bytes(self) -> Dict[str, object]:
        return decode_overhead_bytes(
            capacity=self.capacity,
            obs_window=self.obs_window,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            dtype_bytes=self.dtype_bytes,
            batch_size=self.batch_size,
        )

    # ------------------------------------------------------------------
    # observation window
    # ------------------------------------------------------------------
    def append(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        """Add the newly generated token to the observation buffer.

        ``key``/``value`` are ``[batch, heads, 1, head_dim]`` post-RoPE FP
        tensors; ``positions`` is ``[batch]`` (the absolute cache position).
        Positions must be strictly increasing by one for every row, which makes
        future-token leakage impossible by construction.
        """
        if key.dim() != 4 or value.dim() != 4:
            raise ValueError(
                "key/value must be [batch, heads, 1, head_dim], got "
                f"{tuple(key.shape)} and {tuple(value.shape)}"
            )
        if key.shape[2] != 1 or value.shape[2] != 1:
            raise ValueError(
                "M4 only supports one new decode token per step, got "
                f"{key.shape[2]} and {value.shape[2]}"
            )
        if key.shape[:2] != value.shape[:2] or key.shape[3] != self.head_dim:
            raise ValueError("key and value shapes are inconsistent")
        if key.shape[0] != self.batch_size or key.shape[1] != self.num_heads:
            raise ValueError(
                f"expected batch={self.batch_size}, heads={self.num_heads}, got "
                f"{key.shape[0]}, {key.shape[1]}"
            )
        positions = torch.as_tensor(
            positions, dtype=torch.long, device=self.device
        ).reshape(-1)
        if positions.numel() == 1 and self.batch_size > 1:
            positions = positions.expand(self.batch_size)
        if positions.numel() != self.batch_size:
            raise ValueError(
                f"expected {self.batch_size} positions, got {positions.numel()}"
            )
        expected = self.last_position + 1
        if not torch.equal(positions, expected):
            raise ValueError(
                "decode positions must increase by one per row; expected "
                f"{expected.tolist()}, got {positions.tolist()}"
            )
        if (positions < self.prefill_length).any():
            raise ValueError(
                f"decode positions must be >= prefill_length={self.prefill_length}"
            )
        if self.obs_count >= self.observation_size:
            raise RuntimeError(
                "observation buffer overflow: finalize_step() was not called"
            )

        tail = (self.obs_head + self.obs_count) % self.observation_size
        self.obs_k[:, :, tail, :] = key[:, :, 0, :]
        self.obs_v[:, :, tail, :] = value[:, :, 0, :]
        self.obs_pos[:, tail] = positions
        self.obs_score[:, tail] = 0.0
        self.obs_valid[:, tail] = True
        self.obs_count += 1
        self.last_position = positions.clone()

        self.metrics.steps += 1
        self.metrics.observations += self.obs_count
        self.metrics.peak_observation_tokens = max(
            self.metrics.peak_observation_tokens, self.obs_count
        )
    # 将最新query的注意力助质量，追加到窗口里的各个token
    def accumulate_attention(self, probabilities: torch.Tensor) -> None:
        """Accumulate the newest query's probability mass on buffered tokens."""
        if self.config.score_mode != "attention":
            return
        if self.obs_count == 0:
            return
        key_len = int(probabilities.shape[-1])
        if key_len < 1:
            raise ValueError("probabilities have no keys")
        if (self.obs_pos[self.obs_valid] >= key_len).any():
            raise ValueError(
                "observation positions exceed the attention key length"
            )
        safe_positions = self.obs_pos.clamp_min(0)
        contribution = gather_attention_scores(probabilities, safe_positions)
        self.obs_score = update_running_scores(
            self.obs_score,
            contribution,
            self.obs_valid,
            decay=self.config.score_decay,
        )
        self.metrics.score_updates += 1

    def _slot_scores(self, slot: int) -> torch.Tensor:
        if self.config.score_mode == "key_norm":
            return key_norm_token_scores(self.obs_k[:, :, slot : slot + 1, :])[:, 0]
        return self.obs_score[:, slot].float()

    # ------------------------------------------------------------------
    # decisions
    # ------------------------------------------------------------------
    def finalize_step(self, observed_len: Optional[int] = None) -> List[DecideEvent]:
        """Decide every token that has left the observation window.

        Called after attention and score accumulation, before the KIVI cache
        update.  ``observed_len`` is the number of cached keys including the
        new token; it is used to assert that no future position is protected.
        """
        events: List[DecideEvent] = []
        while self.obs_count > self.obs_window:
            slot = self.obs_head
            events.extend(self._decide(slot, observed_len))
            self.obs_valid[:, slot] = False
            self.obs_pos[:, slot] = -1
            self.obs_score[:, slot] = 0.0
            self.obs_head = (self.obs_head + 1) % self.observation_size
            self.obs_count -= 1
        if (
            self.config.reorder_every > 0
            and self.metrics.steps > 0
            and self.metrics.steps % self.config.reorder_every == 0
        ):
            self.reorder()
        self.events.extend(events)
        return events

    def _decide(
        self, slot: int, observed_len: Optional[int]
    ) -> List[DecideEvent]:
        if not bool(self.obs_valid[:, slot].all()):
            raise RuntimeError(
                "the observation ring is ragged across batch rows; M4 expects "
                "equal-length decode rows"
            )
        positions = self.obs_pos[:, slot]
        if observed_len is not None and (positions >= int(observed_len)).any():
            raise ValueError(
                f"causal-mask violation: positions {positions.tolist()} are not "
                f"below observed_len={observed_len}"
            )
        scores = self._slot_scores(slot)

        if self.capacity == 0:
            keep = torch.zeros(self.batch_size, dtype=torch.bool, device=self.device)
            evict = torch.full_like(positions, -1)
        elif self.config.policy == "threshold":
    #           (scores >= threshold) & has_free
    #           槽满时直接拒绝，不替换
            has_free = ~self.dyn_mask.all(dim=1)
            keep = threshold_decisions(scores, has_free, self.config.threshold)
            evict = torch.full_like(positions, -1)
        else:
            # 有槽则keep，槽满淘汰最低分
            keep, evict = rank_decisions(scores, self.dyn_score, self.dyn_mask)
        if not torch.isfinite(scores).all():
            raise ValueError("decode scores must be finite")

        events: List[DecideEvent] = []
        for row in range(self.batch_size):
            position = int(positions[row])
            score = float(scores[row])
            if position in self.decided[row]:
                raise RuntimeError(
                    f"row {row}: token {position} was decided twice "
                    "(one-way conversion violated)"
                )
            if keep[row].item():
                if position in self.admitted[row]:
                    raise RuntimeError(
                        f"row {row}: token {position} re-admitted after eviction"
                    )
                slot_index = int(evict[row])
                evicted_position = -1
                evicted_score = 0.0
                if slot_index < 0:
                    free = (~self.dyn_mask[row]).nonzero(as_tuple=False)
                    if free.numel() == 0:
                        raise RuntimeError(
                            f"row {row}: policy kept token {position} without a "
                            "free or evictable slot"
                        )
                    slot_index = int(free[0, 0])
                else:
                    if not bool(self.dyn_mask[row, slot_index]):
                        raise RuntimeError(
                            f"row {row}: policy chose empty slot {slot_index}"
                        )
                    evicted_position = int(self.dyn_pos[row, slot_index])
                    evicted_score = float(self.dyn_score[row, slot_index])
                    self._clear_slot(row, slot_index)
                    self.metrics.evicted += 1
                self._write_slot(row, slot_index, slot, position, score)
                self.admitted[row].add(position)
                self.metrics.kept += 1
                if evicted_position < 0:
                    self.metrics.admitted_to_free_slot += 1
                events.append(
                    DecideEvent(
                        row=row,
                        position=position,
                        score=score,
                        action="keep",
                        slot=slot_index,
                        evicted_position=evicted_position,
                        evicted_score=evicted_score,
                    )
                )
            else:
                if self.config.policy == "threshold":
                    self.metrics.threshold_rejects += 1
                else:
                    self.metrics.rank_rejects += 1
                self.metrics.quantized += 1
                events.append(
                    DecideEvent(
                        row=row, position=position, score=score, action="quantize"
                    )
                )
            self.decided[row].add(position)
            self.metrics.decisions += 1
            self.metrics.peak_used_slots = max(
                self.metrics.peak_used_slots, int(self.dyn_mask[row].sum())
            )
        return events

    def _write_slot(
        self,
        row: int,
        slot: int,
        source_slot: int,
        position: int,
        score: float,
    ) -> None:
        self.dyn_pos[row, slot] = int(position)
        self.dyn_score[row, slot] = float(score)
        self.dyn_mask[row, slot] = True
        self.dyn_k[row, :, slot, :] = self.obs_k[row, :, source_slot, :]
        self.dyn_v[row, :, slot, :] = self.obs_v[row, :, source_slot, :]

    def _clear_slot(self, row: int, slot: int) -> None:
        self.dyn_pos[row, slot] = -1
        self.dyn_score[row, slot] = 0.0
        self.dyn_mask[row, slot] = False
        self.dyn_k[row, :, slot, :] = 0
        self.dyn_v[row, :, slot, :] = 0

    # ------------------------------------------------------------------
    # read path / layout
    # ------------------------------------------------------------------
    def protect(
        self,
        quantized: Optional[torch.Tensor],
        *,
        side: str = "k",
    ) -> Optional[torch.Tensor]:
        """Overwrite dynamic FP positions in a combined K or V read tensor.

        ``quantized`` is the cache read *after* the static-protection overwrite
        and, for K, after concatenating the recent FP window.  Positions beyond
        the tensor (not quantised yet and not in the FP window) are skipped;
        they are covered by KIVI's own FP window or will be quantised later.
        """
        if quantized is None or self.capacity == 0:
            return quantized
        if not self.dyn_mask.any():
            return quantized
        if side not in ("k", "v"):
            raise ValueError(f"side must be 'k' or 'v', got {side!r}")
        values = self.dyn_k if side == "k" else self.dyn_v
        if quantized.shape[0] != self.batch_size or quantized.shape[1] != self.num_heads:
            raise ValueError(
                f"quantized cache shape {tuple(quantized.shape[:2])} does not "
                f"match batch={self.batch_size}, heads={self.num_heads}"
            )
        output = quantized.clone()
        length = int(quantized.shape[2])
        for row in range(self.batch_size):
            used = self.dyn_mask[row]
            if not used.any():
                continue
            positions = self.dyn_pos[row][used]
            if (positions < 0).any() or (positions >= length).any():
                raise ValueError(
                    f"row {row}: dynamic positions {positions.tolist()} fall "
                    f"outside the {length}-token read cache"
                )
            live_values = values[row][:, used, :]
            output[row, :, positions, :] = live_values.to(output.dtype)
        return output

    def reorder(self) -> None:
        """Stable descending-score compaction; membership is unchanged."""
        if self.capacity == 0:
            return
        order = reorder_order(self.dyn_score, self.dyn_mask)
        index = order.unsqueeze(1).unsqueeze(-1)  # [B, 1, C, 1]
        self.dyn_k = torch.gather(
            self.dyn_k, 2, index.expand(-1, self.num_heads, -1, self.head_dim)
        )
        self.dyn_v = torch.gather(
            self.dyn_v, 2, index.expand(-1, self.num_heads, -1, self.head_dim)
        )
        self.dyn_pos = torch.gather(self.dyn_pos, 1, order)
        self.dyn_score = torch.gather(self.dyn_score, 1, order)
        self.dyn_mask = torch.gather(self.dyn_mask, 1, order)
        self.metrics.reorders += 1

    # ------------------------------------------------------------------
    # timing / validation
    # ------------------------------------------------------------------
    def add_policy_seconds(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("seconds must be >= 0")
        self.metrics.policy_seconds += float(seconds)

    def state_dict(self) -> Dict[str, object]:
        return {
            "obs_window": self.obs_window,
            "observation_size": self.observation_size,
            "obs_head": self.obs_head,
            "obs_count": self.obs_count,
            "dyn_pos": self.dyn_pos.detach().clone(),
            "dyn_score": self.dyn_score.detach().clone(),
            "dyn_mask": self.dyn_mask.detach().clone(),
            "used_slots": self.used_slots().tolist(),
            "metrics": self.metrics.to_dict(),
        }

    def validate(self) -> "DynamicSlotTracker":
        """Check the budget / one-way / causality invariants."""
        if not (0 <= self.obs_count <= self.observation_size):
            raise AssertionError("observation count out of range")
        if not (0 <= self.obs_head < self.observation_size):
            raise AssertionError("observation head out of range")
        if self.dyn_mask.any() and (self.dyn_pos[self.dyn_mask] < 0).any():
            raise AssertionError("occupied dynamic slot has no position")
        for row in range(self.batch_size):
            used = self.dyn_mask[row]
            positions = self.dyn_pos[row][used].tolist()
            if len(positions) != len(set(positions)):
                raise AssertionError(f"row {row}: duplicate dynamic positions")
            if any(position < self.prefill_length for position in positions):
                raise AssertionError(
                    f"row {row}: dynamic position inside the prefill region"
                )
            if any(
                position >= int(self.last_position[row]) + 1
                for position in positions
            ):
                raise AssertionError(f"row {row}: future dynamic position")
            if any(position not in self.decided[row] for position in positions):
                raise AssertionError(
                    f"row {row}: dynamic token without a recorded decision"
                )
        return self
