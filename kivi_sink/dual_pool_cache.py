# coding=utf-8
"""Logical dual-pool KIVI cache (M5).

The cache mirrors the KIVI update schedule but keeps the three logical segments
from :mod:`kivi_sink.cache_state` physically separate:

- a **quantised pool** storing uint8 codes plus per-group scale/min.  Protected
  tokens are compacted out, so the pool only holds tokens that actually read
  back at low precision;
- an **FP protected pool** holding scattered FP K/V rows for sink-selected
  tokens that have left the recent window;
- a **recent window** holding the contiguous latest ``residual_length`` tokens.

The schedule matches ``kivi_sink.prototype._prefill_cache`` /
``_update_decode_cache`` exactly:

- prefill quantises K up to ``T - T % residual_length`` and V up to
  ``max(0, T - residual_length)``;
- decode first appends the new token to the FP window (``append``), then, after
  attention has read it, ``finalize_step`` quantises a full K block or slides the
  oldest V token out.

That order is deliberate: the dense prototype reads the just-added FP token
before quantising it, and M5 must be numerically indistinguishable.  Callers
must therefore follow ``append -> read -> finalize_step`` for every decode step.

``DualPoolCache`` never imports ``models/``; it is a pure-PyTorch logical
prototype and makes no CUDA-kernel or memory-savings claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from kivi_sink.cache_state import SegmentLayout
from kivi_sink.fake_quant import (
    quantize_k_codes,
    quantize_v_codes,
)
from kivi_sink.segmented_attention import Segment

__all__ = [
    "DualPoolCache",
    "DualPoolSegments",
    "DynamicOverlay",
    "QuantizedKRow",
    "QuantizedVRow",
    "dynamic_overlay_from_tracker",
    "empty_segment",
]


# ---------------------------------------------------------------------------
# compact quantised rows
# ---------------------------------------------------------------------------


@dataclass
class QuantizedKRow:
    """Per-channel K codes, compacted over the live (non-protected) tokens.

    ``group_ids`` maps every stored code back to its KIVI token-group, so the
    code grid never changes when protected rows are removed.
    """

    codes: torch.Tensor  # [heads, head_dim, tokens] uint8
    positions: torch.Tensor  # [tokens] long
    group_ids: torch.Tensor  # [tokens] long
    scale: torch.Tensor  # [heads, head_dim, groups]
    mn: torch.Tensor  # [heads, head_dim, groups]
    group_size: int

    @property
    def num_tokens(self) -> int:
        return int(self.positions.numel())

    def dequantize(self) -> torch.Tensor:
        """Return ``[heads, tokens, head_dim]`` dequantised keys."""
        if self.num_tokens == 0:
            heads, head_dim, _ = self.codes.shape
            return self.codes.new_empty((heads, 0, head_dim), dtype=torch.float16)
        scale = self.scale[..., self.group_ids]
        mn = self.mn[..., self.group_ids]
        values = self.codes.to(torch.float16) * scale + mn
        return values.transpose(1, 2)

    def append_block(
        self,
        codes: torch.Tensor,
        positions: torch.Tensor,
        group_ids: torch.Tensor,
        scale: torch.Tensor,
        mn: torch.Tensor,
    ) -> None:
        if positions.numel() == 0:
            # Still keep the new group parameters so ``group_ids`` stay valid.
            self.scale = torch.cat([self.scale, scale], dim=-1)
            self.mn = torch.cat([self.mn, mn], dim=-1)
            return
        self.codes = torch.cat([self.codes, codes], dim=-1)
        self.positions = torch.cat([self.positions, positions.to(self.positions)])
        self.group_ids = torch.cat([self.group_ids, group_ids.to(self.group_ids)])
        self.scale = torch.cat([self.scale, scale], dim=-1)
        self.mn = torch.cat([self.mn, mn], dim=-1)

    def tensor_items(self) -> Iterable[Tuple[str, torch.Tensor]]:
        yield "quant_codes", self.codes
        yield "quant_scale", self.scale
        yield "quant_scale", self.mn
        yield "metadata", self.positions
        yield "metadata", self.group_ids


@dataclass
class QuantizedVRow:
    """Per-token V codes, compacted over the live (non-protected) tokens."""

    codes: torch.Tensor  # [heads, tokens, head_dim] uint8
    positions: torch.Tensor  # [tokens] long
    scale: torch.Tensor  # [heads, tokens, groups]
    mn: torch.Tensor  # [heads, tokens, groups]
    group_size: int

    @property
    def num_tokens(self) -> int:
        return int(self.positions.numel())

    def dequantize(self) -> torch.Tensor:
        """Return ``[heads, tokens, head_dim]`` dequantised values."""
        if self.num_tokens == 0:
            heads, _, head_dim = self.codes.shape
            return self.codes.new_empty((heads, 0, head_dim), dtype=torch.float16)
        heads, tokens, head_dim = self.codes.shape
        groups = head_dim // self.group_size
        data = self.codes.reshape(
            heads, tokens, groups, self.group_size
        ).to(torch.float16)
        values = data * self.scale.unsqueeze(-1) + self.mn.unsqueeze(-1)
        return values.reshape(heads, tokens, head_dim)

    def append_token(self, code, position: int, scale, mn) -> None:
        self.codes = torch.cat([self.codes, code.unsqueeze(1)], dim=1)
        self.positions = torch.cat(
            [
                self.positions,
                torch.tensor([position], dtype=self.positions.dtype, device=self.positions.device),
            ]
        )
        self.scale = torch.cat([self.scale, scale.unsqueeze(1)], dim=1)
        self.mn = torch.cat([self.mn, mn.unsqueeze(1)], dim=1)

    def tensor_items(self) -> Iterable[Tuple[str, torch.Tensor]]:
        yield "quant_codes", self.codes
        yield "quant_scale", self.scale
        yield "quant_scale", self.mn
        yield "metadata", self.positions


@dataclass
class _FPRow:
    """Scattered FP K/V rows belonging to one batch row."""

    values: torch.Tensor  # [heads, tokens, head_dim]
    positions: torch.Tensor  # [tokens] long

    @property
    def num_tokens(self) -> int:
        return int(self.positions.numel())

    def append(self, values: torch.Tensor, positions: torch.Tensor) -> None:
        if positions.numel() == 0:
            return
        self.values = torch.cat([self.values, values], dim=1)
        self.positions = torch.cat(
            [self.positions, positions.to(self.positions)]
        )

    def tensor_items(self) -> Iterable[Tuple[str, torch.Tensor]]:
        if self.values.numel():
            yield "fp", self.values
        yield "metadata", self.positions


# ---------------------------------------------------------------------------
# dynamic-slot overlay (M4)
# ---------------------------------------------------------------------------


@dataclass
class DynamicOverlay:
    """FP tokens kept by the M4 decode policy, merged at read time.

    Dynamic slots are an *overlay*: the compact quantised pool may still hold a
    (now unused) code for the token, exactly like M4's ``tracker.protect``
    overwrite.  :meth:`DualPoolCache.segments` removes those positions from the
    quantised segment and appends the FP values to the FP segment.
    """

    positions: torch.Tensor  # [batch, capacity] long (-1 = free)
    mask: torch.Tensor  # [batch, capacity] bool
    key: torch.Tensor  # [batch, heads, capacity, head_dim]
    value: torch.Tensor  # [batch, heads, capacity, head_dim]

    def __post_init__(self) -> None:
        if self.positions.shape != self.mask.shape:
            raise ValueError("dynamic positions and mask must have the same shape")
        if self.positions.dim() != 2:
            raise ValueError("dynamic positions must be [batch, capacity]")
        if self.key.dim() != 4:
            raise ValueError("dynamic key must be [batch, heads, capacity, dim]")
        if self.key.shape[0] != self.positions.shape[0]:
            raise ValueError("dynamic key batch does not match positions")
        if self.key.shape[2] != self.positions.shape[1]:
            raise ValueError("dynamic key capacity does not match positions")
        if self.value.shape != self.key.shape:
            raise ValueError("dynamic key/value shapes must match")


def dynamic_overlay_from_tracker(tracker) -> Optional[DynamicOverlay]:
    """Build an overlay from a :class:`kivi_sink.dynamic_slots.DynamicSlotTracker`."""
    if tracker is None or int(getattr(tracker, "capacity", 0)) == 0:
        return None
    if not bool(tracker.dyn_mask.any()):
        return None
    return DynamicOverlay(
        positions=tracker.dyn_pos,
        mask=tracker.dyn_mask,
        key=tracker.dyn_k,
        value=tracker.dyn_v,
    )


# ---------------------------------------------------------------------------
# segment construction
# ---------------------------------------------------------------------------


def empty_segment(
    batch: int, heads: int, head_dim: int, dtype: torch.dtype, device
) -> Segment:
    values = torch.empty((batch, heads, 0, head_dim), dtype=dtype, device=device)
    positions = torch.empty((batch, 0), dtype=torch.long, device=device)
    return Segment(values=values, positions=positions, mask=positions.bool())


@dataclass
class DualPoolSegments:
    """The two read segments for K and V, ready for segmented attention."""

    k_fp: Segment
    k_quant: Segment
    v_fp: Segment
    v_quant: Segment

    @property
    def fp(self) -> Tuple[Segment, Segment]:
        return self.k_fp, self.v_fp

    @property
    def quant(self) -> Tuple[Segment, Segment]:
        return self.k_quant, self.v_quant


def _gather_positions(
    value_map: Dict[int, torch.Tensor],
    positions: Sequence[int],
    device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Concatenate a position->``[H, 1, D]`` map in the requested order."""
    sorted_positions = sorted(int(position) for position in positions)
    if value_map:
        sample = next(iter(value_map.values()))
        empty = sample.new_empty((sample.shape[0], 0, sample.shape[2]))
    else:  # pragma: no cover - a legal cache always has at least one position
        empty = torch.empty((0, 0, 0))
    if not sorted_positions:
        return empty, torch.empty(0, dtype=torch.long, device=device)
    values = torch.cat([value_map[position] for position in sorted_positions], dim=1)
    positions_tensor = torch.as_tensor(
        sorted_positions, dtype=torch.long, device=device
    )
    return values, positions_tensor


def _pad_rows(
    rows: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    *,
    heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device,
) -> Segment:
    """Pad per-row ``(values [H, N, D], positions [N])`` into one batch."""
    batch = len(rows)
    max_tokens = max((int(positions.numel()) for _, positions in rows), default=0)
    values = torch.zeros(
        (batch, heads, max_tokens, head_dim), dtype=dtype, device=device
    )
    positions = torch.full(
        (batch, max_tokens), -1, dtype=torch.long, device=device
    )
    mask = torch.zeros((batch, max_tokens), dtype=torch.bool, device=device)
    for row, (row_values, row_positions) in enumerate(rows):
        count = int(row_positions.numel())
        if count == 0:
            continue
        values[row, :, :count, :] = row_values.to(dtype)
        positions[row, :count] = row_positions.to(device)
        mask[row, :count] = True
    return Segment(values=values, positions=positions, mask=mask)


# ---------------------------------------------------------------------------
# the cache
# ---------------------------------------------------------------------------


class DualPoolCache:
    """Logical three-segment cache for one attention layer.

    Construct with :meth:`from_prefill`, then per decode step call
    ``append``, read via ``segments`` and finally ``finalize_step``.
    """

    def __init__(
        self,
        *,
        batch_size: int,
        num_heads: int,
        head_dim: int,
        group_size: int,
        k_bits: int,
        v_bits: int,
        residual_length: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        for name, value in (
            ("batch_size", batch_size),
            ("num_heads", num_heads),
            ("head_dim", head_dim),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive int, got {value!r}")
        if group_size < 1 or residual_length < 1:
            raise ValueError("group_size and residual_length must be >= 1")
        if residual_length % group_size != 0:
            raise ValueError(
                f"residual_length={residual_length} must be a multiple of "
                f"group_size={group_size}"
            )
        if head_dim % group_size != 0:
            raise ValueError(
                f"head_dim={head_dim} must be a multiple of group_size={group_size}"
            )
        if k_bits not in (2, 4, 8) or v_bits not in (2, 4, 8):
            raise ValueError("k_bits and v_bits must be 2, 4 or 8")
        self.batch_size = int(batch_size)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.group_size = int(group_size)
        self.k_bits = int(k_bits)
        self.v_bits = int(v_bits)
        self.residual_length = int(residual_length)
        self.dtype = dtype
        self.value_dtype = torch.promote_types(dtype, torch.float16)
        self.device = device

        self.length = 0
        self.quant_len_k = 0
        self.quant_len_v = 0
        self.k_recent: Optional[torch.Tensor] = None
        self.v_recent: Optional[torch.Tensor] = None
        self.k_rows: List[QuantizedKRow] = []
        self.v_rows: List[QuantizedVRow] = []
        self.k_fp: List[_FPRow] = []
        self.v_fp: List[_FPRow] = []
        self.static_positions: List[List[int]] = [
            [] for _ in range(self.batch_size)
        ]
        self._static_sets: List[set] = [set() for _ in range(self.batch_size)]

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    @classmethod
    def from_prefill(
        cls,
        key: torch.Tensor,
        value: torch.Tensor,
        selection,
        *,
        group_size: int,
        k_bits: int,
        v_bits: int,
        residual_length: int,
    ) -> "DualPoolCache":
        if key.dim() != 4 or value.dim() != 4:
            raise ValueError(
                "key/value must be [batch, heads, seq, head_dim], got "
                f"{tuple(key.shape)} and {tuple(value.shape)}"
            )
        if key.shape != value.shape:
            raise ValueError("key and value shapes must match")
        batch, heads, seq_len, head_dim = key.shape
        if seq_len < 1:
            raise ValueError("prefill length must be >= 1")
        cache = cls(
            batch_size=batch,
            num_heads=heads,
            head_dim=head_dim,
            group_size=group_size,
            k_bits=k_bits,
            v_bits=v_bits,
            residual_length=residual_length,
            dtype=key.dtype,
            device=key.device,
        )
        cache.length = int(seq_len)
        cache.static_positions = _selection_positions(selection, batch, seq_len)
        cache._static_sets = [set(row) for row in cache.static_positions]
        cache.k_rows = [_empty_k_row(cache) for _ in range(batch)]
        cache.v_rows = [_empty_v_row(cache) for _ in range(batch)]
        cache.k_fp = [_empty_fp_row(cache) for _ in range(batch)]
        cache.v_fp = [_empty_fp_row(cache) for _ in range(batch)]

        # K: prefix ``[0, T - T % R)`` is quantised; ``protected`` rows are
        # compacted out into the FP pool.
        cache.quant_len_k = seq_len - (seq_len % cache.residual_length)
        if cache.quant_len_k > 0:
            codes, scale, mn = quantize_k_codes(
                key[:, :, : cache.quant_len_k], cache.group_size, cache.k_bits
            )
            all_positions = torch.arange(
                cache.quant_len_k, dtype=torch.long, device=key.device
            )
            for row in range(batch):
                protected = [
                    position
                    for position in cache.static_positions[row]
                    if position < cache.quant_len_k
                ]
                protected_tensor = torch.as_tensor(
                    protected, dtype=torch.long, device=key.device
                )
                keep = torch.ones(
                    cache.quant_len_k, dtype=torch.bool, device=key.device
                )
                keep[protected_tensor] = False
                live = all_positions[keep]
                cache.k_rows[row] = QuantizedKRow(
                    codes=codes[row][:, :, live],
                    positions=live,
                    group_ids=live // cache.group_size,
                    scale=scale[row],
                    mn=mn[row],
                    group_size=cache.group_size,
                )
                if protected_tensor.numel():
                    cache.k_fp[row].append(
                        key[row][:, protected_tensor, :], protected_tensor
                    )
        if cache.quant_len_k < seq_len:
            cache.k_recent = key[:, :, cache.quant_len_k :]

        # V: prefix ``[0, max(0, T - R))`` is quantised.
        cache.quant_len_v = max(0, seq_len - cache.residual_length)
        if cache.quant_len_v > 0:
            codes, scale, mn = quantize_v_codes(
                value[:, :, : cache.quant_len_v], cache.group_size, cache.v_bits
            )
            for row in range(batch):
                protected = [
                    position
                    for position in cache.static_positions[row]
                    if position < cache.quant_len_v
                ]
                protected_tensor = torch.as_tensor(
                    protected, dtype=torch.long, device=key.device
                )
                keep = torch.ones(
                    cache.quant_len_v, dtype=torch.bool, device=key.device
                )
                keep[protected_tensor] = False
                positions = torch.arange(
                    cache.quant_len_v, dtype=torch.long, device=key.device
                )[keep]
                cache.v_rows[row] = QuantizedVRow(
                    codes=codes[row][:, keep, :],
                    positions=positions,
                    scale=scale[row][:, keep, :],
                    mn=mn[row][:, keep, :],
                    group_size=cache.group_size,
                )
                if protected_tensor.numel():
                    cache.v_fp[row].append(
                        value[row][:, protected_tensor, :], protected_tensor
                    )
        if cache.quant_len_v < seq_len:
            cache.v_recent = value[:, :, cache.quant_len_v :]
        return cache.validate()

    # ------------------------------------------------------------------
    # decode schedule
    # ------------------------------------------------------------------
    def append(self, key: torch.Tensor, value: torch.Tensor) -> None:
        """Add one new token to the recent FP window (no quantisation yet)."""
        self._check_step(key, value)
        self.k_recent = (
            key if self.k_recent is None else torch.cat([self.k_recent, key], dim=2)
        )
        self.v_recent = (
            value if self.v_recent is None else torch.cat([self.v_recent, value], dim=2)
        )
        self.length += 1

    def finalize_step(self) -> Dict[str, int]:
        """Apply the KIVI block/slide update after attention has read the token."""
        quantised_k = 0
        quantised_v = 0
        protected_k = 0
        protected_v = 0

        residual = self.residual_length
        if self.k_recent is not None and self.k_recent.shape[2] == residual:
            base = self.quant_len_k
            codes, scale, mn = quantize_k_codes(
                self.k_recent, self.group_size, self.k_bits
            )
            local = torch.arange(residual, dtype=torch.long, device=self.device)
            for row in range(self.batch_size):
                protected = [
                    position
                    for position in self.static_positions[row]
                    if base <= position < base + residual
                ]
                local_protected = [position - base for position in protected]
                protected_tensor = torch.as_tensor(
                    local_protected, dtype=torch.long, device=self.device
                )
                keep = torch.ones(residual, dtype=torch.bool, device=self.device)
                keep[protected_tensor] = False
                live = local[keep]
                self.k_rows[row].append_block(
                    codes=codes[row][:, :, live],
                    positions=base + live,
                    group_ids=base // self.group_size + live // self.group_size,
                    scale=scale[row],
                    mn=mn[row],
                )
                if protected_tensor.numel():
                    self.k_fp[row].append(
                        self.k_recent[row][:, protected_tensor, :],
                        base + protected_tensor,
                    )
                protected_k += int(protected_tensor.numel())
                quantised_k += int(live.numel())
            self.quant_len_k += residual
            self.k_recent = None

        while self.v_recent is not None and self.v_recent.shape[2] > residual:
            position = self.quant_len_v
            oldest = self.v_recent[:, :, :1, :]
            codes, scale, mn = quantize_v_codes(
                oldest, self.group_size, self.v_bits
            )
            for row in range(self.batch_size):
                if position in self._static_sets[row]:
                    self.v_fp[row].append(
                        self.v_recent[row, :, :1, :],
                        torch.tensor([position], dtype=torch.long, device=self.device),
                    )
                    protected_v += 1
                else:
                    self.v_rows[row].append_token(
                        codes[row, :, 0, :],
                        position,
                        scale[row, :, 0, :],
                        mn[row, :, 0, :],
                    )
                    quantised_v += 1
            self.v_recent = self.v_recent[:, :, 1:, :].contiguous()
            self.quant_len_v += 1

        return {
            "quantised_k": quantised_k,
            "quantised_v": quantised_v,
            "protected_k": protected_k,
            "protected_v": protected_v,
        }

    # ------------------------------------------------------------------
    # layouts / segments
    # ------------------------------------------------------------------
    def layouts(self, dynamic: Optional[DynamicOverlay] = None) -> Tuple[List[SegmentLayout], List[SegmentLayout]]:
        """Per-row K/V segment layouts (dynamic overlay included)."""
        k_layouts = []
        v_layouts = []
        for row in range(self.batch_size):
            # ``static_positions`` keeps the whole selection, including tokens
            # still inside the recent window, so the layout can report them as
            # ``protected_recent`` (they need no extra FP slot).
            static_k = self.static_positions[row]
            static_v = self.static_positions[row]
            dynamic_positions = self._dynamic_positions(row, dynamic)
            k_protected = sorted(set(static_k) | {
                position for position in dynamic_positions if position < self.quant_len_k
            })
            v_protected = sorted(set(static_v) | {
                position for position in dynamic_positions if position < self.quant_len_v
            })
            k_layouts.append(
                SegmentLayout(self.length, self.quant_len_k, k_protected).validate()
            )
            v_layouts.append(
                SegmentLayout(self.length, self.quant_len_v, v_protected).validate()
            )
        return k_layouts, v_layouts

    def attention_layouts(
        self, dynamic: Optional[DynamicOverlay] = None
    ) -> List[SegmentLayout]:
        """Joint K/V partition used by segmented attention.

        K and V do not share a quantised-prefix boundary during prefill/decode
        (K quantises in ``residual_length`` blocks, V slides one token at a
        time).  Attention still needs K/V tokens paired by absolute position, so
        the segments are the **union of the two FP sets** and the complement:
        positions that are FP on either side form the FP segment (the other
        side's value is then dequantised) and positions quantised on both sides
        form the quantised segment.  This is a computation partition, not a
        claim that both sides share one precision boundary.
        """
        layouts = []
        for row in range(self.batch_size):
            k_values, k_fp = self._side_value_map(row, dynamic, "k")
            v_values, v_fp = self._side_value_map(row, dynamic, "v")
            self._check_coverage(row, "k", k_values)
            self._check_coverage(row, "v", v_values)
            joint_fp = {position for position in k_values if k_fp[position] or v_fp[position]}
            protected = sorted(position for position in joint_fp if position < min(
                self.quant_len_k, self.quant_len_v
            ))
            joint_quant_len = min(self.quant_len_k, self.quant_len_v)
            layouts.append(
                SegmentLayout(self.length, joint_quant_len, protected).validate()
            )
        return layouts

    def segments(self, dynamic: Optional[DynamicOverlay] = None) -> DualPoolSegments:
        """Build the batched FP and dequantised segments for attention."""
        k_fp_rows: List[Tuple[torch.Tensor, torch.Tensor]] = []
        k_quant_rows: List[Tuple[torch.Tensor, torch.Tensor]] = []
        v_fp_rows: List[Tuple[torch.Tensor, torch.Tensor]] = []
        v_quant_rows: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for row in range(self.batch_size):
            k_values, k_fp = self._side_value_map(row, dynamic, "k")
            v_values, v_fp = self._side_value_map(row, dynamic, "v")
            self._check_coverage(row, "k", k_values)
            self._check_coverage(row, "v", v_values)

            fp_positions = [
                position
                for position in range(self.length)
                if k_fp.get(position, False) or v_fp.get(position, False)
            ]
            quant_positions = [
                position
                for position in range(self.length)
                if position not in set(fp_positions)
            ]
            k_fp_rows.append(
                _gather_positions(k_values, fp_positions, self.device)
            )
            k_quant_rows.append(
                _gather_positions(k_values, quant_positions, self.device)
            )
            v_fp_rows.append(
                _gather_positions(v_values, fp_positions, self.device)
            )
            v_quant_rows.append(
                _gather_positions(v_values, quant_positions, self.device)
            )

        kwargs = dict(
            heads=self.num_heads,
            head_dim=self.head_dim,
            dtype=self.value_dtype,
            device=self.device,
        )
        return DualPoolSegments(
            k_fp=_pad_rows(k_fp_rows, **kwargs),
            k_quant=_pad_rows(k_quant_rows, **kwargs),
            v_fp=_pad_rows(v_fp_rows, **kwargs),
            v_quant=_pad_rows(v_quant_rows, **kwargs),
        )

    def _side_value_map(
        self, row: int, dynamic: Optional[DynamicOverlay], side: str
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, bool]]:
        """Read values and FP flags for every position on one side."""
        if side == "k":
            fp_row = self.k_fp[row]
            quant_row = self.k_rows[row]
            quant_len = self.quant_len_k
            recent = self.k_recent
        elif side == "v":
            fp_row = self.v_fp[row]
            quant_row = self.v_rows[row]
            quant_len = self.quant_len_v
            recent = self.v_recent
        else:
            raise ValueError(f"side must be 'k' or 'v', got {side!r}")

        values: Dict[int, torch.Tensor] = {}
        is_fp: Dict[int, bool] = {}
        for index, position in enumerate(fp_row.positions.tolist()):
            values[int(position)] = fp_row.values[:, index : index + 1, :]
            is_fp[int(position)] = True

        dynamic_positions = set(self._dynamic_positions(row, dynamic))
        if dynamic is not None:
            source = dynamic.key if side == "k" else dynamic.value
            for position in dynamic_positions:
                if position >= quant_len or self._is_static(row, position):
                    # Already covered by the recent window or the static pool.
                    continue
                slot = self._dynamic_slot(dynamic, row, position)
                values[position] = source[row, :, slot, :].unsqueeze(1)
                is_fp[position] = True

        if recent is not None:
            for index in range(self.length - quant_len):
                position = quant_len + index
                if position not in values:
                    values[position] = recent[row, :, index : index + 1, :]
                    is_fp[position] = True

        if quant_row.num_tokens:
            quant_values = quant_row.dequantize()
            for index, position in enumerate(quant_row.positions.tolist()):
                position = int(position)
                if position in dynamic_positions:
                    # The dynamic overlay owns this position (FP wins).
                    continue
                values[position] = quant_values[:, index : index + 1, :]
                is_fp[position] = False
        return values, is_fp

    def _check_coverage(
        self, row: int, side: str, values: Dict[int, torch.Tensor]
    ) -> None:
        if len(values) != self.length:
            missing = sorted(set(range(self.length)) - set(values))
            raise AssertionError(
                f"row {row} {side}: value map covers {len(values)}/{self.length} "
                f"positions; missing {missing[:8]}"
            )

    # ------------------------------------------------------------------
    # validation / accounting
    # ------------------------------------------------------------------
    def validate(self, dynamic: Optional[DynamicOverlay] = None) -> "DualPoolCache":
        if self.length < 1:
            raise AssertionError("cache length must be >= 1")
        if not (0 <= self.quant_len_k <= self.length):
            raise AssertionError("quant_len_k out of range")
        if not (0 <= self.quant_len_v <= self.length):
            raise AssertionError("quant_len_v out of range")
        recent_k = 0 if self.k_recent is None else int(self.k_recent.shape[2])
        recent_v = 0 if self.v_recent is None else int(self.v_recent.shape[2])
        if recent_k != self.length - self.quant_len_k:
            raise AssertionError(
                f"K recent window has {recent_k} tokens, expected "
                f"{self.length - self.quant_len_k}"
            )
        if recent_v != self.length - self.quant_len_v:
            raise AssertionError(
                f"V recent window has {recent_v} tokens, expected "
                f"{self.length - self.quant_len_v}"
            )
        # The static partition only covers the three cache segments.  Dynamic
        # slots are an overlay on top of it (they may duplicate an unused low-bit
        # code), so validate them separately.
        k_layouts, v_layouts = self.layouts(None)
        for row, (k_layout, v_layout) in enumerate(zip(k_layouts, v_layouts)):
            self._validate_row(row, self.k_rows[row], self.k_fp[row], k_layout)
            self._validate_row(row, self.v_rows[row], self.v_fp[row], v_layout)
        if dynamic is not None:
            self._validate_dynamic(dynamic)
        # Coverage check for the joint attention partition (also validates the
        # three-segment layout once more).
        self.attention_layouts(dynamic)
        return self

    def _validate_dynamic(self, dynamic: DynamicOverlay) -> None:
        if dynamic.positions.shape[0] != self.batch_size:
            raise AssertionError("dynamic overlay batch does not match the cache")
        for row in range(self.batch_size):
            positions = dynamic.positions[row][dynamic.mask[row]].tolist()
            if len(positions) != len(set(positions)):
                raise AssertionError(f"row {row}: duplicate dynamic positions")
            for position in positions:
                if position < 0 or position >= self.length:
                    raise AssertionError(
                        f"row {row}: dynamic position {position} is out of range"
                    )

    def _validate_row(self, row: int, quant_row, fp_row: _FPRow, layout: SegmentLayout) -> None:
        expected_quant = layout.quantized_positions().tolist()
        actual_quant = quant_row.positions.tolist()
        if expected_quant != actual_quant:
            raise AssertionError(
                f"row {row}: quantised positions {actual_quant} do not match the "
                f"layout {expected_quant}"
            )
        expected_fp = layout.protected_quant.tolist()
        actual_fp = fp_row.positions.tolist()
        if expected_fp != actual_fp:
            raise AssertionError(
                f"row {row}: FP pool positions {actual_fp} do not match the "
                f"layout {expected_fp}"
            )
        if len(actual_quant) != len(set(actual_quant)):
            raise AssertionError(f"row {row}: duplicate quantised positions")
        if len(actual_fp) != len(set(actual_fp)):
            raise AssertionError(f"row {row}: duplicate FP positions")
        if set(actual_quant) & set(actual_fp):
            raise AssertionError(f"row {row}: quantised and FP pools overlap")

    def iter_tensors(self) -> Iterable[Tuple[str, torch.Tensor]]:
        """Yield ``(category, tensor)`` for every tensor this cache owns."""
        for row in self.k_rows:
            yield from row.tensor_items()
        for row in self.v_rows:
            yield from row.tensor_items()
        for row in self.k_fp:
            yield from row.tensor_items()
        for row in self.v_fp:
            yield from row.tensor_items()
        if self.k_recent is not None:
            yield "recent", self.k_recent
        if self.v_recent is not None:
            yield "recent", self.v_recent

    def memory_report(self) -> Dict[str, object]:
        from kivi_sink.memory_accounting import dual_pool_memory

        return dual_pool_memory(self)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _check_step(self, key: torch.Tensor, value: torch.Tensor) -> None:
        if key.dim() != 4 or value.dim() != 4:
            raise ValueError("key/value must be [batch, heads, 1, head_dim]")
        if key.shape != value.shape:
            raise ValueError("key and value shapes must match")
        if key.shape[2] != 1:
            raise ValueError(
                f"M5 decode supports one new token per step, got {key.shape[2]}"
            )
        expected = (self.batch_size, self.num_heads, 1, self.head_dim)
        if tuple(key.shape) != expected:
            raise ValueError(
                f"expected key shape {expected}, got {tuple(key.shape)}"
            )

    def _dynamic_positions(
        self, row: int, dynamic: Optional[DynamicOverlay]
    ) -> List[int]:
        if dynamic is None:
            return []
        positions = dynamic.positions[row][dynamic.mask[row]]
        return sorted({int(position) for position in positions.tolist()})

    def _dynamic_slot(
        self, dynamic: DynamicOverlay, row: int, position: int
    ) -> int:
        matches = (dynamic.positions[row] == int(position)) & dynamic.mask[row]
        slots = matches.nonzero(as_tuple=False).reshape(-1)
        if slots.numel() != 1:
            raise ValueError(
                f"row {row}: dynamic position {position} is not stored in exactly "
                "one slot"
            )
        return int(slots[0])

    def _is_static(self, row: int, position: int) -> bool:
        return int(position) in self._static_sets[row]


# ---------------------------------------------------------------------------
# small constructors
# ---------------------------------------------------------------------------


def _empty_k_row(cache: DualPoolCache) -> QuantizedKRow:
    return QuantizedKRow(
        codes=torch.empty(
            (cache.num_heads, cache.head_dim, 0),
            dtype=torch.uint8,
            device=cache.device,
        ),
        positions=torch.empty(0, dtype=torch.long, device=cache.device),
        group_ids=torch.empty(0, dtype=torch.long, device=cache.device),
        scale=torch.empty(
            (cache.num_heads, cache.head_dim, 0),
            dtype=cache.dtype,
            device=cache.device,
        ),
        mn=torch.empty(
            (cache.num_heads, cache.head_dim, 0),
            dtype=cache.dtype,
            device=cache.device,
        ),
        group_size=cache.group_size,
    )


def _empty_v_row(cache: DualPoolCache) -> QuantizedVRow:
    groups = cache.head_dim // cache.group_size
    return QuantizedVRow(
        codes=torch.empty(
            (cache.num_heads, 0, cache.head_dim),
            dtype=torch.uint8,
            device=cache.device,
        ),
        positions=torch.empty(0, dtype=torch.long, device=cache.device),
        scale=torch.empty(
            (cache.num_heads, 0, groups),
            dtype=cache.dtype,
            device=cache.device,
        ),
        mn=torch.empty(
            (cache.num_heads, 0, groups),
            dtype=cache.dtype,
            device=cache.device,
        ),
        group_size=cache.group_size,
    )


def _empty_fp_row(cache: DualPoolCache) -> _FPRow:
    return _FPRow(
        values=torch.empty(
            (cache.num_heads, 0, cache.head_dim),
            dtype=cache.dtype,
            device=cache.device,
        ),
        positions=torch.empty(0, dtype=torch.long, device=cache.device),
    )


def _selection_positions(selection, batch: int, length: int) -> List[List[int]]:
    if selection is None:
        return [[] for _ in range(batch)]
    indices = selection.indices
    mask = selection.mask
    if indices.dim() == 1:
        indices = indices.unsqueeze(0)
        mask = mask.unsqueeze(0)
    if indices.shape[0] != batch or mask.shape != indices.shape:
        raise ValueError(
            f"selection shape {tuple(indices.shape)} does not match batch={batch}"
        )
    rows: List[List[int]] = []
    for row in range(batch):
        positions = sorted(
            {
                int(position)
                for position, valid in zip(indices[row].tolist(), mask[row].tolist())
                if valid and 0 <= int(position) < length
            }
        )
        rows.append(positions)
    return rows
