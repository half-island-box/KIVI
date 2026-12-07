# coding=utf-8
"""Three-segment logical KIVI cache state (M5).

M5 replaces the *dense* fake-quant read of the M2/M3 prototype with an explicit
logical cache structure.  For every attention layer and every batch row the
cached tokens ``[0, length)`` are partitioned into exactly one of three
segments:

``QUANTIZED``
    tokens in the KIVI quantised pool.  Keys are stored as per-channel codes +
    scale/min, values as per-token codes + scale/min.  These tokens never appear
    in either FP segment.
``PROTECTED``
    scattered FP tokens selected by the sink policy that live *inside* the
    quantised prefix (their low-bit copy is dropped).  A protected position that
    still sits in the recent window belongs to ``RECENT`` instead: it is already
    FP and needs no extra slot.
``RECENT``
    the contiguous latest ``residual_length`` tokens, always kept FP.

The partition is the contract M5 validates: no duplicate, no omission.  The
``SegmentLayout`` below is the per-row, per-side record of that partition; both
the dual-pool cache and the segmented attention consume it.  It is deliberately
free of model imports so tests can exercise it on CPU.

``protected`` may contain positions inside the recent window; they are tolerated
and reported as ``RECENT`` (see :meth:`SegmentLayout.position_segments`).  This
is the "protected token located in the recent window" boundary from the
roadmap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import torch

__all__ = [
    "PROTECTED",
    "QUANTIZED",
    "RECENT",
    "SegmentLayout",
    "partition_positions",
    "segment_name",
]

QUANTIZED = 0
PROTECTED = 1
RECENT = 2

_SEGMENT_NAMES = {QUANTIZED: "quantized", PROTECTED: "protected", RECENT: "recent"}


def _as_position_tensor(positions, device: Optional[torch.device] = None) -> torch.Tensor:
    if torch.is_tensor(positions):
        tensor = positions.to(dtype=torch.long, device=device)
    else:
        tensor = torch.as_tensor(list(positions), dtype=torch.long, device=device)
    return tensor.reshape(-1)


@dataclass(frozen=True)
class SegmentLayout:
    """Partition of one row's cached token positions.

    Args:
        length: total cached tokens (KIVI ``kv_seq_len``).
        quant_len: number of tokens in the quantised prefix.  The recent window
            is therefore ``[quant_len, length)``.
        protected: absolute positions selected for FP protection.  Positions at
            or beyond ``quant_len`` are recorded but classified as ``RECENT``.
    """

    length: int
    quant_len: int
    protected: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.length, int) or isinstance(self.length, bool):
            raise ValueError(f"length must be an int, got {self.length!r}")
        if not isinstance(self.quant_len, int) or isinstance(self.quant_len, bool):
            raise ValueError(f"quant_len must be an int, got {self.quant_len!r}")
        if self.length < 0:
            raise ValueError(f"length must be >= 0, got {self.length}")
        if not (0 <= self.quant_len <= self.length):
            raise ValueError(
                f"quant_len must be in [0, length={self.length}], got "
                f"{self.quant_len}"
            )
        protected = _as_position_tensor(self.protected)
        protected = torch.unique(protected, sorted=True)
        if protected.numel() and (
            int(protected.min()) < 0 or int(protected.max()) >= self.length
        ):
            raise ValueError(
                f"protected positions must be in [0, {self.length}), got "
                f"[{int(protected.min())}, {int(protected.max())}]"
            )
        object.__setattr__(self, "protected", protected)

    # ------------------------------------------------------------------
    # segment membership
    # ------------------------------------------------------------------
    @property
    def protected_quant(self) -> torch.Tensor:
        """Protected positions that actually live in the quantised prefix."""
        return self.protected[self.protected < self.quant_len]

    @property
    def protected_recent(self) -> torch.Tensor:
        """Protected positions already covered by the recent FP window."""
        return self.protected[self.protected >= self.quant_len]

    def recent_positions(self) -> torch.Tensor:
        return torch.arange(
            self.quant_len, self.length, dtype=torch.long, device=self.protected.device
        )

    def quantized_positions(self) -> torch.Tensor:
        """Quantised-prefix positions that are *not* FP protected."""
        if self.quant_len == 0:
            return torch.empty(
                0, dtype=torch.long, device=self.protected.device
            )
        keep = torch.ones(
            self.quant_len, dtype=torch.bool, device=self.protected.device
        )
        keep[self.protected_quant] = False
        return keep.nonzero(as_tuple=False).reshape(-1)

    def fp_positions(self) -> torch.Tensor:
        """All FP positions in positional order (protected + recent)."""
        fp = torch.cat([self.protected_quant, self.recent_positions()])
        return torch.unique(fp, sorted=True)

    def position_segments(self) -> torch.Tensor:
        """``[length]`` int8 tensor with one segment id per absolute position."""
        segments = torch.full(
            (self.length,), QUANTIZED, dtype=torch.int8, device=self.protected.device
        )
        segments[self.quant_len :] = RECENT
        segments[self.protected_quant] = PROTECTED
        return segments

    def counts(self) -> Dict[str, int]:
        num_protected = int(self.protected_quant.numel())
        num_recent = int(self.length - self.quant_len)
        num_quantized = int(self.quant_len - num_protected)
        return {
            "quantized": num_quantized,
            "protected": num_protected,
            "recent": num_recent,
            "fp": num_protected + num_recent,
            "length": int(self.length),
            "quant_len": int(self.quant_len),
            "protected_in_recent": int(self.protected_recent.numel()),
        }

    # ------------------------------------------------------------------
    # validation
    # ------------------------------------------------------------------
    def validate(self) -> "SegmentLayout":
        """Assert the three segments are mutually exclusive and exhaustive."""
        segments = self.position_segments()
        expected = torch.zeros(self.length, dtype=torch.bool, device=segments.device)
        quantized = self.quantized_positions()
        protected = self.protected_quant
        recent = self.recent_positions()

        for name, positions in (
            ("quantized", quantized),
            ("protected", protected),
            ("recent", recent),
        ):
            if positions.numel() and (
                int(positions.min()) < 0 or int(positions.max()) >= self.length
            ):
                raise AssertionError(f"{name} positions are out of range")
            if expected[positions].any():
                raise AssertionError(f"{name} positions overlap another segment")
            expected[positions] = True
        if not bool(expected.all()):
            missing = (~expected).nonzero(as_tuple=False).reshape(-1)
            raise AssertionError(
                f"cache partition is missing positions {missing.tolist()}"
            )
        if not torch.equal(segments[self.protected_quant], torch.full_like(
            segments[self.protected_quant], PROTECTED
        )):
            raise AssertionError("protected positions were not tagged PROTECTED")
        if self.length != int(sum(self.counts()[name] for name in ("quantized", "protected", "recent"))):
            raise AssertionError("segment counts do not add up to length")
        return self

    def to_dict(self) -> Dict[str, object]:
        return {
            **self.counts(),
            "protected_positions": self.protected_quant.tolist(),
            "protected_in_recent_positions": self.protected_recent.tolist(),
        }


def partition_positions(
    length: int,
    quant_len: int,
    protected: Sequence[int] | torch.Tensor,
    device: Optional[torch.device] = None,
) -> SegmentLayout:
    """Build and validate a :class:`SegmentLayout` from raw positions."""
    return SegmentLayout(
        length=int(length),
        quant_len=int(quant_len),
        protected=_as_position_tensor(protected, device=device),
    ).validate()


def segment_name(segment_id: int) -> str:
    """Human-readable name for a segment id (helper for reports/tests)."""
    try:
        return _SEGMENT_NAMES[int(segment_id)]
    except KeyError as exc:  # pragma: no cover - defensive
        raise ValueError(f"unknown segment id {segment_id!r}") from exc
