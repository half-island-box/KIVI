# coding=utf-8
"""Decode-side counters and overhead accounting (M4).

M4 acceptance asks for *measurable* per-step decode overhead, not just a
qualitative claim.  This module keeps two kinds of numbers:

- :class:`DecodeMetrics` — state-transition counters (decisions, keeps,
  quantisations, replacements, score updates, reorders) plus the wall-clock
  seconds spent inside the policy; ``ms_per_step`` is derived from those.
- :func:`decode_overhead_bytes` — the extra tensors the observation buffer and
  dynamic slots need, per layer and for the whole model.

The fake-quant prototype still stores full-precision tensors, so these counters
measure the *simulation* overhead.  They are not a deployment memory claim; the
logical pool sizes are what a kernel implementation would need.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Dict, Iterable, Mapping, Optional

__all__ = [
    "DecodeMetrics",
    "collect_decode_metrics",
    "decode_overhead_bytes",
    "merge_metric_totals",
]


@dataclass
class DecodeMetrics:
    """Counters for one layer's decode policy."""

    steps: int = 0
    score_updates: int = 0
    decisions: int = 0
    kept: int = 0
    quantized: int = 0
    evicted: int = 0
    admitted_to_free_slot: int = 0
    threshold_rejects: int = 0
    rank_rejects: int = 0
    reorders: int = 0
    observations: int = 0
    peak_used_slots: int = 0
    peak_observation_tokens: int = 0
    policy_seconds: float = 0.0

    @property
    def ms_per_step(self) -> Optional[float]:
        if self.steps <= 0:
            return None
        return 1000.0 * self.policy_seconds / float(self.steps)

    def add(self, other: "DecodeMetrics") -> "DecodeMetrics":
        """In-place merge (counters add, peaks take the maximum)."""
        for field in fields(self):
            name = field.name
            if name.startswith("peak_"):
                setattr(self, name, max(getattr(self, name), getattr(other, name)))
            elif name == "policy_seconds":
                setattr(self, name, self.policy_seconds + other.policy_seconds)
            else:
                setattr(self, name, getattr(self, name) + getattr(other, name))
        return self

    def copy(self) -> "DecodeMetrics":
        return DecodeMetrics(**asdict(self))

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["ms_per_step"] = self.ms_per_step
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "DecodeMetrics":
        known = {field.name for field in fields(cls)}
        data = {key: payload[key] for key in known if key in payload}
        return cls(**data)


def decode_overhead_bytes(
    *,
    capacity: int,
    obs_window: int,
    num_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,
    batch_size: int = 1,
) -> Dict[str, object]:
    """Bytes of the M4-only tensors (observation buffer + dynamic slots).

    The KIVI recent FP window is **not** counted: every method pays it.  The
    returned total is per layer; multiply by ``num_layers`` for the model.
    """
    for name, value in (
        ("capacity", capacity),
        ("obs_window", obs_window),
        ("num_heads", num_heads),
        ("head_dim", head_dim),
        ("dtype_bytes", dtype_bytes),
        ("batch_size", batch_size),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    if num_heads < 1 or head_dim < 1 or dtype_bytes < 1 or batch_size < 1:
        raise ValueError(
            "num_heads, head_dim, dtype_bytes and batch_size must be >= 1"
        )

    # Internal observation buffer has obs_window + 1 slots so the outgoing
    # token can still attend the current query before the decision.
    obs_tokens = obs_window + 1
    kv_per_token = 2 * num_heads * head_dim * dtype_bytes
    obs_bytes = obs_tokens * kv_per_token * batch_size
    dynamic_bytes = capacity * kv_per_token * batch_size
    bookkeeping = (
        (obs_tokens * (8 + 4 + 1) + capacity * (8 + 4 + 1)) * batch_size
    )
    return {
        "capacity": capacity,
        "obs_window": obs_window,
        "batch_size": batch_size,
        "observation_tokens": obs_tokens,
        "kv_bytes_per_token": kv_per_token,
        "observation_bytes": obs_bytes,
        "dynamic_slot_bytes": dynamic_bytes,
        "bookkeeping_bytes": bookkeeping,
        "per_layer_bytes": obs_bytes + dynamic_bytes + bookkeeping,
        "total_bytes": obs_bytes + dynamic_bytes + bookkeeping,
    }


def merge_metric_totals(totals: Iterable[Mapping[str, object]]) -> Dict[str, object]:
    """Merge per-sample ``collect_decode_metrics`` totals (sum, peaks max)."""
    merged = DecodeMetrics()
    overhead = 0
    samples = 0
    for total in totals:
        if not total:
            continue
        metrics = total.get("metrics")
        if isinstance(metrics, Mapping):
            merged.add(DecodeMetrics.from_dict(metrics))
        value = total.get("overhead", {}).get("per_layer_bytes")
        if value:
            # The configuration is constant across samples (same plan/mode).
            overhead = max(overhead, int(value))
        samples += 1
    payload = merged.to_dict()
    payload["samples"] = samples
    payload["overhead_per_layer_bytes"] = overhead
    return payload


def collect_decode_metrics(model) -> Dict[str, object]:
    """Read cumulative M4 counters from every patched attention layer.

    **M4.5 note:** the prototype no longer creates an M4 tracker, so this
    returns empty metrics for current runs.  It is retained so archived M4
    records and the standalone ``m4_simulate.py`` keep their reader.
    """
    layers = []
    totals = DecodeMetrics()
    overhead_total = 0
    num_layers = 0
    for index, layer in enumerate(model.model.layers):
        attention = layer.self_attn
        tracker = getattr(attention, "m4_tracker", None)
        archived = getattr(attention, "m4_metrics_archive", None)
        metrics = DecodeMetrics()
        if isinstance(archived, DecodeMetrics):
            metrics.add(archived)
        if tracker is not None:
            metrics.add(tracker.metrics)
        if metrics.steps == 0 and tracker is None and archived is None:
            continue
        entry: Dict[str, object] = {"metrics": metrics.to_dict()}
        config = getattr(tracker, "config", None)
        overhead = None
        if config is not None:
            overhead = decode_overhead_bytes(
                capacity=config.capacity,
                obs_window=tracker.obs_window,
                num_heads=tracker.num_heads,
                head_dim=tracker.head_dim,
                dtype_bytes=tracker.dtype_bytes,
                batch_size=tracker.batch_size,
            )
            overhead_total += int(overhead["per_layer_bytes"])
            entry["config"] = {
                "policy": config.policy,
                "score_mode": config.score_mode,
                "capacity": config.capacity,
                "obs_window": tracker.obs_window,
            }
            entry["overhead"] = overhead
        else:
            archived_config = getattr(attention, "m4_config_archive", None)
            if archived_config is not None:
                entry["config"] = archived_config
        layers.append({"layer": index, **entry})
        totals.add(metrics)
        num_layers += 1

    return {
        "layers": layers,
        "num_layers_with_m4": num_layers,
        "totals": totals.to_dict(),
        "overhead": {
            "per_layer_bytes": overhead_total,
            "total_bytes": overhead_total,
        }
        if overhead_total
        else None,
        "metrics": totals.to_dict(),
        "overhead_per_layer_bytes": overhead_total,
    }
