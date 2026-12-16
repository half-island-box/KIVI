# coding=utf-8
"""Section profiling for the M6 efficiency prototype.

M6 asks for a breakdown of decode/prefill time into:

``attention``
    QK^T / softmax / attention-value math (prefill eager attention, dense
    decode attention, M5 ``segmented_attention``, or the fused segmented
    decode kernel).
``score_update``
    Online prefill token scoring / selection (``_select_for_layer`` and the
    diagnostic score collection in ``_record_stats``).
``index_maintenance``
    Cache scheduling and index bookkeeping: appending a token to the recent
    window, building padded segments / kernel views, dense-vs-dual length
    bookkeeping.
``quantize_dequantize``
    KIVI cache quantisation on prefill/decode updates, dequantisation of the
    compact code pool, and ``DualPoolCache.segments()`` reconstruction.

The fifth bucket, ``python_overhead``, is derived rather than timed: it is the
attention-module forward wall time minus the four measured sections.  It
includes q/k/v/o projections, RoPE, Python glue and any untimed work.

Timing is wall-clock (``time.perf_counter``).  On CUDA the profiler calls
``torch.cuda.synchronize()`` around every section when ``sync_cuda=True`` so
asynchronous kernels are attributed to the right section.  That synchronisation
is itself overhead: **use the profiler for relative shares, and measure
latency/tokens-per-second in a separate un-profiled pass** (see
``scripts/m6_profile.py``).  This matches the roadmap rule that Python
prototype overhead must not be mistaken for kernel speedup.

The profiler is opt-in: nothing here is imported by the model code, and the
prototype only checks ``getattr(self, "m6_profiler", None)``.  With no profiler
attached the overhead is one attribute lookup and zero numerical change.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Dict, Optional

import torch

__all__ = [
    "ALL_SECTIONS",
    "PROFILE_SECTIONS",
    "SectionProfiler",
    "collect_profile",
    "disable_profiling",
    "enable_profiling",
    "merge_profiles",
    "profile_section",
]

PROFILE_SECTIONS = (
    "attention",
    "score_update",
    "index_maintenance",
    "quantize_dequantize",
)
PYTHON_OVERHEAD = "python_overhead"
ALL_SECTIONS = PROFILE_SECTIONS + (PYTHON_OVERHEAD,)
PHASES = ("prefill", "decode")


class SectionProfiler:
    """Accumulate section seconds per phase (``prefill`` / ``decode``).

    One instance can be shared by all layers of a model; the prototype's
    attention forwards are sequential, so the shared accumulator needs no
    locking.  ``reset()`` clears counters between a warmup and a timed pass.
    """

    def __init__(self, *, sync_cuda: bool = True, enabled: bool = True) -> None:
        self.sync_cuda = bool(sync_cuda)
        self.enabled = bool(enabled)
        self._phase: Optional[str] = None
        self._forward_start: Optional[float] = None
        self._section_start: Optional[Dict[str, Optional[float]]] = {}
        self.reset()

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.totals: Dict[str, Dict[str, float]] = {
            phase: {name: 0.0 for name in PROFILE_SECTIONS}
            for phase in PHASES
        }
        self.forward_seconds: Dict[str, float] = {phase: 0.0 for phase in PHASES}
        self.forward_calls: Dict[str, int] = {phase: 0 for phase in PHASES}
        self.forward_tokens: Dict[str, int] = {phase: 0 for phase in PHASES}
        self.steps: Dict[str, int] = {phase: 0 for phase in PHASES}
        self.step_tokens: Dict[str, int] = {phase: 0 for phase in PHASES}
        self._phase = None
        self._forward_start = None

    def _sync(self) -> None:
        if self.sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()

    # ------------------------------------------------------------------
    # forward / step bookkeeping
    # ------------------------------------------------------------------
    def begin_forward(self, phase: str, tokens: int = 0) -> None:
        if not self.enabled:
            return
        if phase not in PHASES:
            raise ValueError(f"unknown phase {phase!r}; choose from {PHASES}")
        self._sync()
        self._phase = phase
        self._forward_start = time.perf_counter()
        self.forward_calls[phase] += 1
        self.forward_tokens[phase] += int(tokens)

    def end_forward(self) -> None:
        if not self.enabled or self._forward_start is None or self._phase is None:
            return
        self._sync()
        elapsed = time.perf_counter() - self._forward_start
        phase = self._phase
        self.forward_seconds[phase] += elapsed
        self._forward_start = None
        self._phase = None

    def count_step(self, phase: str = "decode", tokens: int = 0) -> None:
        """Record one end-to-end model step (called once per step, not per layer)."""
        if phase not in PHASES:
            raise ValueError(f"unknown phase {phase!r}; choose from {PHASES}")
        self.steps[phase] += 1
        self.step_tokens[phase] += int(tokens)

    @contextmanager
    def section(self, name: str):
        """Time one named section inside the currently active forward."""
        if not self.enabled or name not in PROFILE_SECTIONS:
            yield
            return
        if self._phase is None:
            raise RuntimeError("profiler section entered outside begin_forward()")
        if name in self._section_start and self._section_start[name] is not None:
            raise RuntimeError(f"profiler section {name!r} is already active")
        self._sync()
        started = time.perf_counter()
        self._section_start[name] = started
        try:
            yield
        finally:
            self._sync()
            elapsed = time.perf_counter() - started
            self.totals[self._phase][name] += elapsed
            self._section_start[name] = None

    # ------------------------------------------------------------------
    # aggregation
    # ------------------------------------------------------------------
    def merge(self, other: "SectionProfiler") -> "SectionProfiler":
        for phase in PHASES:
            for name in PROFILE_SECTIONS:
                self.totals[phase][name] += other.totals[phase][name]
            self.forward_seconds[phase] += other.forward_seconds[phase]
            self.forward_calls[phase] += other.forward_calls[phase]
            self.forward_tokens[phase] += other.forward_tokens[phase]
            self.steps[phase] += other.steps[phase]
            self.step_tokens[phase] += other.step_tokens[phase]
        return self

    def snapshot(self) -> Dict[str, object]:
        phases: Dict[str, Dict[str, object]] = {}
        for phase in PHASES:
            measured = {
                name: float(self.totals[phase][name]) for name in PROFILE_SECTIONS
            }
            forward = float(self.forward_seconds[phase])
            measured_total = sum(measured.values())
            python_overhead = max(forward - measured_total, 0.0)
            sections = dict(measured)
            sections[PYTHON_OVERHEAD] = python_overhead
            denominator = forward if forward > 0.0 else measured_total
            fractions = {
                name: (value / denominator if denominator > 0.0 else 0.0)
                for name, value in sections.items()
            }
            phases[phase] = {
                "sections_seconds": sections,
                "fractions": fractions,
                "forward_seconds": forward,
                "measured_seconds": measured_total,
                "forward_calls": int(self.forward_calls[phase]),
                "forward_tokens": int(self.forward_tokens[phase]),
                "steps": int(self.steps[phase]),
                "step_tokens": int(self.step_tokens[phase]),
            }
        return {
            "schema_version": 1,
            "sections": list(ALL_SECTIONS),
            "phases": phases,
            "sync_cuda": self.sync_cuda,
        }


def merge_profiles(snapshots) -> Dict[str, object]:
    """Merge several :meth:`SectionProfiler.snapshot` payloads."""
    merged: Dict[str, object] = {}
    for snapshot in snapshots:
        if not snapshot:
            continue
        for phase, entry in snapshot["phases"].items():
            target = merged.setdefault(
                phase,
                {
                    "sections_seconds": {name: 0.0 for name in ALL_SECTIONS},
                    "forward_seconds": 0.0,
                    "measured_seconds": 0.0,
                    "forward_calls": 0,
                    "forward_tokens": 0,
                    "steps": 0,
                    "step_tokens": 0,
                    "fractions": {},
                },
            )
            for name in ALL_SECTIONS:
                target["sections_seconds"][name] += float(
                    entry["sections_seconds"].get(name, 0.0)
                )
            for field in (
                "forward_seconds",
                "measured_seconds",
            ):
                target[field] += float(entry[field])
            for field in (
                "forward_calls",
                "forward_tokens",
                "steps",
                "step_tokens",
            ):
                target[field] += int(entry[field])
    for entry in merged.values():
        denominator = entry["forward_seconds"]
        if denominator <= 0.0:
            denominator = entry["measured_seconds"]
        entry["fractions"] = {
            name: (
                entry["sections_seconds"][name] / denominator
                if denominator > 0.0
                else 0.0
            )
            for name in ALL_SECTIONS
        }
    return {
        "schema_version": 1,
        "sections": list(ALL_SECTIONS),
        "phases": merged,
    }


# ---------------------------------------------------------------------------
# model patching helpers
# ---------------------------------------------------------------------------


def _iter_attention_modules(model):
    """Yield attention modules from a model or from a single-module wrapper."""
    try:
        layers = list(model.model.layers)
    except AttributeError:
        layers = []
    for layer in layers:
        attention = getattr(layer, "self_attn", None)
        if attention is not None:
            yield attention


def enable_profiling(model, *, sync_cuda: bool = True) -> SectionProfiler:
    """Attach one shared :class:`SectionProfiler` to every attention module."""
    profiler = SectionProfiler(sync_cuda=sync_cuda)
    for attention in _iter_attention_modules(model):
        attention.m6_profiler = profiler
    return profiler


def disable_profiling(model) -> None:
    """Detach the profiler from every attention module (idempotent)."""
    for attention in _iter_attention_modules(model):
        if hasattr(attention, "m6_profiler"):
            delattr(attention, "m6_profiler")


def collect_profile(model) -> Dict[str, object]:
    """Return the snapshot of the profiler attached to ``model`` layers.

    All layers share one profiler (set by :func:`enable_profiling`); if a
    caller attached distinct profilers per layer they are merged.
    """
    seen = []
    unique = []
    for attention in _iter_attention_modules(model):
        profiler = getattr(attention, "m6_profiler", None)
        if profiler is None:
            continue
        marker = id(profiler)
        if marker in seen:
            continue
        seen.append(marker)
        unique.append(profiler)
    if not unique:
        return {"schema_version": 1, "sections": list(ALL_SECTIONS), "phases": {}}
    if len(unique) == 1:
        return unique[0].snapshot()
    return merge_profiles(profiler.snapshot() for profiler in unique)


@contextmanager
def profile_section(profiler: Optional[SectionProfiler], name: str):
    """Time ``name`` if a profiler is attached, otherwise a no-op."""
    if profiler is None:
        yield
        return
    with profiler.section(name):
        yield
