# coding=utf-8
"""M6 efficiency registry, aggregation and report rendering (pure Python).

M6 compares four control groups under identical output length, token count and
KV state:

``kivi_default``
    The original KIVI model path (CUDA fused GEMV + flash attention).  On a
    GPU model run only end-to-end latency / tokens-per-second / peak memory are
    measured (no Python section profiler).
``dense_dequant``
    The M2 dense fake-quant prototype: reconstruct a dense read tensor with
    protected overrides and run one ordinary attention.
``logical_dual_pool``
    The M5 logical dual-pool cache: ``DualPoolCache.segments()`` rebuilds
    dense FP/quant segments and ``segmented_attention`` merges them.
``segmented_kernel``
    The M6 fused decode kernel prototype: read the compact cache storage
    directly (``kernel_attention.fused_decode_attention``), with a ``torch``
    reference backend (CPU/GPU) or the optional Triton GPU kernel.

This module only aggregates records produced by ``scripts/m6_profile.py`` and
renders the profiling report + latency/tokens/s/peak-memory table.  It never
imports torch, so the report logic is unit-testable on CPU.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

__all__ = [
    "ALL_SECTIONS",
    "CONTROLS",
    "ControlSpec",
    "build_summary",
    "get_control",
    "hotspot_from_profile",
    "profile_breakdown",
    "render_markdown",
    "write_summary_csv",
    "write_summary_json",
]

ALL_SECTIONS = (
    "attention",
    "score_update",
    "index_maintenance",
    "quantize_dequantize",
    "python_overhead",
)


class ControlSpec:
    """Static description of one M6 control group."""

    __slots__ = ("key", "label", "profile_sections", "note")

    def __init__(
        self,
        key: str,
        label: str,
        *,
        profile_sections: bool = True,
        note: str = "",
    ) -> None:
        self.key = key
        self.label = label
        self.profile_sections = profile_sections
        self.note = note

    def to_dict(self) -> Dict[str, object]:
        return {
            "key": self.key,
            "label": self.label,
            "profile_sections": self.profile_sections,
            "note": self.note,
        }


CONTROLS: Tuple[ControlSpec, ...] = (
    ControlSpec(
        "kivi_default",
        "KIVI original path (CUDA fused kernel)",
        profile_sections=False,
        note="End-to-end reference; no section profiler on the native path.",
    ),
    ControlSpec(
        "dense_dequant",
        "Dense dequantize path (M2 fake-quant prototype)",
        note="Reconstructs dense read tensors with protected overrides.",
    ),
    ControlSpec(
        "logical_dual_pool",
        "Logical dual-pool (M5 segments + segmented_attention)",
        note="Dense FP/quant segments rebuilt every decode step.",
    ),
    ControlSpec(
        "segmented_kernel",
        "Segmented kernel prototype (M6 compact read)",
        note="Chunked compact read; torch reference or Triton GPU kernel.",
    ),
)

_BY_KEY = {control.key: control for control in CONTROLS}


def get_control(key: str) -> ControlSpec:
    try:
        return _BY_KEY[str(key)]
    except KeyError:
        known = ", ".join(control.key for control in CONTROLS)
        raise KeyError(f"unknown M6 control {key!r}; choose from: {known}")


def _r(value: Optional[float], digits: int = 4) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), digits)


def hotspot_from_profile(
    snapshot: Optional[Dict[str, object]], phase: str = "decode"
) -> Optional[Dict[str, object]]:
    """Largest section (including derived ``python_overhead``) in a phase."""
    if not snapshot:
        return None
    phases = snapshot.get("phases") or {}
    entry = phases.get(phase)
    if not entry:
        return None
    sections = entry.get("sections_seconds") or {}
    if not sections:
        return None
    if float(entry.get("forward_seconds", 0.0)) <= 0.0:
        return None
    name = max(ALL_SECTIONS, key=lambda key: float(sections.get(key, 0.0)))
    seconds = float(sections.get(name, 0.0))
    forward = float(entry.get("forward_seconds", 0.0))
    fraction = seconds / forward if forward > 0 else 0.0
    return {
        "phase": phase,
        "section": name,
        "seconds": seconds,
        "fraction": fraction,
        "forward_seconds": forward,
    }


def profile_breakdown(
    snapshot: Optional[Dict[str, object]],
    phase: str = "decode",
    *,
    steps: Optional[int] = None,
) -> List[Dict[str, object]]:
    """Flatten one phase's section seconds/fractions (and ms per step)."""
    if not snapshot:
        return []
    entry = (snapshot.get("phases") or {}).get(phase)
    if not entry:
        return []
    sections = entry.get("sections_seconds") or {}
    fractions = entry.get("fractions") or {}
    step_count = int(steps or entry.get("steps") or 0)
    rows = []
    for name in ALL_SECTIONS:
        seconds = float(sections.get(name, 0.0))
        rows.append(
            {
                "section": name,
                "seconds": seconds,
                "ms_per_step": (
                    (1000.0 * seconds / step_count) if step_count > 0 else None
                ),
                "fraction": float(fractions.get(name, 0.0)),
            }
        )
    return rows


def _speedup(control_tps, baseline_tps) -> Optional[float]:
    if not control_tps or not baseline_tps:
        return None
    if float(control_tps) <= 0.0:
        return None
    return float(control_tps) / float(baseline_tps)


def build_summary(
    config: Dict[str, object],
    records: Sequence[Dict[str, object]],
    *,
    tolerance: float = 1e-3,
) -> Dict[str, object]:
    """Aggregate control records into the M6 report payload."""
    if not records:
        raise ValueError("no M6 control records to summarise")
    by_key: Dict[str, Dict[str, object]] = {}
    for record in records:
        key = str(record.get("control"))
        if key in by_key:
            raise ValueError(f"duplicate record for control {key!r}")
        get_control(key)
        by_key[key] = dict(record)

    dense = by_key.get("dense_dequant")
    logical = by_key.get("logical_dual_pool")
    dense_tps = dense.get("tokens_per_s") if dense else None
    logical_tps = logical.get("tokens_per_s") if logical else None

    # Same output length / same timed token count across every measured control.
    output_lengths = {
        int(record["output_length"])
        for record in by_key.values()
        if record.get("output_length") is not None
    }
    timed_tokens = {
        int(record["tokens"])
        for record in by_key.values()
        if record.get("tokens") is not None
    }
    timed_steps = {
        int(record["timed_steps"])
        for record in by_key.values()
        if record.get("timed_steps") is not None
    }
    output_lengths_match = len(output_lengths) <= 1
    timed_tokens_match = len(timed_tokens) <= 1 and len(timed_steps) <= 1

    # Reference dual-pool cache state: logical_dual_pool if present, else the
    # first record that carries a state digest.
    reference_state = None
    reference_state_control = None
    reference_value_state = None
    state_controls = []
    for key in ("logical_dual_pool", "segmented_kernel"):
        record = by_key.get(key)
        if record is not None and record.get("state_digest") is not None:
            reference_state = record["state_digest"]
            reference_state_control = key
            break
    if reference_state is None:
        for key, record in by_key.items():
            if record.get("state_digest") is not None:
                reference_state = record["state_digest"]
                reference_state_control = key
                break
    for key in ("logical_dual_pool", "segmented_kernel"):
        record = by_key.get(key)
        if record is not None and record.get("state_value_digest") is not None:
            reference_value_state = record["state_value_digest"]
            break
    if reference_value_state is None:
        for record in by_key.values():
            if record.get("state_value_digest") is not None:
                reference_value_state = record["state_value_digest"]
                break

    rows = []
    for key in ("kivi_default", "dense_dequant", "logical_dual_pool", "segmented_kernel"):
        record = by_key.get(key)
        if record is None:
            continue
        spec = get_control(key)
        output_diff = record.get("output_max_abs_diff")
        output_diff = None if output_diff is None else float(output_diff)
        output_comparable = bool(
            record.get("output_comparable", key != "kivi_default")
        )
        output_ok = (
            None
            if (not output_comparable or output_diff is None)
            else output_diff <= tolerance
        )
        state_digest = record.get("state_digest")
        state_value_digest = record.get("state_value_digest")
        state_matches = None
        if state_digest is not None and reference_state is not None:
            state_matches = state_digest == reference_state
            state_controls.append(key)
        state_value_matches = None
        if (
            state_value_digest is not None
            and reference_value_state is not None
        ):
            state_value_matches = state_value_digest == reference_value_state
        tokens_per_s = record.get("tokens_per_s")
        rows.append(
            {
                "control": key,
                "label": spec.label,
                "backend": record.get("backend"),
                "profile_sections": spec.profile_sections,
                "timed_steps": record.get("timed_steps"),
                "tokens": record.get("tokens"),
                "output_length": record.get("output_length"),
                "seconds": record.get("seconds"),
                "ms_per_step": record.get("ms_per_step"),
                "tokens_per_s": tokens_per_s,
                "speedup_vs_dense": _speedup(tokens_per_s, dense_tps),
                "speedup_vs_logical": _speedup(tokens_per_s, logical_tps),
                "peak_mem_gb": record.get("peak_mem_gb"),
                "peak_mem_decode_gb": record.get("peak_mem_decode_gb"),
                "output_max_abs_diff": output_diff,
                "output_diff_reference": record.get("output_diff_reference"),
                "output_comparable": output_comparable,
                "output_ok": output_ok,
                "state_present": state_digest is not None,
                "state_digest": state_digest,
                "state_matches_reference": state_matches,
                "state_value_digest": state_value_digest,
                "state_value_matches_reference": state_value_matches,
                "logical_cache_bytes": record.get("logical_cache_bytes"),
                "profile": record.get("profile"),
                "hotspot": hotspot_from_profile(record.get("profile"), "decode"),
                "prefill_profile": record.get("prefill_profile"),
                "prefill_hotspot": hotspot_from_profile(
                    record.get("prefill_profile"), "prefill"
                ),
                "profile_steps": record.get("profile_steps"),
            }
        )

    output_checks = [row for row in rows if row["output_ok"] is not None]
    state_checks = [row for row in rows if row["state_matches_reference"] is not None]
    outputs_pass = all(row["output_ok"] for row in output_checks)
    states_pass = all(row["state_matches_reference"] for row in state_checks)
    equivalence_ok = bool(
        output_lengths_match and timed_tokens_match and outputs_pass and states_pass
    )

    hotspots = [row["hotspot"] for row in rows if row["hotspot"] is not None]
    profile_hotspot = None
    if hotspots:
        # The most informative hotspot is the fused kernel prototype's when
        # present, otherwise the logical dual-pool's, otherwise the first one.
        preferred = None
        for row in rows:
            if row["control"] == "segmented_kernel" and row["hotspot"] is not None:
                preferred = row["hotspot"]
                break
        if preferred is None:
            for row in rows:
                if row["control"] == "logical_dual_pool" and row["hotspot"] is not None:
                    preferred = row["hotspot"]
                    break
        profile_hotspot = preferred or hotspots[0]

    segmented = by_key.get("segmented_kernel")
    backend = segmented.get("backend") if segmented is not None else None
    triton_measured = bool(
        segmented is not None
        and backend == "triton"
        and segmented.get("tokens_per_s")
        and segmented.get("seconds") is not None
    )
    if triton_measured:
        claim_scope = "segmented kernel prototype (Triton backend)"
        degradation: List[str] = []
    else:
        claim_scope = (
            "prototype comparison / profiling only (no Triton kernel measured)"
        )
        degradation = [
            "fake-quant accuracy (M2-M4.5)",
            "logical dual-pool correctness (M5)",
            "theoretical memory accounting (M5)",
            "profiling bottleneck analysis (M6)",
        ]

    acceptance = {
        "profile_hotspot_identified": profile_hotspot is not None,
        "same_output_length": output_lengths_match,
        "same_timed_tokens": timed_tokens_match,
        "output_equivalence": outputs_pass,
        "kv_state_equivalence": states_pass,
        "speedup_requires_same_state": (
            not triton_measured
            or (equivalence_ok and output_lengths_match and timed_tokens_match)
        ),
        "equivalence_ok": equivalence_ok,
    }

    return {
        "schema_version": 1,
        "config": dict(config),
        "tolerance": float(tolerance),
        "rows": rows,
        "missing_controls": [
            control.key for control in CONTROLS if control.key not in by_key
        ],
        "state_reference_control": reference_state_control,
        "state_controls": state_controls,
        "output_controls": [row["control"] for row in output_checks],
        "profile_hotspot": profile_hotspot,
        "profile_hotspots_by_control": {
            row["control"]: row["hotspot"] for row in rows
        },
        "kernel_backend": backend,
        "triton_measured": triton_measured,
        "claim_scope": claim_scope,
        "degradation": degradation,
        "acceptance": acceptance,
        "all_acceptance_passed": all(
            value for value in acceptance.values() if value is not None
        ),
    }


def _fmt(value, spec: str = ".4f") -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int,)) and spec == ".4f":
        return str(value)
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return str(value)


def render_markdown(summary: Dict[str, object]) -> str:
    """Render the M6 profiling + latency/memory table as Markdown."""
    config = summary.get("config") or {}
    lines = [
        "# M6 profiling and kernel prototype report",
        "",
        f"- Claim scope: {summary.get('claim_scope')}",
        f"- Kernel backend measured: {summary.get('kernel_backend') or 'none'}",
        f"- Equivalence tolerance: {summary.get('tolerance')}",
        "",
        "## Configuration",
        "",
        "| field | value |",
        "| --- | --- |",
    ]
    for key in sorted(config):
        lines.append(f"| {key} | {config[key]} |")

    lines += [
        "",
        "## Latency / tokens/s / peak memory",
        "",
        "All rows use the same output length, decode step count and timed token "
        "count; `max diff` is the maximum absolute output difference against the "
        "reference control.",
        "",
        "| control | backend | steps | tokens | ms/step | tokens/s | "
        "× vs dense | × vs dual | peak mem (GB) | max diff | "
        "state (struct) | state (values) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        ":---: | :---: |",
    ]
    for row in summary["rows"]:
        diff_text = _fmt(row["output_max_abs_diff"], ".3e")
        if not row.get("output_comparable", True) and row["output_max_abs_diff"] is not None:
            diff_text = f"{diff_text} (info)"
        lines.append(
            "| {control} | {backend} | {steps} | {tokens} | {ms} | {tps} | "
            "{sd} | {sl} | {mem} | {diff} | {state} | {values} |".format(
                control=row["control"],
                backend=row["backend"] or "-",
                steps=_fmt(row["timed_steps"]),
                tokens=_fmt(row["tokens"]),
                ms=_fmt(row["ms_per_step"], ".3f"),
                tps=_fmt(row["tokens_per_s"], ".1f"),
                sd=_fmt(row["speedup_vs_dense"], ".2f"),
                sl=_fmt(row["speedup_vs_logical"], ".2f"),
                mem=_fmt(row["peak_mem_gb"], ".3f"),
                diff=diff_text,
                state=_fmt(row["state_matches_reference"]),
                values=_fmt(row.get("state_value_matches_reference")),
            )
        )
    lines += [
        "",
        "`kivi_default` uses no protection slots, so its diff against the "
        "protected dense reference is informational and excluded from the "
        "output-equivalence gate. `state (struct)` compares logical layout / "
        "schedule strictly; `state (values)` is a tensor-byte digest and may "
        "drift under fp16 rounding in a teacher-forced loop.",
    ]

    lines += [
        "",
        "## Section profile (decode)",
        "",
        "Section shares are measured with the profiling pass; absolute latency "
        "above comes from a separate un-profiled pass because CUDA "
        "synchronisation inside the profiler inflates wall time.",
        "",
        "| control | section | seconds | ms/step | fraction | hotspot |",
        "| --- | --- | ---: | ---: | ---: | :---: |",
    ]
    any_profile = False
    for row in summary["rows"]:
        breakdown = profile_breakdown(row.get("profile"), "decode", steps=row.get("profile_steps"))
        if not breakdown:
            continue
        any_profile = True
        hotspot_name = (
            row["hotspot"]["section"] if row.get("hotspot") else None
        )
        for item in breakdown:
            lines.append(
                "| {control} | {section} | {seconds} | {ms} | {frac} | {mark} |".format(
                    control=row["control"],
                    section=item["section"],
                    seconds=_fmt(item["seconds"], ".4f"),
                    ms=_fmt(item["ms_per_step"], ".4f"),
                    frac=_fmt(item["fraction"], ".3f"),
                    mark="*" if item["section"] == hotspot_name else "",
                )
            )
    if not any_profile:
        lines.append("| - | - | - | - | - | - |")

    prefill_rows = []
    for row in summary["rows"]:
        breakdown = profile_breakdown(row.get("prefill_profile"), "prefill")
        if breakdown:
            prefill_rows.append((row, breakdown))
    if prefill_rows:
        lines += [
            "",
            "## Section profile (prefill)",
            "",
            "| control | section | seconds | fraction | hotspot |",
            "| --- | --- | ---: | ---: | :---: |",
        ]
        for row, breakdown in prefill_rows:
            hotspot_name = (
                row["prefill_hotspot"]["section"]
                if row.get("prefill_hotspot")
                else None
            )
            for item in breakdown:
                lines.append(
                    "| {control} | {section} | {seconds} | {frac} | {mark} |".format(
                        control=row["control"],
                        section=item["section"],
                        seconds=_fmt(item["seconds"], ".4f"),
                        frac=_fmt(item["fraction"], ".3f"),
                        mark="*" if item["section"] == hotspot_name else "",
                    )
                )

    hotspot = summary.get("profile_hotspot")
    lines += ["", "## Acceptance checks", ""]
    if hotspot:
        lines.append(
            f"- Profile hotspot: **{hotspot['section']}** "
            f"({100.0 * float(hotspot['fraction']):.1f}% of attention-forward "
            f"time; {float(hotspot['seconds']):.4f} s)"
        )
    else:
        lines.append("- Profile hotspot: not identified (no profiling pass)")
    for name, value in summary["acceptance"].items():
        mark = "x" if value else " "
        lines.append(f"- [{mark}] {name}")

    degradation = summary.get("degradation") or []
    if degradation:
        lines += [
            "",
            "## Degradation note",
            "",
            "No Triton CUDA kernel was measured in this run, so the M6 result is "
            "formally reported in the degraded mode allowed by the roadmap:",
            "",
        ]
        lines += [f"- {item}" for item in degradation]
    lines += [
        "",
        "## Notes",
        "",
        "- Speedup columns are ratios of measured tokens/s under identical "
        "output length and KV state; the torch reference backend is not a "
        "CUDA kernel and must not be read as deployment speedup.",
        "- The functional prototype still maintains the 9-tuple dense cache for "
        "the outer contract, so peak memory here is a prototype measurement, "
        "not a deployment memory claim; the logical ledger is in M5.",
        "",
    ]
    return "\n".join(lines)


def write_summary_csv(summary: Dict[str, object], path: Union[str, Path]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "control",
        "backend",
        "timed_steps",
        "tokens",
        "ms_per_step",
        "tokens_per_s",
        "speedup_vs_dense",
        "speedup_vs_logical",
        "peak_mem_gb",
        "output_max_abs_diff",
        "output_comparable",
        "output_ok",
        "state_matches_reference",
        "state_value_matches_reference",
        "hotspot_section",
        "hotspot_fraction",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in summary["rows"]:
            writer.writerow(
                {
                    "control": row["control"],
                    "backend": row["backend"],
                    "timed_steps": row["timed_steps"],
                    "tokens": row["tokens"],
                    "ms_per_step": row["ms_per_step"],
                    "tokens_per_s": row["tokens_per_s"],
                    "speedup_vs_dense": row["speedup_vs_dense"],
                    "speedup_vs_logical": row["speedup_vs_logical"],
                    "peak_mem_gb": row["peak_mem_gb"],
                    "output_max_abs_diff": row["output_max_abs_diff"],
                    "output_comparable": row.get("output_comparable"),
                    "output_ok": row["output_ok"],
                    "state_matches_reference": row["state_matches_reference"],
                    "state_value_matches_reference": row.get(
                        "state_value_matches_reference"
                    ),
                    "hotspot_section": (
                        row["hotspot"]["section"] if row["hotspot"] else None
                    ),
                    "hotspot_fraction": (
                        row["hotspot"]["fraction"] if row["hotspot"] else None
                    ),
                }
            )
    return path


def write_summary_json(summary: Dict[str, object], path: Union[str, Path]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path
