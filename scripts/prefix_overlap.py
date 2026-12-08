#!/usr/bin/env python3
# coding=utf-8
"""E0: protected-slot / residual-tail overlap diagnostic (M4.5).

The pivot redesign (``docs/project_pivot.md``) asks whether the protected
slots should be chosen from ``[fp, T)`` or from ``[fp, T - R)``.  Slots that
land inside the residual window are wasted: KIVI already keeps those tokens in
FP, so protecting them buys nothing.

This script is CPU-only and offline.  It reads an existing selection artifact
and reports, per layer and side::

    overlap_ratio(side) = |selected ∩ [T - r_side, T)| / |selected|

where ``r_side`` is the residual-window length that KIVI actually keeps in FP
at prefill time (from ``models/llama_kivi.py``):

- **V**: ``r_v = min(T, R)``  (if ``T <= R`` every token is FP);
- **K**: ``r_k = T`` when ``T < R``, otherwise ``T % R`` (when ``T % R == 0``
  the whole prefill K is block-quantized, so there is no K residual window).

Input sources
-------------
``--positions_json``
    A payload with ``layers[].positions`` (e.g.
    ``results/sink/m3/plans/static_selection.json``).  Positions are treated
    as frozen and re-applied per ``T`` with the same deterministic backfill as
    :func:`kivi_sink.selection.select_tokens` (``mode="static"``).

``--scores_npz`` + ``--plan_json``
    Per-position calibration attention scores (``exact_sample{i}_layer{j}``
    or ``proxy_...`` from ``--save_token_scores``) plus the budget plan.  The
    script rebuilds the online attention selection (top ``P_l`` eligible
    positions, stable ties) for every calibration sample and every ``T``.
    This is an offline emulation: the saved scores were aggregated with the
    calibration ``query_fraction`` (1.0 for the current artifacts), while the
    M2/M4 runners select with ``query_fraction=0.25``; treat the ratio as an
    estimate, not an exact replay.

Why not read the run records directly?  ``runs.jsonl`` records the selection
*mode* but does not persist per-token indices, so ``--run`` is only a metadata
source: it fills ``prefill_length`` / ``residual_length`` defaults and, if a
future runner starts writing ``positions`` / ``selection_indices``, consumes
those rows.

Examples
--------
Online-selection emulation for the M3 main plan (fp=0, 320 slots)::

    python scripts/prefix_overlap.py \
        --scores_npz results/sink/calibration/llama31_both_prefix2.npz \
        --plan_json results/sink/m3/plans/method.json \
        --lengths 512 --residual_length 32 64 128 256 \
        --json_out results/sink/m45/e0/overlap_method.json

Frozen static selection::

    python scripts/prefix_overlap.py \
        --positions_json results/sink/m3/plans/static_selection.json \
        --lengths 512 --residual_length 128 \
        --json_out results/sink/m45/e0/overlap_static.json

Verdict rule (from ``docs/project_pivot.md``): if the V-side overlap ratio
exceeds ``--threshold`` (default 5%), stage 3 should exclude the tail from the
selection interval; otherwise the simpler ``[fp, T)`` interval is fine.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

__all__ = [
    "FrozenSelectionProvider",
    "ScoreSelectionProvider",
    "analyze_sample",
    "build_verdict",
    "build_parser",
    "load_plan",
    "load_positions_payload",
    "load_score_artifact",
    "main",
    "overlap_count",
    "residual_tail_length",
    "static_selection",
    "top_positions",
]

SCHEMA_VERSION = 1
DEFAULT_THRESHOLD = 0.05
DEFAULT_JSON_OUT = "results/sink/m45/e0/overlap.json"
DEFAULT_MD_OUT = "results/sink/m45/e0/overlap.md"


# ---------------------------------------------------------------------------
# core geometry
# ---------------------------------------------------------------------------


def residual_tail_length(length: int, residual_length: int, side: str) -> int:
    """FP residual-window length KIVI keeps for ``side`` at prefill length ``length``.

    Mirrors ``models/llama_kivi.py``: V keeps the last ``R`` tokens (all of
    them when ``T <= R``); K keeps the last ``T % R`` tokens, all of them when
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


def overlap_count(positions: Iterable[int], length: int, tail: int) -> int:
    """How many ``positions`` fall in the last ``tail`` positions of ``[0, length)``."""
    if tail <= 0:
        return 0
    start = length - tail
    return sum(1 for position in positions if position >= start)


def top_positions(
    scores: Sequence[float],
    slots: int,
    length: int,
    force_prefix: int,
) -> List[int]:
    """Top-``slots`` eligible positions, matching ``select_tokens`` ordering.

    Eligible positions are ``[force_prefix, length)``; ties keep the lower
    index (stable descending sort), and the result is sorted by position.
    """
    if slots < 0:
        raise ValueError(f"slots must be >= 0, got {slots}")
    if slots == 0:
        return []
    if length > len(scores):
        raise ValueError(
            f"length={length} exceeds the score array ({len(scores)} positions); "
            "generate a longer calibration artifact or lower --lengths"
        )
    eligible = range(force_prefix, length)
    available = length - force_prefix
    if slots > available:
        raise ValueError(
            f"slots={slots} exceeds eligible positions={available} "
            f"(length={length}, force_prefix={force_prefix})"
        )
    order = sorted(eligible, key=lambda index: (-float(scores[index]), index))
    return sorted(order[:slots])


def static_selection(
    frozen: Sequence[int],
    slots: int,
    length: int,
    force_prefix: int,
) -> List[int]:
    """Re-apply frozen positions at ``length`` with positional backfill.

    This reproduces ``select_tokens(mode="static")``: out-of-range frozen
    positions are dropped and missing slots are backfilled from the lowest
    unselected eligible positions, deterministically.
    """
    usable = sorted(
        {int(position) for position in frozen if force_prefix <= int(position) < length}
    )
    selected = usable[:slots]
    if len(selected) < slots:
        have = set(selected)
        for position in range(force_prefix, length):
            if len(selected) >= slots:
                break
            if position not in have:
                selected.append(position)
                have.add(position)
    if len(selected) < slots:
        raise ValueError(
            f"cannot fill {slots} slots at length={length} "
            f"(force_prefix={force_prefix})"
        )
    return sorted(selected)


# ---------------------------------------------------------------------------
# selection providers
# ---------------------------------------------------------------------------


class _Provider:
    """One sequence worth of per-layer protected selections."""

    name: str = "provider"

    @property
    def num_layers(self) -> int:
        raise NotImplementedError

    def positions(self, layer: int, length: int) -> List[int]:
        raise NotImplementedError


@dataclass
class FrozenSelectionProvider(_Provider):
    """Frozen (static) positions re-applied at every analysis length."""

    frozen_by_layer: Sequence[Sequence[int]]
    slots_by_layer: Optional[Sequence[int]] = None
    force_prefix: int = 0
    name: str = "static"

    @property
    def num_layers(self) -> int:
        return len(self.frozen_by_layer)

    def positions(self, layer: int, length: int) -> List[int]:
        slots = (
            len(self.frozen_by_layer[layer])
            if self.slots_by_layer is None
            else int(self.slots_by_layer[layer])
        )
        return static_selection(
            self.frozen_by_layer[layer], slots, length, self.force_prefix
        )


@dataclass
class ScoreSelectionProvider(_Provider):
    """Online attention selection emulated from per-position scores."""

    scores_by_layer: Sequence[Sequence[float]]
    slots_by_layer: Sequence[int]
    force_prefix: int = 0
    name: str = "scores"

    @property
    def num_layers(self) -> int:
        return len(self.scores_by_layer)

    def positions(self, layer: int, length: int) -> List[int]:
        return top_positions(
            self.scores_by_layer[layer],
            int(self.slots_by_layer[layer]),
            length,
            self.force_prefix,
        )


# ---------------------------------------------------------------------------
# artifact loading
# ---------------------------------------------------------------------------


def load_plan(path: str) -> Dict[str, object]:
    """Load a budget plan JSON (``P`` per layer, optional ``force_prefix``)."""
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if "P" not in payload:
        raise ValueError(f"{path} has no 'P' field; not a budget plan")
    slots = [int(value) for value in payload["P"]]
    if not slots or min(slots) < 0:
        raise ValueError(f"{path}: P must be a non-empty non-negative list")
    return {
        "P": slots,
        "force_prefix": int(payload.get("force_prefix", 0)),
        "total_budget": payload.get("total_budget"),
        "model": payload.get("model"),
        "residual_length": payload.get("R"),
        "path": str(path),
    }


def load_positions_payload(path: str) -> Dict[str, object]:
    """Load ``layers[].positions`` payloads (static selection / future runs)."""
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    layers = payload.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError(f"{path} has no non-empty 'layers' list")
    frozen = []
    for index, entry in enumerate(layers):
        positions = entry.get("positions") if isinstance(entry, dict) else entry
        if not isinstance(positions, list):
            raise ValueError(f"{path}: layer {index} has no positions list")
        frozen.append([int(position) for position in positions])
    return {
        "frozen_by_layer": frozen,
        "force_prefix": int(payload.get("force_prefix", 0)),
        "prefill_length": payload.get("prefill_length"),
        "total_budget": payload.get("total_budget"),
        "source": payload.get("source", "positions"),
        "path": str(path),
    }


def load_score_artifact(
    path: str, score_kind: str = "exact"
) -> Tuple[List[List[List[float]]], int]:
    """Load per-layer token scores as ``[sample][layer][position]``.

    Returns the nested score list and the score array length.  Keys must look
    like ``{kind}_sample{i}_layer{j}``.
    """
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        prefix = f"{score_kind}_sample"
        samples: Dict[int, Dict[int, List[float]]] = {}
        widths: set[int] = set()
        for key in archive.files:
            if not key.startswith(prefix):
                continue
            rest = key[len(prefix) :]
            if "_layer" not in rest:
                continue
            sample_text, layer_text = rest.split("_layer", 1)
            sample_index, layer_index = int(sample_text), int(layer_text)
            values = np.asarray(archive[key], dtype=np.float64).reshape(-1)
            samples.setdefault(sample_index, {})[layer_index] = values.tolist()
            widths.add(int(values.size))
    if not samples:
        raise ValueError(
            f"{path}: no '{score_kind}_sample*_layer*' arrays found"
        )
    if len(widths) != 1:
        raise ValueError(f"{path}: inconsistent score lengths {sorted(widths)}")
    width = widths.pop()

    ordered_samples = []
    layer_indices = sorted(samples[min(samples)])
    for sample_index in sorted(samples):
        per_layer = samples[sample_index]
        if sorted(per_layer) != layer_indices:
            raise ValueError(
                f"{path}: sample {sample_index} layers {sorted(per_layer)} do not "
                f"match {layer_indices}"
            )
        ordered_samples.append([per_layer[layer] for layer in layer_indices])
    return ordered_samples, width


def _records_with_positions(path: str) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Read a runs.jsonl, returning indexed rows and shared metadata."""
    records: List[Dict[str, object]] = []
    meta: Dict[str, object] = {}
    with Path(path).expanduser().open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            for key in (
                "prefill_length",
                "residual_length",
                "force_prefix",
                "model",
                "group_size",
            ):
                if key in record and key not in meta:
                    meta[key] = record[key]
            positions = None
            for key in ("protected_positions", "selection_indices", "positions"):
                if isinstance(record.get(key), list):
                    positions = record[key]
                    break
            if positions is not None:
                records.append({"positions": positions, "name": record.get("method")})
    return records, meta


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------


@dataclass
class SampleResult:
    sample: str
    length: int
    residual_length: int
    k_residual: int
    v_residual: int
    selected: int
    protected: int
    v_overlap: int
    k_overlap: int
    per_layer: List[Dict[str, object]] = field(default_factory=list)

    @property
    def v_ratio(self) -> float:
        return self.v_overlap / self.selected if self.selected else 0.0

    @property
    def k_ratio(self) -> float:
        return self.k_overlap / self.selected if self.selected else 0.0

    @property
    def v_ratio_all(self) -> float:
        return self.v_overlap / self.protected if self.protected else 0.0

    @property
    def k_ratio_all(self) -> float:
        return self.k_overlap / self.protected if self.protected else 0.0

    def as_dict(self) -> Dict[str, object]:
        return {
            "sample": self.sample,
            "length": self.length,
            "residual_length": self.residual_length,
            "k_residual": self.k_residual,
            "v_residual": self.v_residual,
            "selected": self.selected,
            "protected": self.protected,
            "v_overlap": self.v_overlap,
            "k_overlap": self.k_overlap,
            "v_ratio": self.v_ratio,
            "k_ratio": self.k_ratio,
            "v_ratio_all": self.v_ratio_all,
            "k_ratio_all": self.k_ratio_all,
            "per_layer": self.per_layer,
        }


def analyze_sample(
    provider: _Provider,
    length: int,
    residual_length: int,
    force_prefix: int,
) -> SampleResult:
    """Compute slot/tail overlap for one provider at one ``(T, R)``."""
    if length <= 0:
        raise ValueError(f"length must be > 0, got {length}")
    if force_prefix > length:
        raise ValueError(
            f"force_prefix={force_prefix} exceeds length={length}"
        )
    v_tail = residual_tail_length(length, residual_length, "v")
    k_tail = residual_tail_length(length, residual_length, "k")

    per_layer: List[Dict[str, object]] = []
    selected = protected = v_overlap = k_overlap = 0
    for layer in range(provider.num_layers):
        positions = provider.positions(layer, length)
        layer_selected = len(positions)
        layer_v = overlap_count(positions, length, v_tail)
        layer_k = overlap_count(positions, length, k_tail)
        selected += layer_selected
        # The leading prefix is always protected but never in the tail.
        protected += layer_selected + min(force_prefix, length)
        v_overlap += layer_v
        k_overlap += layer_k
        per_layer.append(
            {
                "layer": layer,
                "selected": layer_selected,
                "v_overlap": layer_v,
                "k_overlap": layer_k,
                "v_ratio": layer_v / layer_selected if layer_selected else 0.0,
                "k_ratio": layer_k / layer_selected if layer_selected else 0.0,
            }
        )
    return SampleResult(
        sample=getattr(provider, "name", "provider"),
        length=length,
        residual_length=residual_length,
        k_residual=k_tail,
        v_residual=v_tail,
        selected=selected,
        protected=protected,
        v_overlap=v_overlap,
        k_overlap=k_overlap,
        per_layer=per_layer,
    )


def summarize_rows(rows: Sequence[Dict[str, object]], source: str) -> List[Dict[str, object]]:
    """One aggregate row per ``(source, length, R)``."""
    groups: Dict[Tuple[int, int], List[Dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((int(row["length"]), int(row["residual_length"])), []).append(row)
    summaries = []
    for (length, residual), group in sorted(groups.items()):
        selected = sum(int(item["selected"]) for item in group)
        protected = sum(int(item["protected"]) for item in group)
        v_overlap = sum(int(item["v_overlap"]) for item in group)
        k_overlap = sum(int(item["k_overlap"]) for item in group)
        samples = len(group)
        summaries.append(
            {
                "source": source,
                "samples": samples,
                "length": length,
                "residual_length": residual,
                "k_residual": int(group[0]["k_residual"]),
                "v_residual": int(group[0]["v_residual"]),
                "selected": selected,
                "protected": protected,
                "v_overlap": v_overlap,
                "k_overlap": k_overlap,
                "v_ratio": v_overlap / selected if selected else 0.0,
                "k_ratio": k_overlap / selected if selected else 0.0,
                "v_ratio_all": v_overlap / protected if protected else 0.0,
                "k_ratio_all": k_overlap / protected if protected else 0.0,
                "v_ratio_max_sample": max(float(item["v_ratio"]) for item in group),
                "k_ratio_max_sample": max(float(item["k_ratio"]) for item in group),
                "per_layer": _layer_distribution_from_rows(group),
            }
        )
    return summaries


def _layer_distribution_from_rows(rows: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    pooled: Dict[str, List[float]] = {"v_ratio": [], "k_ratio": []}
    for row in rows:
        for entry in row.get("per_layer", []):
            if int(entry["selected"]):
                pooled["v_ratio"].append(float(entry["v_ratio"]))
                pooled["k_ratio"].append(float(entry["k_ratio"]))
    summary: Dict[str, Dict[str, float]] = {}
    for key, values in pooled.items():
        if not values:
            summary[key] = {"median": 0.0, "max": 0.0, "mean": 0.0}
        else:
            summary[key] = {
                "median": float(statistics.median(values)),
                "max": float(max(values)),
                "mean": float(statistics.fmean(values)),
            }
    return summary


def build_verdict(summaries: Sequence[Dict[str, object]], threshold: float) -> Dict[str, object]:
    """Apply the pivot's decision rule to every ``(source, T, R)`` summary."""
    decisions = []
    for summary in summaries:
        v_ratio = float(summary["v_ratio"])
        k_ratio = float(summary["k_ratio"])
        k_residual = int(summary["k_residual"])
        decisions.append(
            {
                "source": summary["source"],
                "length": summary["length"],
                "residual_length": summary["residual_length"],
                "v_ratio": v_ratio,
                "k_ratio": k_ratio,
                "k_residual": k_residual,
                "exclude_v_tail": v_ratio > threshold,
                "exclude_k_tail": k_residual > 0 and k_ratio > threshold,
                "note": _decision_note(
                    float(summary["length"]),
                    int(summary["residual_length"]),
                    k_residual,
                    v_ratio,
                    k_ratio,
                    threshold,
                ),
            }
        )
    return {
        "threshold": threshold,
        "any_exclude_v_tail": any(item["exclude_v_tail"] for item in decisions),
        "decisions": decisions,
    }


def _decision_note(
    length: int,
    residual: int,
    k_residual: int,
    v_ratio: float,
    k_ratio: float,
    threshold: float,
) -> str:
    parts = []
    if v_ratio > threshold:
        parts.append(
            f"V overlap {v_ratio:.2%} > {threshold:.0%}: exclude [T-R, T) on V"
        )
    else:
        parts.append(
            f"V overlap {v_ratio:.2%} <= {threshold:.0%}: keep [fp, T) on V"
        )
    if k_residual == 0:
        parts.append("K has no prefill residual window (T % R == 0)")
    elif k_ratio > threshold:
        parts.append(
            f"K overlap {k_ratio:.2%} > {threshold:.0%}: exclude [T-r_k, T) on K"
        )
    else:
        parts.append(f"K overlap {k_ratio:.2%} <= {threshold:.0%}")
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------


def render_markdown(payload: Dict[str, object]) -> str:
    config = payload["config"]
    lines = [
        "# E0: protected-slot / residual-tail overlap",
        "",
        f"- generated: {payload['created_at']}",
        f"- source: {config['source']['kind']} (`{config['source']['path']}`)",
        f"- force_prefix: {config['force_prefix']}, layers: {config['num_layers']}",
        f"- threshold: {config['threshold']:.0%} (V-side exclusion gate)",
        "",
        "`ratio` = selected slots inside the side's residual tail / all selected "
        "slots. `ratio_all` divides by the selected slots **plus** the frozen "
        "prefix slots.",
        "",
        "| source | T | R | K resid | samples | selected | V overlap | V ratio | "
        "V ratio (all) | K overlap | K ratio |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["summary"]:
        lines.append(
            "| {source} | {length} | {residual_length} | {k_residual} | {samples} | "
            "{selected} | {v_overlap} | {v_ratio:.2%} | {v_ratio_all:.2%} | "
            "{k_overlap} | {k_ratio:.2%} |".format(**row)
        )
    lines += ["", "## Verdict", ""]
    for decision in payload["verdict"]["decisions"]:
        lines.append(
            "- `{source}` T={length} R={residual_length}: {note}".format(**decision)
        )
    lines.append("")
    return "\n".join(lines)


def write_outputs(
    payload: Dict[str, object],
    json_out: str,
    md_out: Optional[str],
) -> None:
    json_path = Path(json_out).expanduser()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if md_out:
        md_path = Path(md_out).expanduser()
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown(payload), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _int_list(values: Optional[Sequence[str]]) -> Optional[List[int]]:
    if not values:
        return None
    numbers: List[int] = []
    for value in values:
        for piece in str(value).split(","):
            piece = piece.strip()
            if piece:
                numbers.append(int(piece))
    return numbers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="E0: protected-slot / residual-tail overlap diagnostic (CPU).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--positions_json",
        help="payload with layers[].positions (e.g. static_selection.json)",
    )
    source.add_argument(
        "--scores_npz",
        help="per-position calibration scores (*_sample{i}_layer{j} arrays)",
    )
    parser.add_argument("--plan_json", help="budget plan with P (required for --scores_npz)")
    parser.add_argument(
        "--run",
        help="runs.jsonl for metadata; per-token rows are used only if present",
    )
    parser.add_argument(
        "--score_kind",
        choices=("exact", "proxy"),
        default="exact",
        help="which score family to reconstruct selections from",
    )
    parser.add_argument(
        "--lengths",
        nargs="+",
        help="prefill lengths T to analyze (space/comma separated). "
        "Defaults to the artifact length / payload prefill_length.",
    )
    parser.add_argument(
        "--residual_length",
        nargs="+",
        default=["128"],
        help="residual window R (space/comma separated); must be a group_size multiple",
    )
    parser.add_argument(
        "--force_prefix",
        type=int,
        default=None,
        help="leading positions always protected; defaults to the plan/payload value",
    )
    parser.add_argument(
        "--layer_count",
        type=int,
        default=None,
        help="override the number of layers",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="V-side overlap ratio above which the tail should be excluded",
    )
    parser.add_argument("--json_out", default=DEFAULT_JSON_OUT)
    parser.add_argument("--md_out", default=DEFAULT_MD_OUT)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    run_meta: Dict[str, object] = {}
    run_rows: List[Dict[str, object]] = []
    if args.run:
        run_rows, run_meta = _records_with_positions(args.run)

    # ---- resolve the selection source -------------------------------------
    if args.positions_json:
        payload = load_positions_payload(args.positions_json)
        source_kind = "positions"
        source_path = args.positions_json
        force_prefix = (
            args.force_prefix
            if args.force_prefix is not None
            else int(payload.get("force_prefix", 0))
        )
        num_layers = len(payload["frozen_by_layer"])
        artifact_length = None
        if payload.get("prefill_length"):
            artifact_length = int(payload["prefill_length"])
        providers = [
            FrozenSelectionProvider(
                frozen_by_layer=payload["frozen_by_layer"],
                force_prefix=force_prefix,
                name=str(payload.get("source") or "static"),
            )
        ]
        frozen_by_layer = payload["frozen_by_layer"]
        slots_by_layer = None
        plan_meta = None
    elif args.scores_npz:
        if not args.plan_json:
            raise SystemExit("--scores_npz requires --plan_json (per-layer P)")
        plan = load_plan(args.plan_json)
        slots_by_layer = plan["P"]
        plan_meta = plan
        force_prefix = (
            args.force_prefix
            if args.force_prefix is not None
            else int(plan.get("force_prefix", 0))
        )
        num_layers = len(slots_by_layer)
        samples, artifact_length = load_score_artifact(args.scores_npz, args.score_kind)
        source_kind = f"scores:{args.score_kind}"
        source_path = args.scores_npz
        providers = [
            ScoreSelectionProvider(
                scores_by_layer=sample,
                slots_by_layer=slots_by_layer,
                force_prefix=force_prefix,
                name=f"{Path(args.scores_npz).stem}:sample{index}",
            )
            for index, sample in enumerate(samples)
        ]
        frozen_by_layer = None
    elif run_rows:
        # Future runners that persist per-token indices.
        per_sample = []
        for record in run_rows:
            positions = record["positions"]
            if positions and isinstance(positions[0], (int, float)):
                positions = [positions]  # single layer for all rows
            per_sample.append(positions)
        num_layers = len(per_sample[0])
        if any(len(row) != num_layers for row in per_sample):
            raise SystemExit("--run rows disagree on the number of layers")
        force_prefix = int(args.force_prefix or run_meta.get("force_prefix", 0))
        providers = [
            FrozenSelectionProvider(
                frozen_by_layer=row,
                force_prefix=force_prefix,
                name=str(sample.get("name") or f"run{index}"),
            )
            for index, (row, sample) in enumerate(zip(per_sample, run_rows))
        ]
        source_kind = "run"
        source_path = args.run
        artifact_length = run_meta.get("prefill_length")
        frozen_by_layer = None
        slots_by_layer = None
        plan_meta = None
    else:
        raise SystemExit(
            "no selection source. Runs do not persist per-token indices, so pass\n"
            "  --scores_npz <calibration .npz> --plan_json <plan.json>  (online emulation)\n"
            "or\n"
            "  --positions_json <payload with layers[].positions>       (frozen indices)"
        )

    if args.layer_count is not None:
        if args.layer_count != num_layers:
            raise SystemExit(
                f"--layer_count={args.layer_count} disagrees with the artifact "
                f"({num_layers} layers)"
            )

    # ---- lengths / residual lengths ---------------------------------------
    lengths = _int_list(args.lengths)
    if not lengths:
        if artifact_length:
            lengths = [int(artifact_length)]
        elif frozen_by_layer is not None:
            lengths = [
                max((position for row in frozen_by_layer for position in row), default=0)
                + 1
            ]
        else:
            lengths = [int(run_meta.get("prefill_length") or 512)]
    residual_lengths = _int_list(args.residual_length) or [128]
    if any(value <= 0 for value in residual_lengths):
        raise SystemExit("--residual_length values must be positive")

    if artifact_length is not None:
        too_long = [value for value in lengths if value > int(artifact_length)]
        if too_long and source_kind.startswith("scores"):
            raise SystemExit(
                f"--lengths {too_long} exceed the score artifact length "
                f"({artifact_length}); generate a longer calibration artifact"
            )

    # ---- analyze -----------------------------------------------------------
    rows: List[Dict[str, object]] = []
    for provider in providers:
        for length in lengths:
            for residual in residual_lengths:
                result = analyze_sample(provider, length, residual, force_prefix)
                rows.append(result.as_dict())

    summaries = summarize_rows(rows, source=source_kind)
    verdict = build_verdict(summaries, float(args.threshold))

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if args.positions_json:
        source_info = {"kind": "positions", "path": str(source_path)}
    elif args.scores_npz:
        source_info = {
            "kind": source_kind,
            "path": str(source_path),
            "plan": str(args.plan_json),
            "samples": len(providers),
            "score_length": artifact_length,
            "query_fraction_note": (
                "selections are rebuilt from saved token scores; the actual "
                "runner used query_fraction=0.25, so treat ratios as estimates"
            ),
        }
    else:
        source_info = {"kind": source_kind, "path": str(source_path)}

    payload = {
        "schema_version": SCHEMA_VERSION,
        "created_at": created_at,
        "script": "prefix_overlap",
        "config": {
            "source": source_info,
            "force_prefix": force_prefix,
            "num_layers": num_layers,
            "lengths": lengths,
            "residual_lengths": residual_lengths,
            "threshold": float(args.threshold),
            "plan": plan_meta,
            "run_metadata": run_meta or None,
        },
        "rows": rows,
        "summary": summaries,
        "verdict": verdict,
    }

    write_outputs(payload, args.json_out, args.md_out)
    if not args.quiet:
        print(render_markdown(payload), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
