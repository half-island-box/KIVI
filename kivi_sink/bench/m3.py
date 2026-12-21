# coding=utf-8
"""M3 main-matrix registry, budget accounting and result aggregation.

M3 (``docs/kv_cache_sink_protection_roadmap.md``) freezes one main matrix and
a small set of upper-bound / mechanism rows.  This module is the single source
of truth for that matrix so the PPL, LongBench and NIAH runners agree on:

- which layer-allocation / token-selection combination each row means;
- how many seeds a row needs (deterministic rows run once, ``random`` runs at
  least three seeds);
- the theoretical FP-byte and selection-index overhead of a plan;
- how per-seed runs collapse into one summary row.

Everything here is pure Python (no torch, no model) so it can be unit-tested
and used by the CPU-only ``--plans-only`` paths.
"""

from __future__ import annotations

import csv
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "EXTRA_METHODS",
    "M3_MATRIX",
    "MethodSpec",
    "aggregate_seed_records",
    "budget_metadata",
    "expand_seed_runs",
    "get_method",
    "render_markdown_table",
    "summary_row",
    "write_runs_jsonl",
    "write_summary_csv",
    "write_summary_markdown",
]


@dataclass(frozen=True)
class MethodSpec:
    """One row of the M3 matrix.

    ``allocation`` is the layer-budget strategy (``attention`` / ``uniform``)
    or ``None`` when the row uses no per-layer allocation.  ``selection`` is
    the token-selection mode (``attention`` / ``fixed_window`` / ``random`` /
    ``static`` / ``first``) or ``None`` for plain KIVI.  ``special`` marks the
    two rows the runner builds without a budget plan (``kivi_default`` and
    ``all_prefill``).
    """

    key: str
    label: str
    allocation: Optional[str]
    selection: Optional[str]
    force_prefix: int
    total_budget: int
    selection_offset: int = 2
    seeds: Tuple[int, ...] = ()
    main: bool = True
    special: Optional[str] = None
    note: str = ""

    def run_seeds(self) -> Tuple[int, ...]:
        """Seeds to execute: deterministic rows run once, random rows use 3+."""
        return self.seeds or (0,)

    def stores_indices(self) -> bool:
        """Only score-ranked selection needs to persist per-token indices."""
        return self.selection in (
            "attention",
            "sampled_query",
            "static",
            "random",
            "oracle",
        )


# The frozen M3 matrix.  ``main`` rows form the four-group main table; the
# remaining rows are the upper bound and mechanism decomposition required by
# the M3 acceptance criteria.  ``random`` / ``reverse`` / ``quant_error`` /
# ``combined`` layer allocations are deliberately absent: roadmap M3 refers to
# their M2 PPL diagnostic (allocation-strategy spread 0.0018) instead of
# re-running.
M3_MATRIX: Tuple[MethodSpec, ...] = (
    MethodSpec(
        key="kivi_default",
        label="KIVI default (2-bit, no token protection)",
        allocation=None,
        selection=None,
        force_prefix=0,
        total_budget=0,
        special="kivi_default",
        note="Reference row; prototype zero-budget path.",
    ),
    MethodSpec(
        key="method",
        label="SinkBudget: A_l allocation + attention selection (no fixed prefix)",
        allocation="attention",
        selection="attention",
        force_prefix=0,
        total_budget=320,
        note=(
            "Main method: 320 slots distributed by A_l, positions chosen online "
            "by attention; no forced prefix."
        ),
    ),
    MethodSpec(
        key="fixed_window",
        label="Layer-uniform fixed window [2,12), 320 slots",
        allocation="uniform",
        selection="fixed_window",
        force_prefix=0,
        total_budget=320,
        selection_offset=2,
        note="Main control: same slots, same no-prefix budget, no scores.",
    ),
    MethodSpec(
        key="all_prefill",
        label="all_prefill ceiling (every prefill token protected)",
        allocation=None,
        selection="first",
        force_prefix=0,
        total_budget=0,
        main=False,
        special="all_prefill",
        note="Upper bound of the protection family; decode tokens stay quantized.",
    ),
    MethodSpec(
        key="prefix_attention",
        label="forced prefix + attention selection (fp=2, 256 slots)",
        allocation="attention",
        selection="attention",
        force_prefix=2,
        total_budget=256,
        main=False,
        note=(
            "Old main setting, kept for the prefix observation: same 320 slots "
            "as method but 64 of them are forced to positions 0/1."
        ),
    ),
    MethodSpec(
        key="prefix_only",
        label="prefix-only (fp=2, 0 slots)",
        allocation=None,
        selection="first",
        force_prefix=2,
        total_budget=0,
        main=False,
        note="Forced-prefix contribution alone.",
    ),
    MethodSpec(
        key="full_random",
        label="full random (fp=0, 320 slots, 3 seeds)",
        allocation="attention",
        selection="random",
        force_prefix=0,
        total_budget=320,
        seeds=(0, 1, 2),
        main=False,
        note="Chance baseline; mean and spread over three seeds.",
    ),
    MethodSpec(
        key="uniform_attention",
        label="uniform allocation + attention selection (fp=0, 320)",
        allocation="uniform",
        selection="attention",
        force_prefix=0,
        total_budget=320,
        main=False,
        note="Layer-heterogeneity ablation.",
    ),
    MethodSpec(
        key="static_attention",
        label="static top-k selection (frozen calibration positions)",
        allocation="attention",
        selection="static",
        force_prefix=0,
        total_budget=320,
        main=False,
        note="Same budget as method; only the selection time changes.",
    ),
)


EXTRA_METHODS: Tuple[MethodSpec, ...] = (
    MethodSpec(
        key="sampled_query_attention",
        label="SinkBudget: A_l allocation + sampled-query attention selection (fp=0, 320)",
        allocation="attention",
        selection="sampled_query",
        force_prefix=0,
        total_budget=320,
        main=False,
        note=(
            "Flash-compatible proxy row: same layer plan as method, but token "
            "scores come from sampled query attention rows instead of exact "
            "attention."
        ),
    ),
)


def get_method(key: str) -> MethodSpec:
    for spec in (*M3_MATRIX, *EXTRA_METHODS):
        if spec.key == key:
            return spec
    known = ", ".join(spec.key for spec in (*M3_MATRIX, *EXTRA_METHODS))
    raise KeyError(f"unknown M3 method {key!r}; choose from: {known}")


def expand_seed_runs(spec: MethodSpec) -> List[Tuple[str, int]]:
    """``[(method_key, seed), ...]`` for the rows this spec needs."""
    return [(spec.key, seed) for seed in spec.run_seeds()]


def budget_metadata(
    protected_per_layer: Sequence[int],
    *,
    residual_length: int,
    num_kv_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,
    index_bytes: int = 4,
    store_indices: bool = True,
    prefill_length: Optional[int] = None,
) -> Dict[str, object]:
    """Theoretical FP-byte and metadata overhead for one protection plan.

    ``protected_per_layer[l]`` counts *additional* FP-protected tokens in
    layer ``l`` (``force_prefix + P_l``), excluding KIVI's recent FP window
    ``R``.  The recent window is counted separately because every plan pays it
    equally, so it does not differentiate rows.

    - ``protected_bytes_total``: protected-pool bytes at the prefill boundary
      (``sum(protected) * bytes_per_layer_token``).
    - ``fp_bytes_per_token``: *marginal* protected bytes divided by the prefill
      length — "how many extra FP bytes per context token does this row pay".
      ``all_prefill`` therefore reports the full FP16 KV cost per token.
    - ``residual_bytes_total`` / ``fp_bytes_total``: the shared recent window
      and the total FP bytes in the cache at the prefill boundary.
    - ``selection_index_bytes``: per-batch-row index storage.  Score-ranked
      selection stores one ``index_bytes`` integer per slot; contiguous modes
      (prefix / fixed window / all-prefill) are implicit and store 0.
    - ``selection_mask_bytes_prefill``: optional ``[layers, T]`` boolean mask
      at the prefill length, when a caller keeps masks instead of indices.
    """
    if residual_length < 0:
        raise ValueError("residual_length must be >= 0")
    if len(protected_per_layer) < 1:
        raise ValueError("protected_per_layer must not be empty")
    if any(value < 0 for value in protected_per_layer):
        raise ValueError("protected slot counts must be non-negative")
    if num_kv_heads < 1 or head_dim < 1:
        raise ValueError("num_kv_heads and head_dim must be >= 1")
    if dtype_bytes < 1 or index_bytes < 1:
        raise ValueError("dtype_bytes and index_bytes must be >= 1")

    num_layers = len(protected_per_layer)
    protected = sum(int(value) for value in protected_per_layer)
    kv_bytes_per_token = 2 * int(num_kv_heads) * int(head_dim) * int(dtype_bytes)
    protected_bytes = protected * kv_bytes_per_token
    residual_bytes = num_layers * int(residual_length) * kv_bytes_per_token
    index_total = protected * int(index_bytes) if store_indices else 0
    length = int(prefill_length) if prefill_length is not None and int(prefill_length) > 0 else None
    mask_total = num_layers * length if length is not None else None
    return {
        "num_layers": num_layers,
        "protected_slots_total": protected,
        "residual_slots_total": num_layers * int(residual_length),
        "fp_slots_total_including_residual": protected + num_layers * int(residual_length),
        "residual_length": int(residual_length),
        "kv_bytes_per_token": kv_bytes_per_token,
        "protected_bytes_total": protected_bytes,
        "protected_bytes_per_token": (
            protected_bytes / float(length) if length is not None else None
        ),
        "fp_bytes_per_token": (
            protected_bytes / float(length) if length is not None else None
        ),
        "residual_bytes_total": residual_bytes,
        "fp_bytes_total": protected_bytes + residual_bytes,
        "selection_index_bytes": index_total,
        "selection_mask_bytes_prefill": mask_total,
        "stores_indices": bool(store_indices),
    }


def aggregate_seed_records(records: Iterable[Dict[str, object]]) -> Dict[str, object]:
    """Collapse per-seed PPL records into mean / spread.

    ``ppl_std`` is the sample standard deviation (``n - 1``) and is ``None``
    for a single run: deterministic rows must not pretend to have a variance.
    """
    values = [float(record["ppl"]) for record in records if record.get("ppl") is not None]
    if not values:
        return {
            "runs": 0,
            "ppl_mean": None,
            "ppl_std": None,
            "ppl_min": None,
            "ppl_max": None,
        }
    return {
        "runs": len(values),
        "ppl_mean": statistics.fmean(values),
        "ppl_std": statistics.stdev(values) if len(values) > 1 else None,
        "ppl_min": min(values),
        "ppl_max": max(values),
    }


def summary_row(
    spec: MethodSpec,
    aggregated: Dict[str, object],
    *,
    metadata: Optional[Dict[str, object]] = None,
    kivi_ppl: Optional[float] = None,
    fp16_ppl: Optional[float] = None,
) -> Dict[str, object]:
    """Build one CSV/markdown row.

    ``improvement_vs_kivi = kivi_ppl - ppl`` (positive is better) and
    ``gap_to_fp16 = ppl - fp16_ppl`` (positive means the method is worse than
    FP16).  Both follow the M0/M2 convention.
    """
    metadata = metadata or {}
    ppl = aggregated.get("ppl_mean")
    improvement = (
        kivi_ppl - float(ppl)
        if kivi_ppl is not None and ppl is not None
        else None
    )
    gap = (
        float(ppl) - fp16_ppl
        if fp16_ppl is not None and ppl is not None
        else None
    )
    return {
        "method": spec.key,
        "label": spec.label,
        "allocation": spec.allocation,
        "selection": spec.selection,
        "force_prefix": spec.force_prefix,
        "total_budget": spec.total_budget,
        "seeds": ",".join(str(seed) for seed in spec.run_seeds()),
        "runs": aggregated.get("runs"),
        "ppl_mean": ppl,
        "ppl_std": aggregated.get("ppl_std"),
        "ppl_min": aggregated.get("ppl_min"),
        "ppl_max": aggregated.get("ppl_max"),
        "improvement_vs_kivi": improvement,
        "gap_to_fp16": gap,
        "protected_slots_total": metadata.get("protected_slots_total"),
        "fp_bytes_per_token": metadata.get("fp_bytes_per_token"),
        "selection_index_bytes": metadata.get("selection_index_bytes"),
        "note": spec.note,
    }


SUMMARY_COLUMNS = (
    "method",
    "label",
    "allocation",
    "selection",
    "force_prefix",
    "total_budget",
    "seeds",
    "runs",
    "ppl_mean",
    "ppl_std",
    "ppl_min",
    "ppl_max",
    "improvement_vs_kivi",
    "gap_to_fp16",
    "protected_slots_total",
    "fp_bytes_per_token",
    "selection_index_bytes",
    "note",
)


def write_runs_jsonl(records: Iterable[Dict[str, object]], path: str) -> Path:
    """Append one JSON object per executed (method, seed) run."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return target


def write_summary_csv(rows: Iterable[Dict[str, object]], path: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in SUMMARY_COLUMNS})
    return target


def _format(value, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown_table(rows: Sequence[Dict[str, object]]) -> str:
    """Render summary rows as a markdown table (for docs / stdout)."""
    columns = (
        ("method", "method"),
        ("allocation", "allocation"),
        ("selection", "selection"),
        ("force_prefix", "fp"),
        ("total_budget", "slots"),
        ("ppl_mean", "PPL"),
        ("ppl_std", "std"),
        ("improvement_vs_kivi", "Δ vs KIVI"),
        ("gap_to_fp16", "Δ vs FP16"),
        ("fp_bytes_per_token", "FP B/token"),
        ("selection_index_bytes", "index B/row"),
    )
    header = "| " + " | ".join(label for _, label in columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, divider]
    for row in rows:
        lines.append(
            "| " + " | ".join(_format(row.get(key)) for key, _ in columns) + " |"
        )
    return "\n".join(lines)


def write_summary_markdown(rows: Sequence[Dict[str, object]], path: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_markdown_table(rows) + "\n", encoding="utf-8")
    return target
