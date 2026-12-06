#!/usr/bin/env python3
# coding=utf-8
"""Combine M3 PPL, LongBench and NIAH artifacts into one table.

The three runners write different artifacts (the PPL matrix JSON, LongBench
``pred/<run>/result.json``, and per-method NIAH JSONs).  This script joins them
by M3 method key and renders the table M3 acceptance asks for:

- PPL and ΔPPL vs the KIVI default row;
- LongBench average and Δ vs FP16 ``baseline_v1`` / KIVI default;
- NIAH subset accuracy;
- theoretical FP bytes per token and selection-index bytes.

Missing stages are rendered as ``-``, so the script is safe to run after any
subset of the GPU work.  It never fabricates numbers.  Rows written before the
2026-12-03 main-method change (fp=2/256 -> fp=0/320) are remapped by their
spec: the old ``method`` row feeds ``prefix_attention``, the old
``budget_only_attention`` row feeds ``method``, and old rows whose spec no
longer exists are ignored instead of being mislabelled.

Example::

    python scripts/m3_summary.py \
        --ppl_json results/sink/m3/matrix.json \
        --longbench_root pred \
        --niah_dir results/sink/m3/niah \
        --out_md results/sink/m3/summaries/combined.md \
        --out_csv results/sink/m3/summaries/combined.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kivi_sink.bench.m3 import M3_MATRIX, get_method  # noqa: E402

DEFAULT_TASKS = (
    "triviaqa",
    "qasper",
    "trec",
    "samsum",
    "lcc",
    "repobench-p",
    "qmsum",
    "multi_news",
)
FP16_LONGBENCH = 51.32
KIVI_LONGBENCH = 50.73


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Join M3 PPL / LongBench / NIAH artifacts into one table.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ppl_json", default="results/sink/m3/matrix.json")
    parser.add_argument("--longbench_root", default="pred")
    parser.add_argument("--niah_dir", default="results/sink/m3/niah")
    parser.add_argument("--fp16_longbench", type=float, default=FP16_LONGBENCH)
    parser.add_argument("--kivi_longbench", type=float, default=KIVI_LONGBENCH)
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--out_md", default="results/sink/m3/summaries/combined.md")
    parser.add_argument("--out_csv", default="results/sink/m3/summaries/combined.csv")
    return parser


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _spec_key_for_row(row: Dict[str, object]) -> Optional[str]:
    """Map a stored row back to the current matrix definition.

    The matrix definition changed on 2026-12-03 (main method moved from
    fp=2/256 to fp=0/320).  Remapping by spec means an old
    ``budget_only_attention`` row now feeds ``method`` and an old ``method``
    row feeds ``prefix_attention``; rows whose spec no longer exists (old
    uniform/random/static at fp=2) are simply not used.
    """
    for spec in M3_MATRIX:
        if (
            row.get("allocation") == spec.allocation
            and row.get("selection") == spec.selection
            and row.get("force_prefix") == spec.force_prefix
            and row.get("total_budget") == spec.total_budget
            and row.get("selection_offset", spec.selection_offset)
            == spec.selection_offset
        ):
            return spec.key
    return None


def load_ppl(path: str) -> Dict[str, Dict[str, object]]:
    payload = _read_json(Path(path))
    if not payload:
        return {}
    metadata = payload.get("metadata") or {}
    rows = {}
    for row in payload.get("rows", []):
        method = row.get("method")
        if not method:
            continue
        mapped = _spec_key_for_row(row)
        if mapped is None:
            # Stored under an old spec that no longer exists (e.g. the old
            # fp=2/256 random/uniform/static rows).  Do not silently present
            # them as the new fp=0/320 rows.
            continue
        row = dict(row)
        row.setdefault("metadata", metadata.get(method))
        rows[mapped] = row
    return rows


def _meta_spec_key(meta: Dict[str, object]) -> Optional[str]:
    """Map an artifact's run_meta to the current matrix key, or ``None``.

    Same idea as :func:`_spec_key_for_row`: the old forced-prefix ``method``
    run (fp=2/256) is the current ``prefix_attention`` row, while old
    random/uniform/static runs at fp=2/256 have no current equivalent.
    """
    method = meta.get("method")
    if not method:
        return None
    if method == "fp16":
        return "fp16"
    try:
        current = get_method(method)
    except KeyError:
        return None
    plan = meta.get("plan")
    if not isinstance(plan, dict):
        if current.special == "kivi_default":
            return "kivi_default"
        if current.allocation is None and current.total_budget == 0:
            return current.key  # prefix_only has no plan
        return None
    row = {
        "allocation": current.allocation,
        "selection": current.selection,
        "force_prefix": plan.get("force_prefix"),
        "total_budget": sum(int(value) for value in plan.get("P", [])),
        "selection_offset": current.selection_offset,
    }
    return _spec_key_for_row(row)


def load_longbench(root: str, tasks: Sequence[str]) -> Dict[str, Dict[str, object]]:
    """Average each method across run directories (random seeds included)."""
    root_path = Path(root)
    if not root_path.exists():
        return {}
    grouped: Dict[str, List[float]] = {}
    for run_dir in sorted(root_path.iterdir()):
        if not run_dir.is_dir():
            continue
        meta = _read_json(run_dir / "run_meta.json")
        result = _read_json(run_dir / "result.json")
        if not meta or not result:
            continue
        method = _meta_spec_key(meta)
        if not method:
            continue
        scores = [float(result[task]) for task in tasks if task in result]
        if not scores:
            continue
        grouped.setdefault(method, []).append(sum(scores) / len(scores))
    return {
        method: {
            "longbench_mean": sum(values) / len(values),
            "longbench_runs": len(values),
            "longbench_min": min(values),
            "longbench_max": max(values),
        }
        for method, values in grouped.items()
    }


def load_niah(directory: str) -> Dict[str, Dict[str, object]]:
    root = Path(directory)
    if not root.exists():
        return {}
    grouped: Dict[str, List[float]] = {}
    metas: Dict[str, Dict[str, object]] = {}
    for path in sorted(root.glob("*.json")):
        if path.name == "cases.json":
            continue
        payload = _read_json(path)
        if not payload or "method" not in payload:
            continue
        method = _meta_spec_key(payload)
        if not method:
            continue
        accuracy = payload.get("overall_accuracy")
        if accuracy is None:
            continue
        grouped.setdefault(method, []).append(float(accuracy))
        if payload.get("metadata"):
            metas[method] = payload["metadata"]
    rows = {}
    for method, values in grouped.items():
        rows[method] = {
            "niah_mean": sum(values) / len(values),
            "niah_runs": len(values),
            "niah_min": min(values),
            "niah_max": max(values),
            "metadata": metas.get(method),
        }
    return rows


def build_rows(
    ppl: Dict[str, Dict[str, object]],
    longbench: Dict[str, Dict[str, object]],
    niah: Dict[str, Dict[str, object]],
    *,
    fp16_longbench: float,
    kivi_longbench: float,
    fp16_ppl: Optional[float] = None,
    kivi_ppl_ref: Optional[float] = None,
) -> List[Dict[str, object]]:
    methods = [spec.key for spec in M3_MATRIX] + ["fp16"]
    rows = []
    kivi_ppl = kivi_ppl_ref
    for method in methods:
        ppl_row = ppl.get(method, {})
        if method == "kivi_default" and ppl_row.get("ppl_mean") is not None:
            kivi_ppl = float(ppl_row["ppl_mean"])

    for method in methods:
        spec = None if method == "fp16" else get_method(method)
        ppl_row = ppl.get(method, {})
        niah_row = niah.get(method, {})
        lb_row = longbench.get(method, {})
        metadata = (
            ppl_row.get("metadata")
            or niah_row.get("metadata")
            or (ppl.get(method, {}) or {}).get("metadata")
            or {}
        )
        # The PPL matrix stores metadata separately from rows; load via payload
        # in main and inject it there.
        ppl_value = ppl_row.get("ppl_mean")
        if method == "fp16" and ppl_value is None:
            ppl_value = fp16_ppl
        row = {
            "method": method,
            "label": spec.label if spec is not None else "FP16/BF16 KV",
            "allocation": spec.allocation if spec is not None else None,
            "selection": spec.selection if spec is not None else None,
            "force_prefix": spec.force_prefix if spec is not None else 0,
            "total_budget": spec.total_budget if spec is not None else 0,
            "ppl_mean": ppl_value,
            "ppl_std": ppl_row.get("ppl_std"),
            "longbench_mean": lb_row.get("longbench_mean"),
            "longbench_runs": lb_row.get("longbench_runs"),
            "niah_mean": niah_row.get("niah_mean"),
            "niah_runs": niah_row.get("niah_runs"),
            "fp_bytes_per_token": metadata.get("fp_bytes_per_token"),
            "selection_index_bytes": metadata.get("selection_index_bytes"),
            "note": spec.note if spec is not None else "Reference baseline_v1.",
        }
        ppl_value = row["ppl_mean"]
        row["delta_ppl_vs_kivi"] = (
            float(kivi_ppl) - float(ppl_value)
            if kivi_ppl is not None and ppl_value is not None
            else None
        )
        lb_value = row["longbench_mean"]
        # The two reference rows come from baseline_v1, not from a pred/
        # directory (M0 run_meta has no M3 method field).
        if lb_value is None and method == "fp16":
            lb_value = fp16_longbench
        if lb_value is None and method == "kivi_default":
            lb_value = kivi_longbench
        row["longbench_mean"] = lb_value
        row["delta_lb_vs_fp16"] = (
            float(lb_value) - fp16_longbench if lb_value is not None else None
        )
        row["delta_lb_vs_kivi"] = (
            float(lb_value) - kivi_longbench if lb_value is not None else None
        )
        rows.append(row)
    return rows


COLUMNS = (
    ("method", "method", None),
    ("label", "label", None),
    ("ppl_mean", "PPL", 4),
    ("delta_ppl_vs_kivi", "ΔPPL vs KIVI", 4),
    ("longbench_mean", "LongBench", 2),
    ("delta_lb_vs_fp16", "ΔLB vs FP16", 2),
    ("delta_lb_vs_kivi", "ΔLB vs KIVI", 2),
    ("niah_mean", "NIAH", 3),
    ("fp_bytes_per_token", "FP B/token", 1),
    ("selection_index_bytes", "index B/row", 0),
)


def _format(value, digits: Optional[int]) -> str:
    if value is None:
        return "-"
    if digits is None:
        return str(value)
    if digits == 0:
        return str(int(value))
    return f"{float(value):.{digits}f}"


def key_deltas(rows: Sequence[Dict[str, object]]) -> Dict[str, Optional[float]]:
    """The three M3 acceptance deltas, as PPL improvements (positive = better).

    ``method_vs_kivi`` and ``method_vs_fixed_window`` answer the main
    comparison at the same 320 slots and no fixed prefix;
    ``method_vs_prefix_attention`` measures whether the forced prefix adds
    anything when selection already rediscovers positions 0/1.
    """
    ppl = {row["method"]: row.get("ppl_mean") for row in rows}

    def improvement(better: str, worse: str) -> Optional[float]:
        good = ppl.get(better)
        bad = ppl.get(worse)
        if good is None or bad is None:
            return None
        return float(bad) - float(good)

    return {
        "method_vs_kivi": improvement("method", "kivi_default"),
        "method_vs_fixed_window": improvement("method", "fixed_window"),
        "method_vs_prefix_attention": improvement("method", "prefix_attention"),
    }


def render_key_deltas(deltas: Dict[str, Optional[float]]) -> str:
    labels = (
        ("method_vs_kivi", "method vs KIVI default"),
        ("method_vs_fixed_window", "method vs fixed_window"),
        ("method_vs_prefix_attention", "method vs forced-prefix attention"),
    )
    lines = ["### Key PPL deltas (positive = lower PPL)", ""]
    for key, label in labels:
        value = deltas.get(key)
        if value is None:
            text = "-"
        elif abs(value) < 0.00005:
            text = "~0.0000"
        else:
            text = f"{value:+.4f}"
        lines.append(f"- {label}: {text}")
    return "\n".join(lines)


def render_markdown(rows: Sequence[Dict[str, object]]) -> str:
    header = "| " + " | ".join(label for _, label, _ in COLUMNS) + " |"
    divider = "| " + " | ".join("---" for _ in COLUMNS) + " |"
    lines = [header, divider]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(_format(row.get(key), digits) for key, _, digits in COLUMNS)
            + " |"
        )
    return "\n".join(lines)


def write_csv(rows: Sequence[Dict[str, object]], path: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fields = [key for key, _, _ in COLUMNS] + [
        "ppl_std",
        "longbench_runs",
        "niah_runs",
        "note",
    ]
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    return target


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]

    ppl_payload = _read_json(Path(args.ppl_json)) or {}
    ppl_rows = load_ppl(args.ppl_json)
    # Inject the matrix-level metadata into each row for the combined table.
    metadata = ppl_payload.get("metadata") or {}
    for method, row in ppl_rows.items():
        row.setdefault("metadata", metadata.get(method))

    longbench = load_longbench(args.longbench_root, tasks)
    niah = load_niah(args.niah_dir)
    rows = build_rows(
        ppl_rows,
        longbench,
        niah,
        fp16_longbench=args.fp16_longbench,
        kivi_longbench=args.kivi_longbench,
        fp16_ppl=ppl_payload.get("fp16_reference"),
        kivi_ppl_ref=ppl_payload.get("kivi_reference"),
    )

    deltas = key_deltas(rows)
    markdown = render_markdown(rows) + "\n\n" + render_key_deltas(deltas)
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(markdown + "\n", encoding="utf-8")
    write_csv(rows, args.out_csv)
    print(markdown)
    print()
    print(f"[m3-summary] wrote {out_md} and {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
