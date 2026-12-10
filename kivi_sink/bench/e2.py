# coding=utf-8
"""E2 equal-byte ``(R, P_l)`` grid and summary (M4.5).

E2 fixes a nominal per-layer FP budget ``B_l = R + P_l`` and asks whether the
near end (KIVI's residual window ``R``) or the far end (scattered protection
``P_l``) deserves the bytes.  This module is pure Python (no torch, no model)
so the grid and the aggregation can be unit-tested on CPU:

- :func:`build_grid` reproduces the pivot's grid, including the ``R=0``
  approximation (``R=32``), which deliberately overshoots ``B_l`` by one
  ``group_size`` and is therefore marked ``approx_zero_r``;
- :func:`summarize_records` turns the per-cell ``m2_oracle`` JSON records into
  rows, per-``B_l`` groups and a trend label;
- :func:`render_markdown` / :func:`write_summary_csv` render the report.

The exact equal-byte cells (``not approx_zero_r``) satisfy
``B_l = R + P_l``; the ``R=0`` proxy cells use ``R=group_size`` and carry
``B_actual = R + P_l = B_l + group_size``, so they are reported separately and
excluded from the trend decision.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

__all__ = [
    "DEFAULT_BUDGETS",
    "DEFAULT_STEP",
    "build_grid",
    "cell_filename",
    "render_markdown",
    "summarize_records",
    "write_summary_csv",
]

DEFAULT_BUDGETS = (32, 64, 128)
DEFAULT_STEP = 32
SCHEMA_VERSION = 1

TREND_LABELS = {
    "residual_favoured": "best at R=B_l (all bytes to the residual window)",
    "protection_favoured": "best at the smallest R (all bytes to protection)",
    "interior_optimum": "interior R optimum",
    "no_tradeoff": "no equal-byte trade-off at this B_l",
}


def build_grid(
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    step: int = DEFAULT_STEP,
    group_size: int = DEFAULT_STEP,
) -> List[Dict[str, object]]:
    """Cells ``(B_l, R, P_l)`` from the pivot's E2 table.

    For every ``B_l`` the exact cells walk ``R = B_l, B_l - step, ..., step``
    (``P_l = B_l - R``); one extra ``R=0`` proxy cell uses ``R=step`` and
    ``P_l=B_l`` and is flagged ``approx_zero_r``.
    """
    if step <= 0:
        raise ValueError(f"step must be positive, got {step}")
    if group_size <= 0 or step % group_size != 0:
        raise ValueError(
            f"step={step} must be a positive multiple of group_size={group_size}"
        )
    cells: List[Dict[str, object]] = []
    for budget in budgets:
        budget = int(budget)
        if budget <= 0 or budget % step != 0:
            raise ValueError(
                f"budget={budget} must be a positive multiple of step={step}"
            )
        for residual in range(budget, step - 1, -step):
            cells.append(
                {
                    "B_target": budget,
                    "R": residual,
                    "P_l": budget - residual,
                    "approx_zero_r": False,
                }
            )
        cells.append(
            {
                "B_target": budget,
                "R": step,
                "P_l": budget,
                "approx_zero_r": True,
            }
        )
    return cells


def cell_filename(cell: Dict[str, object], allocation: str) -> str:
    """Stable per-cell JSON name (allocation included to avoid collisions)."""
    suffix = "_approx-r0" if cell["approx_zero_r"] else ""
    return (
        f"b{int(cell['B_target'])}_r{int(cell['R'])}"
        f"_p{int(cell['P_l'])}_{allocation}{suffix}.json"
    )


def _plan_layers(record: Dict[str, object], allocation: str) -> List[int]:
    plans = record.get("plans")
    if not isinstance(plans, dict) or allocation not in plans:
        raise ValueError(f"record has no plans[{allocation!r}]")
    plan = plans[allocation]
    layers = plan.get("P") if isinstance(plan, dict) else None
    if not isinstance(layers, list) or not layers:
        raise ValueError(f"record plans[{allocation!r}] has no P list")
    return [int(value) for value in layers]


def _result_entry(record: Dict[str, object], allocation: str) -> Dict[str, object]:
    results = record.get("results")
    if not isinstance(results, dict) or allocation not in results:
        raise ValueError(f"record has no results[{allocation!r}]")
    entry = results[allocation]
    if not isinstance(entry, dict):
        raise ValueError(f"record results[{allocation!r}] is not an object")
    return entry


def _ppl(record: Dict[str, object], allocation: str) -> float:
    entry = _result_entry(record, allocation)
    if entry.get("ppl") is None:
        raise ValueError(f"record results[{allocation!r}] has no ppl")
    return float(entry["ppl"])


def summarize_records(
    cells: Sequence[Dict[str, object]],
    records: Dict[str, Dict[str, object]],
    *,
    allocation: str,
    group_size: int = DEFAULT_STEP,
    expected: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Validate per-cell records and build rows + per-``B_l`` groups.

    ``records`` maps :func:`cell_filename` to the loaded ``m2_oracle`` JSON.
    ``expected`` is the shared contract (``k_bits``, ``v_bits``,
    ``group_size``, ``prefill_length``, ``decode_length``, ``windows``);
    every record must match it.
    """
    expected = dict(expected or {})
    rows: List[Dict[str, object]] = []
    for cell in cells:
        name = cell_filename(cell, allocation)
        if name not in records:
            raise KeyError(f"missing E2 record {name}")
        record = records[name]
        if int(record.get("force_prefix", -1)) != 0:
            raise ValueError(f"{name}: force_prefix must be 0")
        residual = int(record.get("residual_length", -1))
        if residual != int(cell["R"]):
            raise ValueError(
                f"{name}: residual_length={residual} != R={cell['R']}"
            )
        for key, value in expected.items():
            if key in record and record.get(key) != value:
                raise ValueError(
                    f"{name}: {key}={record.get(key)!r} != {value!r}"
                )
        layers = _plan_layers(record, allocation)
        total_p = sum(layers)
        expected_total = int(cell["P_l"]) * len(layers)
        if total_p != expected_total:
            raise ValueError(
                f"{name}: sum(P)={total_p} != P_l*L={expected_total}"
            )
        b_layers = [int(cell["R"]) + value for value in layers]
        entry = _result_entry(record, allocation)
        rows.append(
            {
                "allocation": allocation,
                "B_target": int(cell["B_target"]),
                "R": int(cell["R"]),
                "P_l": int(cell["P_l"]),
                "P_total": total_p,
                "approx_zero_r": bool(cell["approx_zero_r"]),
                "B_actual_mean": sum(b_layers) / float(len(b_layers)),
                "B_actual_min": min(b_layers),
                "B_actual_max": max(b_layers),
                "ppl": _ppl(record, allocation),
                "seconds": entry.get("seconds", record.get("seconds")),
                "tokens": entry.get("tokens", record.get("tokens")),
            }
        )

    # Delta against the all-residual cell (R = B_target, P_l = 0).
    by_target: Dict[int, List[Dict[str, object]]] = {}
    for row in rows:
        by_target.setdefault(int(row["B_target"]), []).append(row)

    groups: List[Dict[str, object]] = []
    for target in sorted(by_target):
        group_rows = sorted(by_target[target], key=lambda item: (-int(item["R"]), int(item["P_l"])))
        exact = [row for row in group_rows if not row["approx_zero_r"]]
        approx = [row for row in group_rows if row["approx_zero_r"]]
        baseline = next(
            (row for row in exact if int(row["R"]) == target), None
        )
        for row in group_rows:
            row["delta_vs_Rmax"] = (
                None if baseline is None else float(row["ppl"]) - float(baseline["ppl"])
            )
        best = min(exact, key=lambda item: float(item["ppl"])) if exact else None
        residuals = sorted({int(row["R"]) for row in exact})
        if len(residuals) <= 1:
            trend = "no_tradeoff"
        elif best is None:
            trend = "no_tradeoff"
        elif int(best["R"]) == max(residuals):
            trend = "residual_favoured"
        elif int(best["R"]) == min(residuals):
            trend = "protection_favoured"
        else:
            trend = "interior_optimum"
        groups.append(
            {
                "allocation": allocation,
                "B_target": target,
                "rows": group_rows,
                "equal_byte_rows": exact,
                "approx_rows": approx,
                "baseline_ppl": None if baseline is None else baseline["ppl"],
                "best": (
                    None
                    if best is None
                    else {
                        "R": int(best["R"]),
                        "P_l": int(best["P_l"]),
                        "ppl": float(best["ppl"]),
                    }
                ),
                "trend": trend,
                "trend_note": TREND_LABELS[trend],
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "allocation": allocation,
        "group_size": int(group_size),
        "expected": expected,
        "rows": rows,
        "groups": groups,
    }


def render_markdown(payload: Dict[str, object]) -> str:
    allocation = payload["allocation"]
    lines = [
        f"# E2 equal-byte curve: {allocation}",
        "",
        "`B_target = R + P_l` is the nominal per-layer budget; `B_actual` is "
        "the realised mean over layers (uniform: constant; attention: min–max). "
        "`R->0` rows are proxies that use `R=group_size` and overshoot by one "
        "step; they are excluded from the trend.",
        "",
        "| B_target | R | P_l | B_actual (min–max) | PPL | Δ vs R=B | note |",
        "| ---: | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for row in payload["rows"]:
        note = "R=0 proxy" if row["approx_zero_r"] else ""
        delta = row.get("delta_vs_Rmax")
        delta_text = "-" if delta is None else f"{delta:+.4f}"
        lines.append(
            f"| {row['B_target']} | {row['R']} | {row['P_l']} | "
            f"{row['B_actual_mean']:.1f} "
            f"({row['B_actual_min']}–{row['B_actual_max']}) | "
            f"{float(row['ppl']):.4f} | {delta_text} | {note} |"
        )
    lines += ["", "## Best split per B_l", ""]
    lines.append("| B_target | best R | best P_l | PPL | trend |")
    lines.append("| ---: | ---: | ---: | ---: | --- |")
    for group in payload["groups"]:
        best = group["best"]
        if best is None:
            continue
        lines.append(
            f"| {group['B_target']} | {best['R']} | {best['P_l']} | "
            f"{best['ppl']:.4f} | {group['trend_note']} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_summary_csv(payload: Dict[str, object], path: Union[str, Path]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "allocation",
        "B_target",
        "R",
        "P_l",
        "P_total",
        "approx_zero_r",
        "B_actual_mean",
        "B_actual_min",
        "B_actual_max",
        "ppl",
        "delta_vs_Rmax",
        "seconds",
        "tokens",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in payload["rows"]:
            writer.writerow({key: row.get(key) for key in fields})
    return path
