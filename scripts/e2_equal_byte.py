#!/usr/bin/env python3
# coding=utf-8
"""E2: equal-byte ``(R, P_l)`` sweep runner (M4.5, GPU).

For every nominal per-layer budget ``B_l = R + P_l`` this script runs the
matching ``scripts/m2_oracle.py`` cell and then aggregates the results into a
PPL-vs-R curve per ``B_l``.

Use ``uniform`` allocation (default) for an exact per-layer equal-byte control;
``--allocations attention`` additionally runs the method's A_l allocation, whose
per-layer ``B_l`` varies (the summary reports the min/max).

Examples
--------
Dry run (prints the commands, no GPU)::

    python scripts/e2_equal_byte.py --dry_run

Full grid on one GPU (serial, survives ssh via nohup)::

    nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
        python scripts/e2_equal_byte.py \
        --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
        --device 7 --k_bits 2 --v_bits 2 \
        --a_l_json results/sink/calibration/llama31_both_prefix2.json \
        --allocations uniform --budgets 32,64,128 \
        --out_dir results/sink/m45/e2 \
        > logs/e2_grid.log 2>&1 &

Re-aggregate existing JSONs without running anything::

    python scripts/e2_equal_byte.py --summarize_only \
        --a_l_json results/sink/calibration/llama31_both_prefix2.json \
        --allocations uniform --out_dir results/sink/m45/e2
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kivi_sink.bench.e2 import (  # noqa: E402
    DEFAULT_BUDGETS,
    DEFAULT_STEP,
    build_grid,
    cell_filename,
    render_markdown,
    summarize_records,
    write_summary_csv,
)

DEFAULT_A_L = "results/sink/calibration/llama31_both_prefix2.json"
ALLOCATIONS = ("uniform", "attention")


def _log(message: str) -> None:
    print(f"[e2] {message}", flush=True)


def _int_list(value: str) -> List[int]:
    return [int(piece) for piece in str(value).split(",") if piece.strip()]


def _layer_count(path: str) -> int:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload.get("a_l"), list):
        return len(payload["a_l"])
    if isinstance(payload.get("layers"), list):
        return len(payload["layers"])
    raise SystemExit(f"{path}: cannot infer the layer count (no a_l/layers)")


def _match_record(record: Dict[str, object], args) -> bool:
    fields = (
        "k_bits",
        "v_bits",
        "group_size",
        "residual_length",
        "prefill_length",
        "decode_length",
        "windows",
        "force_prefix",
    )
    for field in fields:
        if record.get(field) != getattr(args, field):
            return False
    return True


def _m2_command(args, cell: Dict[str, object], allocation: str, total_budget: int, out_path: Path) -> List[str]:
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "m2_oracle.py"),
        "--model_name_or_path",
        args.model_name_or_path,
        "--model_source",
        args.model_source,
        "--device",
        str(args.device) if args.device is not None else "",
        "--k_bits",
        str(args.k_bits),
        "--v_bits",
        str(args.v_bits),
        "--group_size",
        str(args.group_size),
        "--a_l_json",
        args.a_l_json,
        "--configs",
        allocation,
        "--force_prefix",
        "0",
        "--total_budget",
        str(total_budget),
        "--residual_length",
        str(cell["R"]),
        "--residual_side",
        "v",
        "--selection",
        "attention",
        "--prefill_length",
        str(args.prefill_length),
        "--decode_length",
        str(args.decode_length),
        "--windows",
        str(args.windows),
        "--batch_size",
        str(args.batch_size),
        "--dataset",
        args.dataset,
        "--subset",
        args.subset,
        "--split",
        args.split,
        "--json_out",
        str(out_path),
    ]
    if not command[command.index("--device") + 1]:
        del command[command.index("--device") : command.index("--device") + 2]
    if args.cache_dir:
        command += ["--cache_dir", args.cache_dir]
    if args.data_file:
        command += ["--data_file", args.data_file]
    return command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run / aggregate the E2 equal-byte (R, P_l) grid.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model_name_or_path", default="LLM-Research/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--model_source", default="modelscope", choices=("modelscope", "hf"))
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--k_bits", type=int, default=2, choices=(2, 4, 8))
    parser.add_argument("--v_bits", type=int, default=2, choices=(2, 4, 8))
    parser.add_argument("--group_size", type=int, default=32)
    parser.add_argument("--a_l_json", default=DEFAULT_A_L)
    parser.add_argument("--num_layers", type=int, default=None)
    parser.add_argument("--budgets", default=",".join(str(v) for v in DEFAULT_BUDGETS))
    parser.add_argument("--step", type=int, default=DEFAULT_STEP)
    parser.add_argument(
        "--allocations",
        default="uniform",
        help="comma-separated subset of uniform,attention",
    )
    parser.add_argument("--prefill_length", type=int, default=512)
    parser.add_argument("--decode_length", type=int, default=2048)
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--dataset", default="modelscope/wikitext")
    parser.add_argument("--subset", default="wikitext-2-raw-v1")
    parser.add_argument("--split", default="test")
    parser.add_argument("--data_file", default=None)
    parser.add_argument("--out_dir", default="results/sink/m45/e2")
    parser.add_argument(
        "--summarize_only", action="store_true", help="Read existing JSONs, do not run."
    )
    parser.add_argument("--force", action="store_true", help="Re-run existing cells.")
    parser.add_argument("--dry_run", action="store_true", help="Print commands only.")
    parser.add_argument("--json_out", default=None)
    parser.add_argument("--md_out", default=None)
    parser.add_argument("--csv_out", default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    budgets = _int_list(args.budgets)
    allocations = [
        piece.strip() for piece in args.allocations.split(",") if piece.strip()
    ]
    if not allocations:
        raise SystemExit("--allocations selected nothing")
    for allocation in allocations:
        if allocation not in ALLOCATIONS:
            raise SystemExit(
                f"unknown allocation {allocation!r}; choose from {ALLOCATIONS}"
            )
    cells = build_grid(budgets, step=args.step, group_size=args.group_size)
    num_layers = args.num_layers or (
        _layer_count(args.a_l_json) if args.a_l_json else None
    )
    if num_layers is None:
        raise SystemExit("--num_layers is required when --a_l_json is not given")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    expected = {
        "k_bits": args.k_bits,
        "v_bits": args.v_bits,
        "group_size": args.group_size,
        "prefill_length": args.prefill_length,
        "decode_length": args.decode_length,
        "windows": args.windows,
    }

    records: Dict[str, Dict[str, object]] = {}
    for allocation in allocations:
        for cell in cells:
            total_budget = int(cell["P_l"]) * num_layers
            out_path = out_dir / cell_filename(cell, allocation)
            if out_path.exists() and not args.force:
                record = json.loads(out_path.read_text(encoding="utf-8"))
                if _match_record(record, _cell_args(args, cell)):
                    records[out_path.name] = record
                    _log(f"skip {out_path.name} (exists)")
                    continue
                _log(f"re-run {out_path.name}: contract mismatch")
            command = _m2_command(args, cell, allocation, total_budget, out_path)
            if args.dry_run:
                _log("dry-run: " + " ".join(command))
                continue
            if args.summarize_only:
                if out_path.exists():
                    raise SystemExit(
                        f"{out_path}: contract mismatch; re-run it without "
                        "--summarize_only"
                    )
                raise SystemExit(
                    f"missing {out_path}; drop --summarize_only to run it"
                )
            _log(
                f"run B={cell['B_target']} R={cell['R']} P_l={cell['P_l']} "
                f"alloc={allocation} total_budget={total_budget}"
            )
            started = time.perf_counter()
            completed = subprocess.run(command, cwd=str(REPO_ROOT), check=False)
            if completed.returncode != 0:
                _log(f"FAILED ({completed.returncode}): {' '.join(command)}")
                return completed.returncode
            records[out_path.name] = json.loads(
                out_path.read_text(encoding="utf-8")
            )
            _log(
                f"done {out_path.name} in {time.perf_counter() - started:.0f}s"
            )

    if args.dry_run:
        return 0

    summaries = {
        allocation: summarize_records(
            cells,
            records,
            allocation=allocation,
            group_size=args.group_size,
            expected=expected,
        )
        for allocation in allocations
    }

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload = {
        "schema_version": 1,
        "created_at": created_at,
        "config": {
            "model": args.model_name_or_path,
            "k_bits": args.k_bits,
            "v_bits": args.v_bits,
            "group_size": args.group_size,
            "prefill_length": args.prefill_length,
            "decode_length": args.decode_length,
            "windows": args.windows,
            "budgets": budgets,
            "step": args.step,
            "allocations": allocations,
            "num_layers": num_layers,
            "a_l_json": args.a_l_json,
        },
        "allocations": summaries,
    }

    json_out = Path(args.json_out) if args.json_out else out_dir / "summary.json"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_out = Path(args.md_out) if args.md_out else out_dir / "summary.md"
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(
        "\n\n".join(render_markdown(summary) for summary in summaries.values())
        + "\n",
        encoding="utf-8",
    )
    csv_out = Path(args.csv_out) if args.csv_out else out_dir / "summary.csv"
    csv_rows = []
    for summary in summaries.values():
        csv_rows.extend(summary["rows"])
    write_summary_csv({"rows": csv_rows}, csv_out)
    _log(f"wrote {json_out}, {md_out}, {csv_out}")
    print(render_markdown(next(iter(summaries.values()))), flush=True)
    return 0


def _cell_args(args, cell: Dict[str, object]):
    """Per-cell view used by :func:`_match_record`."""
    from types import SimpleNamespace

    values = {
        "k_bits": args.k_bits,
        "v_bits": args.v_bits,
        "group_size": args.group_size,
        "residual_length": int(cell["R"]),
        "prefill_length": args.prefill_length,
        "decode_length": args.decode_length,
        "windows": args.windows,
        "force_prefix": 0,
    }
    return SimpleNamespace(**values)


if __name__ == "__main__":
    raise SystemExit(main())
