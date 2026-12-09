#!/usr/bin/env python3
# coding=utf-8
"""E4: large residual window vs protected prefill (M4.5).

Reference row: ``kivi_default`` with ``R=1024`` and no protection on
``multi_news`` (200 samples).  Compare it with the existing M3/M4.5 protection
row (``R=128`` + 320 slots, multi_news 27.28) using per-sample Rouge-L.

Examples
--------
Run the reference predictions, score them and build the comparison (GPU)::

    nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
        python scripts/e4_residual_window.py --run \
        --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
        --device 2 --k_bits 2 --v_bits 2 --residual_length 1024 \
        --out_dir results/sink/m45/lb_r1024 \
        > logs/e4_r1024.log 2>&1 &

Re-summarize existing predictions (CPU)::

    python scripts/e4_residual_window.py \
        --protected_pred pred/<m3-method run>/multi_news.jsonl \
        --residual_pred pred/<m45-r1024 run>/multi_news.jsonl
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kivi_sink.bench.e4 import (  # noqa: E402
    paired_summary,
    render_markdown,
    run_name,
)

DEFAULT_MODEL = "LLM-Research/Meta-Llama-3.1-8B-Instruct"
DEFAULT_A_L = "results/sink/calibration/llama31_both_prefix2.json"
DEFAULT_TASK = "multi_news"


def _log(message: str) -> None:
    print(f"[e4] {message}", flush=True)


def _load_jsonl(path: Path) -> List[Dict[str, object]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _score_file(path: Path, dataset: str) -> List[float]:
    """Per-sample LongBench score, mirroring ``eval_long_bench.scorer``."""
    from eval_long_bench import dataset2metric

    metric = dataset2metric[dataset]
    rows = _load_jsonl(path)
    scores = []
    for row in rows:
        prediction = str(row["pred"])
        answers = row["answers"]
        if dataset in ["trec", "triviaqa", "samsum", "lsht"]:
            prediction = prediction.lstrip("\n").split("\n")[0]
        best = 0.0
        for ground_truth in answers:
            best = max(
                best,
                metric(
                    prediction,
                    ground_truth,
                    all_classes=row.get("all_classes"),
                ),
            )
        scores.append(float(best) * 100.0)
    return scores


def _check_alignment(protected: Path, residual: Path) -> None:
    first = _load_jsonl(protected)
    second = _load_jsonl(residual)
    if len(first) != len(second):
        raise SystemExit(
            f"sample count differs: {protected} has {len(first)}, "
            f"{residual} has {len(second)}"
        )
    for index, (a, b) in enumerate(zip(first, second)):
        if a.get("answers") != b.get("answers"):
            raise SystemExit(
                f"answers differ at sample {index}; predictions were produced "
                "from different dataset slices/orders"
            )


def _m4_command(args) -> List[str]:
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "m4_longbench.py"),
        "--model_name_or_path",
        args.model_name_or_path,
        "--a_l_json",
        args.a_l_json,
        "--k_bits",
        str(args.k_bits),
        "--v_bits",
        str(args.v_bits),
        "--group_size",
        str(args.group_size),
        "--residual_length",
        str(args.residual_length),
        "--modes",
        "kivi_default",
        "--tasks",
        args.task,
        "--max_samples",
        str(args.max_samples),
        "--max_length",
        str(args.max_length),
        "--prefill_chunk",
        str(args.prefill_chunk),
        "--run_suffix",
        args.run_suffix,
        "--out_dir",
        args.out_dir,
        "--resume",
    ]
    if args.device is not None:
        command += ["--device", str(args.device)]
    return command


def _eval_command(name: str) -> List[str]:
    return [sys.executable, str(REPO_ROOT / "eval_long_bench.py"), "--model", name]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="E4: R=1024 residual window vs protected prefill.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model_name_or_path", default=DEFAULT_MODEL)
    parser.add_argument("--device", default=None)
    parser.add_argument("--k_bits", type=int, default=2, choices=(2, 4, 8))
    parser.add_argument("--v_bits", type=int, default=2, choices=(2, 4, 8))
    parser.add_argument("--group_size", type=int, default=32)
    parser.add_argument("--residual_length", type=int, default=1024)
    parser.add_argument("--protected_residual_length", type=int, default=128)
    parser.add_argument("--protected_suffix", default="m3-method")
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--max_samples", type=int, default=200)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--prefill_chunk", type=int, default=512)
    parser.add_argument("--run_suffix", default="m45-r1024")
    parser.add_argument("--a_l_json", default=DEFAULT_A_L)
    parser.add_argument("--out_dir", default="results/sink/m45/lb_r1024")
    parser.add_argument("--run", action="store_true", help="Run the R=1024 predictions.")
    parser.add_argument("--skip_eval", action="store_true", help="Do not re-score with eval_long_bench.")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--protected_pred", default=None)
    parser.add_argument("--residual_pred", default=None)
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--margin",
        type=float,
        default=0.0,
        help="non-inferiority margin on the 0-100 scale",
    )
    parser.add_argument("--json_out", default="results/sink/m45/e4/summary.json")
    parser.add_argument("--md_out", default="results/sink/m45/e4/summary.md")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    protected_run = (
        f"{args.model_name_or_path.split('/')[-1]}_{args.protected_suffix}_"
        f"{args.max_length}_{args.k_bits}bits_group{args.group_size}_"
        f"residual{args.protected_residual_length}"
    )
    residual_run = run_name(
        args.model_name_or_path,
        mode="kivi_default",
        bits=args.k_bits,
        group_size=args.group_size,
        max_length=args.max_length,
        residual_length=args.residual_length,
        run_suffix=args.run_suffix,
    )
    protected_pred = Path(
        args.protected_pred
        or REPO_ROOT / "pred" / protected_run / f"{args.task}.jsonl"
    )
    residual_pred = Path(
        args.residual_pred
        or REPO_ROOT / "pred" / residual_run / f"{args.task}.jsonl"
    )

    if args.dry_run:
        _log("protected run: " + protected_run)
        _log("residual run:  " + residual_run)
        _log("m4: " + " ".join(_m4_command(args)))
        _log("eval: " + " ".join(_eval_command(residual_run)))
        return 0

    if args.run:
        command = _m4_command(args)
        _log("running R=%d predictions ..." % args.residual_length)
        completed = subprocess.run(command, cwd=str(REPO_ROOT), check=False)
        if completed.returncode != 0:
            _log(f"FAILED ({completed.returncode}): {' '.join(command)}")
            return completed.returncode
        if not args.skip_eval:
            command = _eval_command(residual_run)
            _log("scoring predictions ...")
            completed = subprocess.run(command, cwd=str(REPO_ROOT), check=False)
            if completed.returncode != 0:
                _log(f"FAILED ({completed.returncode}): {' '.join(command)}")
                return completed.returncode

    if not protected_pred.is_file():
        raise SystemExit(
            f"protected predictions missing: {protected_pred}\n"
            "Pass --protected_pred or run the M3 method row first."
        )
    if not residual_pred.is_file():
        raise SystemExit(
            f"residual predictions missing: {residual_pred}\n"
            "Run with --run (GPU) or pass --residual_pred."
        )

    _check_alignment(protected_pred, residual_pred)
    protected_scores = _score_file(protected_pred, args.task)
    residual_scores = _score_file(residual_pred, args.task)
    paired = paired_summary(
        protected_scores,
        residual_scores,
        n_boot=args.n_boot,
        seed=args.seed,
        margin=args.margin,
    )

    reported = {}
    for label, name in (("protected", protected_run), ("residual", residual_run)):
        path = REPO_ROOT / "pred" / name / "result.json"
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            reported[label] = payload.get(args.task)

    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "model": args.model_name_or_path,
            "task": args.task,
            "max_samples": args.max_samples,
            "max_length": args.max_length,
            "k_bits": args.k_bits,
            "v_bits": args.v_bits,
            "group_size": args.group_size,
            "protected_run": protected_run,
            "residual_run": residual_run,
            "protected_pred": str(protected_pred),
            "residual_pred": str(residual_pred),
            "protected_label": (
                f"R={args.protected_residual_length} + 320 protection"
            ),
            "residual_label": f"R={args.residual_length}, no protection",
        },
        "reported_scores": reported,
        "paired": paired,
    }
    json_out = Path(args.json_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_out = Path(args.md_out)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(render_markdown(payload), encoding="utf-8")
    _log(f"wrote {json_out} and {md_out}")
    print(render_markdown(payload), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
