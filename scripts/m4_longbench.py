#!/usr/bin/env python3
# coding=utf-8
"""LongBench long-output runner for M4 decode policies.

This is the LongBench counterpart of ``benchmarks/gsm8k.py``.  It reuses the
existing ``pred_long_bench.py`` prompt/truncation path and writes predictions
in the layout ``eval_long_bench.py`` already understands, so scoring stays the
unchanged M0 code path.  The default task subset is the long-generation half of
the M3 eight-task set: ``samsum, multi_news, qmsum, lcc, repobench-p``.

Every protected mode is compared at the same ``force_prefix * layers +
sum(P_l)`` FP-slot budget; ``combined_static`` moves no slots to decode, while
the ``dynamic_*`` rows move ``D_l`` slots there.

Examples
--------
CPU build check (no model/data)::

    python scripts/m4_longbench.py --build_only \
        --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
        --a_l_json results/sink/calibration/llama31_both_prefix2.json \
        --out_dir results/sink/m4

GPU run (nohup keeps it alive after ssh disconnects)::

    nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
        python scripts/m4_longbench.py \
        --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
        --device 4 --k_bits 2 --v_bits 2 \
        --a_l_json results/sink/calibration/llama31_both_prefix2.json \
        --modes combined_static,dynamic_immediate,dynamic_threshold,dynamic_score_rank \
        --tasks samsum,multi_news,qmsum,lcc,repobench-p \
        --max_samples 50 --prefill_chunk 512 --resume \
        > logs/m4_longbench.log 2>&1 &
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.gsm8k import (  # noqa: E402
    _build_plan,
    _load_a_l,
    _options_for_mode,
    _plan_fingerprint,
)
from kivi_sink.config import load_plan  # noqa: E402
from kivi_sink.bench.m4 import (  # noqa: E402
    ensure_decode_retired,
    get_mode,
    mode_metadata,
)
from kivi_sink.metrics import collect_decode_metrics  # noqa: E402
from kivi_sink.prefix_runtime import (  # noqa: E402
    apply_prefix_to_model,
    merge_prefix_stats,
    resolve_prefix_entry_from_args,
    validate_entry_against_options,
)
from kivi_sink.prototype import disable_fake_quant, enable_fake_quant  # noqa: E402

DEFAULT_TASKS = ("samsum", "multi_news", "qmsum", "lcc", "repobench-p")
DEFAULT_MODES = (
    "kivi_default",
    "combined_static",
)


def _log(message: str) -> None:
    print(f"[m4-longbench] {message}", flush=True)


_LONG = None


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _longbench():
    global _LONG
    if _LONG is None:
        _LONG = _load_module(
            "pred_long_bench_for_m4", REPO_ROOT / "pred_long_bench.py"
        )
    return _LONG


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LongBench long-output predictions for M4 decode policies.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--cache_dir", default=None)

    from utils.device_utils import add_device_argument
    from utils.modelscope_hub import (
        add_data_source_argument,
        add_model_source_argument,
    )

    add_model_source_argument(parser)
    add_data_source_argument(parser)
    add_device_argument(parser)

    parser.add_argument("--k_bits", type=int, default=2, choices=(2, 4, 8, 16))
    parser.add_argument("--v_bits", type=int, default=2, choices=(2, 4, 8, 16))
    parser.add_argument("--group_size", type=int, default=32)
    parser.add_argument("--residual_length", type=int, default=128)

    parser.add_argument("--a_l_json", default=None)
    parser.add_argument("--plan_in", default=None)
    parser.add_argument("--total_budget", type=int, default=256)
    parser.add_argument("--force_prefix", type=int, default=2)
    parser.add_argument("--eta", type=float, default=0.1)
    parser.add_argument("--lambda_", type=float, default=0.5)
    parser.add_argument("--score_mode", default="residual",
                        choices=("residual", "full"))
    parser.add_argument("--num_layers", type=int, default=None)
    parser.add_argument("--num_kv_heads", type=int, default=8,
                        help="metadata-only KV head count before the model loads")
    parser.add_argument("--head_dim", type=int, default=128,
                        help="metadata-only head dim before the model loads")

    parser.add_argument("--modes", default=",".join(DEFAULT_MODES))
    parser.add_argument("--decode_threshold", type=float, default=0.0)
    parser.add_argument("--decode_obs_window", type=int, default=None,
                        help="override obs window for default-window dynamic modes")
    parser.add_argument("--decode_score_decay", type=float, default=1.0)
    parser.add_argument("--decode_reorder_every", type=int, default=0)
    parser.add_argument("--query_fraction", type=float, default=0.25)
    parser.add_argument(
        "--residual_side",
        choices=("v", "k", "none"),
        default="v",
        help="M4.5 residual-aware selection bound; 'v' also covers K's tail",
    )
    parser.add_argument("--prefill_chunk", type=int, default=512)
    parser.add_argument("--prefix_registry", default=None)
    parser.add_argument("--prefix_key", default=None)
    parser.add_argument("--dual_pool", action="store_true",
                        help="use the M5 logical dual-pool cache + segmented attention")
    parser.add_argument("--decode_kernel", default=None,
                        choices=("torch", "triton"),
                        help="M6 fused segmented decode kernel (requires --dual_pool)")

    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--max_gen", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_root", default="pred")
    parser.add_argument("--run_suffix", default=None)
    parser.add_argument("--out_dir", default="results/sink/m4")
    parser.add_argument("--json_out", default=None)
    parser.add_argument("--build_only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser


def _parse_modes(value: str) -> List:
    modes = [get_mode(piece.strip()) for piece in value.split(",") if piece.strip()]
    if not modes:
        raise SystemExit("--modes selected nothing")
    for mode in modes:
        if mode.prefill != "none" and not mode.dynamic and mode.prefill != "P":
            raise SystemExit(f"unsupported mode {mode.key}")
    return modes


def _run_name(args, mode_key: str, bits: int) -> str:
    model = args.model_name_or_path.split("/")[-1]
    suffix = (
        f"{args.run_suffix}-{mode_key}" if args.run_suffix else f"m4-{mode_key}"
    )
    return (
        f"{model}_{suffix}_{args.max_length}_{bits}bits_"
        f"group{args.group_size}_residual{args.residual_length}"
    )


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ensure_decode_retired(args, parser)
    if args.prefill_chunk < 0:
        parser.error("--prefill_chunk must be >= 0")
    if not (0.0 < args.query_fraction <= 1.0):
        parser.error("--query_fraction must be in (0, 1]")
    if not (0.0 < args.decode_score_decay <= 1.0):
        parser.error("--decode_score_decay must be in (0, 1]")
    if args.decode_threshold < 0:
        parser.error("--decode_threshold must be >= 0")
    if args.decode_obs_window is not None and args.decode_obs_window < 0:
        parser.error("--decode_obs_window must be >= 0")
    if not (0.0 <= args.eta <= 1.0):
        parser.error("--eta must be in [0, 1]")

    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    if not tasks:
        parser.error("--tasks selected nothing")
    modes = _parse_modes(args.modes)
    if any(mode.prefill != "none" for mode in modes) and (
        args.k_bits >= 16 or args.v_bits >= 16
    ):
        raise SystemExit(
            "protected M4 modes need the KIVI path (k_bits/v_bits < 16); "
            "run kivi_default alone for a full-precision reference"
        )

    out_dir = Path(args.out_dir)
    num_layers = args.num_layers
    if args.plan_in:
        plan = load_plan(args.plan_in)
        num_layers = len(plan.P)
    else:
        if num_layers is None and args.a_l_json:
            num_layers = len(_load_a_l(args))
        if num_layers is None:
            raise SystemExit(
                "--num_layers is required (or pass a calibration JSON / plan)"
            )
        plan = _build_plan(args, num_layers)
    fingerprint = _plan_fingerprint(plan)

    if args.build_only:
        payload = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": args.model_name_or_path,
            "num_layers": len(plan.P),
            "plan": plan.to_dict(),
            "plan_fingerprint": fingerprint,
            "tasks": tasks,
            "modes": {
                mode.key: {
                    "metadata": mode_metadata(
                        plan,
                        mode,
                        residual_length=args.residual_length,
                        num_kv_heads=args.num_kv_heads,
                        head_dim=args.head_dim,
                    ),
                    "layers": [
                        {"budget": option.budget}
                        for option in _options_for_mode(
                            mode, plan, args, len(plan.P)
                        )
                    ],
                }
                for mode in modes
            },
        }
        json_out = Path(args.json_out) if args.json_out else out_dir / "longbench_plan.json"
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        _log(f"built {len(modes)} mode plan(s); no model loaded")
        _log(f"wrote {json_out}")
        return 0

    import torch
    from utils.device_utils import resolve_device
    from utils.modelscope_hub import load_long_bench_task
    from utils.resume import load_or_write_meta, read_valid_jsonl_count

    from benchmarks.gsm8k import _load_model

    longbench = _longbench()
    model_name = args.model_name_or_path.split("/")[-1]
    model2maxlen = json.loads((REPO_ROOT / "config" / "model2maxlen.json").read_text())
    if args.max_length is None:
        args.max_length = int(model2maxlen.get(model_name, 4096))
    if args.max_gen is None:
        dataset2maxlen = json.loads(
            (REPO_ROOT / "config" / "dataset2maxlen.json").read_text()
        )
    else:
        dataset2maxlen = None
    dataset2prompt = json.loads(
        (REPO_ROOT / "config" / "dataset2prompt.json").read_text()
    )

    device = resolve_device(args.device)
    if device.type == "cuda" and device.index is not None:
        device = torch.device(f"cuda:{device.index}")
    model, tokenizer, _ = _load_model(args, device)
    num_layers = len(model.model.layers)
    if len(plan.P) != num_layers:
        raise SystemExit(f"plan has {len(plan.P)} layers, model has {num_layers}")
    config = model.config
    num_kv_heads = int(getattr(config, "num_key_value_heads", 8))
    head_dim = int(config.hidden_size // config.num_attention_heads)
    data_source = args.data_source or args.model_source
    _log(f"loaded {args.model_name_or_path} ({num_layers} layers) on {device}")
    prefix_entry = resolve_prefix_entry_from_args(args)

    rows = []
    for mode in modes:
        options = _options_for_mode(mode, plan, args, num_layers)
        patched = mode.prefill != "none"
        args.prefix_entry = (
            prefix_entry
            if patched
            and prefix_entry is not None
            and plan.force_prefix == prefix_entry.fp
            else None
        )
        effective_bits = args.k_bits
        run_name = _run_name(args, mode.key, effective_bits)
        pred_dir = Path(args.output_root) / run_name
        pred_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "model_name_or_path": args.model_name_or_path,
            "model_source": args.model_source,
            "mode": mode.key,
            "plan_fingerprint": fingerprint,
            "prefix_key": (
                args.prefix_entry.key
                if getattr(args, "prefix_entry", None) is not None
                else None
            ),
            "k_bits": args.k_bits,
            "v_bits": args.v_bits,
            "group_size": args.group_size,
            "residual_length": args.residual_length,
            "max_length": args.max_length,
            "prefill_chunk": args.prefill_chunk,
            "dual_pool": bool(getattr(args, "dual_pool", False)),
            "decode_threshold": args.decode_threshold,
            "decode_obs_window": args.decode_obs_window,
            "decode_score_decay": args.decode_score_decay,
            "decode_reorder_every": args.decode_reorder_every,
            "tasks": tasks,
            "max_samples": args.max_samples,
        }
        if getattr(args, "decode_kernel", None) is not None:
            meta["decode_kernel"] = args.decode_kernel
        try:
            load_or_write_meta(
                str(pred_dir / "run_meta.json"), meta, resume=args.resume
            )
        except ValueError as exc:
            raise SystemExit(f"[resume] {exc}") from exc

        mode_prefix_stats = None
        if patched:
            validate_entry_against_options(options, args.prefix_entry)
            enable_fake_quant(model, options)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

        def _prefix_hook(model, input_ids, _entry=args.prefix_entry):
            nonlocal mode_prefix_stats
            if _entry is not None:
                mode_prefix_stats = merge_prefix_stats(
                    mode_prefix_stats,
                    apply_prefix_to_model(model, _entry, input_ids),
                )

        longbench.seed_everything(args.seed)
        task_results = {}
        for task in tasks:
            data = load_long_bench_task(
                task,
                split="test",
                data_source=data_source,
                data_dir=args.data_dir,
                cache_dir=args.cache_dir,
            )
            if args.max_samples is not None:
                data = data.select(range(min(args.max_samples, len(data))))
            out_path = pred_dir / f"{task}.jsonl"
            done = (
                read_valid_jsonl_count(str(out_path), expected_total=len(data))
                if args.resume
                else 0
            )
            if done >= len(data):
                _log(f"skip completed {mode.key}/{task}: {done}/{len(data)}")
                task_results[task] = {"samples": done, "skipped": True}
                continue
            _log(f"predicting {mode.key}/{task}: {len(data)} samples (start={done})")
            with out_path.open("a" if done else "w", encoding="utf-8") as handle:
                longbench.get_pred(
                    model,
                    tokenizer,
                    data,
                    args.max_length,
                    dataset2maxlen[task] if dataset2maxlen is not None else args.max_gen,
                    dataset2prompt[task],
                    task,
                    device,
                    model_name,
                    start_index=done,
                    out_file=handle,
                    pre_forward=_prefix_hook,
                )
            task_results[task] = {"samples": len(data), "skipped": False}

        metrics = collect_decode_metrics(model) if patched else None
        if patched:
            disable_fake_quant(model)
        rows.append(
            {
                "mode": mode.key,
                "run_name": run_name,
                "patched": patched,
                "tasks": task_results,
                "eval_command": f"python eval_long_bench.py --model {run_name}",
                "metadata": mode_metadata(
                    plan,
                    mode,
                    residual_length=args.residual_length,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                ),
                "decode_metrics": metrics,
                "prefix": mode_prefix_stats,
            }
        )
        _log(f"{mode.key}: predictions at {pred_dir}")
        _log(f"score with: python eval_long_bench.py --model {run_name}")

    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model_name_or_path,
        "plan": plan.to_dict(),
        "plan_fingerprint": fingerprint,
        "prefix": (
            {"key": prefix_entry.key, **prefix_entry.to_dict()}
            if prefix_entry is not None
            else None
        ),
        "contract": {
            "k_bits": args.k_bits,
            "v_bits": args.v_bits,
            "group_size": args.group_size,
            "residual_length": args.residual_length,
            "max_length": args.max_length,
            "max_gen": args.max_gen,
            "tasks": tasks,
            "max_samples": args.max_samples,
        },
        "rows": rows,
    }
    json_out = Path(args.json_out) if args.json_out else out_dir / "longbench.json"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _log(f"wrote {json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
