#!/usr/bin/env python3
# coding=utf-8
"""M3 LongBench runner for the sink-protection matrix.

LongBench cannot exercise per-token protection through the upstream KIVI path:
its prefill uses flash attention (no weights) and the cache only stores packed
K/V plus a prefix.  This runner therefore reuses the M2 fake-quant prototype
(:mod:`kivi_sink.prototype`) for every protected row and keeps the upstream
KIVI / FP16 path for the two reference rows.

It writes predictions in the layout ``eval_long_bench.py`` already understands::

    pred/<run_name>/{task}.jsonl

so scoring stays exactly the M0 code path::

    python eval_long_bench.py --model <run_name>

The run name encodes method and KIVI configuration, e.g.
``Meta-Llama-3.1-8B-Instruct_m3-method_4096_2bits_group32_residual128``.

Examples
--------
Method row (GPU, survives ssh disconnect)::

    nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \\
        python scripts/m3_longbench.py \\
        --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \\
        --device 4 --k_bits 2 --v_bits 2 --method method \\
        --a_l_json results/sink/calibration/llama31_both_prefix2.json \\
        --tasks triviaqa,qasper,trec,samsum,lcc,repobench-p,qmsum,multi_news \\
        --prefill_chunk 512 \\
        > logs/m3_longbench_method.log 2>&1 &

Then score with the printed ``eval_long_bench.py --model ...`` command.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kivi_sink.bench.m3 import EXTRA_METHODS, M3_MATRIX, get_method  # noqa: E402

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
REFERENCE_METHODS = ("fp16", "kivi_default")
# all_prefill protects every prefill token, so its budget is the actual prompt
# length.  LongBench prompts vary; the ceiling row stays in the PPL matrix.
RUN_METHODS = (
    tuple(spec.key for spec in M3_MATRIX if spec.key != "all_prefill")
    + tuple(spec.key for spec in EXTRA_METHODS)
    + ("fp16",)
)


def _log(message: str) -> None:
    print(f"[m3-longbench] {message}", flush=True)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_LONG = None
_MATRIX = None


def _longbench():
    global _LONG
    if _LONG is None:
        _LONG = _load_module("pred_long_bench_for_m3", REPO_ROOT / "pred_long_bench.py")
    return _LONG


def _matrix_module():
    global _MATRIX
    if _MATRIX is None:
        _MATRIX = _load_module("m3_matrix_for_longbench", REPO_ROOT / "scripts" / "m3_matrix.py")
    return _MATRIX


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run LongBench predictions for one M3 method row.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--cache_dir", default=None)

    from utils.modelscope_hub import add_model_source_argument
    from utils.device_utils import add_device_argument

    add_model_source_argument(parser)
    add_device_argument(parser)

    parser.add_argument("--k_bits", type=int, default=2, choices=(2, 4, 8, 16))
    parser.add_argument("--v_bits", type=int, default=2, choices=(2, 4, 8, 16))
    parser.add_argument("--group_size", type=int, default=32)
    parser.add_argument("--residual_length", type=int, default=128)
    parser.add_argument("--method", required=True, choices=RUN_METHODS,
                        help="M3 matrix row, or fp16 / kivi_default reference")
    parser.add_argument("--a_l_json", default="results/sink/calibration/llama31_both_prefix2.json")
    parser.add_argument("--e_l_json", default=None)
    parser.add_argument("--static_selection_json", default=None)
    parser.add_argument("--plan_in", default=None,
                        help="optional budget plan JSON overriding the matrix allocation")

    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--max_samples", type=int, default=None,
                        help="limit samples per task for a smoke run")
    parser.add_argument("--max_length", type=int, default=None,
                        help="prompt cap; defaults to config/model2maxlen.json")
    parser.add_argument("--max_gen", type=int, default=None,
                        help="override per-task generation length")
    parser.add_argument("--prefill_chunk", type=int, default=512,
                        help="chunked eager prefill (0 = monolithic; 512 fits 4k on 24GB)")
    parser.add_argument("--query_fraction", type=float, default=0.25)
    parser.add_argument("--proxy_num_queries", type=int, default=16)
    parser.add_argument(
        "--proxy_query_mode",
        default="stratified",
        choices=("stratified", "last", "random"),
    )
    parser.add_argument("--proxy_query_seed", type=int, default=0)
    parser.add_argument("--proxy_chunk_size", type=int, default=0)
    parser.add_argument(
        "--residual_side",
        choices=("v", "k", "none"),
        default="v",
        help="M4.5 residual-aware selection bound",
    )
    parser.add_argument("--prefix_registry", default=None)
    parser.add_argument("--prefix_key", default=None)
    parser.add_argument("--dual_pool", action="store_true",
                        help="use the M5 logical dual-pool cache + segmented attention")
    parser.add_argument("--decode_kernel", default=None,
                        choices=("torch", "triton"),
                        help="M6 fused segmented decode kernel (requires --dual_pool)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_source", default=None, choices=(None, "modelscope", "hf"))
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--output_root", default="pred")
    parser.add_argument("--run_suffix", default=None,
                        help="override the run directory suffix (default m3-<method>)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--json_out", default=None)
    return parser


def _load_scores(path: Optional[str], kind: str, force_prefix: int, score_mode: str):
    if not path:
        return None
    matrix = _matrix_module()
    m2 = matrix._load_m2()
    return m2._load_vector(path, kind, force_prefix, score_mode)


def _plan_for_method(method: str, args, num_layers: int, a_l):
    """Build the row's budget plan; ``a_l`` must match the row's prefix basis."""
    matrix = _matrix_module()
    if method in REFERENCE_METHODS:
        return None
    spec = get_method(method)
    if args.plan_in:
        from kivi_sink.config import load_plan

        plan = load_plan(args.plan_in)
        if len(plan.P) != num_layers:
            raise SystemExit(
                f"{args.plan_in} has {len(plan.P)} layers, model has {num_layers}"
            )
        return plan
    helper_args = SimpleNamespace(
        model_name_or_path=args.model_name_or_path,
        calibration_jsonl=None,
        longbench_task=None,
        lambda_=0.5,
        score_mode="residual",
        residual_length=args.residual_length,
        prefill_length=args.max_length,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        dtype_bytes=2,
    )
    if spec.allocation is None:
        return None
    return matrix._build_plan_for_spec(spec, helper_args, num_layers, a_l, None)


def _options_for_method(method: str, plan, args, num_layers: int, static_positions):
    matrix = _matrix_module()
    if method in REFERENCE_METHODS:
        return None
    spec = get_method(method)
    helper_args = SimpleNamespace(
        prefill_length=args.max_length,
        query_fraction=args.query_fraction,
        prefill_chunk=args.prefill_chunk,
        selection_offset=spec.selection_offset,
        dual_pool=getattr(args, "dual_pool", False),
        decode_kernel=getattr(args, "decode_kernel", None),
        residual_side=getattr(args, "residual_side", "v"),
        proxy_num_queries=getattr(args, "proxy_num_queries", 16),
        proxy_query_mode=getattr(args, "proxy_query_mode", "stratified"),
        proxy_query_seed=getattr(args, "proxy_query_seed", 0),
        proxy_chunk_size=getattr(args, "proxy_chunk_size", 0),
    )
    return matrix._options_for_spec(
        spec, plan, helper_args, num_layers, seed=args.seed,
        static_positions=static_positions,
    )


def _run_name(args, bits: int) -> str:
    model = args.model_name_or_path.split("/")[-1]
    suffix = args.run_suffix or f"m3-{args.method}"
    return (
        f"{model}_{suffix}_{args.max_length}_{bits}bits_"
        f"group{args.group_size}_residual{args.residual_length}"
    )


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.prefill_chunk < 0:
        parser.error("--prefill_chunk must be >= 0")
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    if not tasks:
        parser.error("--tasks selected nothing")

    # Model config / tokenizer / dataset helpers come from the existing
    # LongBench entry point, so there is a single prompt and truncation path.
    from utils.modelscope_hub import load_long_bench_task, resolve_model_path
    from utils.tokenizer_utils import load_llama_tokenizer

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

    # Loading the model through ppl_eval keeps one KIVI/FP16 loading path.
    import ppl_eval

    device = None
    from utils.device_utils import resolve_device

    device = resolve_device(args.device)
    if device.type == "cuda" and device.index is not None:
        import torch

        device = torch.device(f"cuda:{device.index}")
    model_path = resolve_model_path(
        args.model_name_or_path,
        model_source=args.model_source,
        cache_dir=args.cache_dir,
    )
    tokenizer = load_llama_tokenizer(model_path, args.model_name_or_path)

    effective_bits = 16 if args.method == "fp16" else args.k_bits
    if args.method == "fp16" and (args.k_bits != 16 or args.v_bits != 16):
        _log("fp16 row overrides k_bits/v_bits to 16")
    load_args = SimpleNamespace(
        k_bits=16 if args.method == "fp16" else args.k_bits,
        v_bits=16 if args.method == "fp16" else args.v_bits,
        group_size=args.group_size,
        residual_length=args.residual_length,
        protect_prefix=0,
        cache_dir=args.cache_dir,
    )
    model = ppl_eval.load_model(load_args, model_path, device)
    model.eval()
    num_layers = len(model.model.layers)
    config = model.config
    args.num_kv_heads = int(
        getattr(config, "num_key_value_heads", getattr(config, "num_attention_heads", 8))
    )
    args.head_dim = int(config.hidden_size // config.num_attention_heads)
    _log(f"loaded {args.model_name_or_path} ({num_layers} layers) on {device}")

    from kivi_sink.prefix_runtime import (
        apply_prefix_to_model,
        merge_prefix_stats,
        resolve_prefix_entry_from_args,
        validate_entry_against_options,
    )

    prefix_entry = resolve_prefix_entry_from_args(args)
    args.prefix_entry = None

    plan = None
    options = None
    static_positions = None
    metadata = None
    if args.method not in REFERENCE_METHODS:
        spec = get_method(args.method)
        basis = None
        if spec.allocation == "attention":
            a_l = _load_scores(args.a_l_json, "a_l", 2, "residual")
            a_l_full = None
            if spec.force_prefix == 0:
                try:
                    a_l_full = _load_scores(args.a_l_json, "a_l", 0, "full")
                except SystemExit:
                    a_l_full = a_l
            basis = a_l if spec.force_prefix > 0 else (a_l_full or a_l)
            if basis is None:
                raise SystemExit(f"{args.method} needs --a_l_json")
        elif args.plan_in:
            basis = None
        plan = _plan_for_method(args.method, args, num_layers, basis)
        if spec.selection == "static":
            if not args.static_selection_json:
                raise SystemExit("static_attention needs --static_selection_json")
            matrix = _matrix_module()
            static_positions = matrix._load_static_selection(
                args.static_selection_json,
                num_layers,
                expected_force_prefix=spec.force_prefix,
                expected_total_budget=spec.total_budget,
                expected_plan_fingerprint=matrix._plan_fingerprint(plan),
            )
        options = _options_for_method(
            args.method, plan, args, num_layers, static_positions
        )
        matrix = _matrix_module()
        metadata = matrix._metadata_for_spec(
            spec,
            plan,
            SimpleNamespace(
                prefill_length=args.max_length,
                residual_length=args.residual_length,
                num_kv_heads=args.num_kv_heads,
                head_dim=args.head_dim,
                dtype_bytes=2,
            ),
            num_layers,
        )
        from kivi_sink.prototype import enable_fake_quant

        args.prefix_entry = (
            prefix_entry
            if prefix_entry is not None and spec.force_prefix == prefix_entry.fp
            else None
        )
        validate_entry_against_options(options, args.prefix_entry)
        enable_fake_quant(model, options)
        _log(
            f"patched fake-quant protection: budget={spec.total_budget}, "
            f"selection={spec.selection}, prefill_chunk={args.prefill_chunk}"
        )
    else:
        _log(f"reference row {args.method}: upstream path, no protection patch")

    run_name = _run_name(args, effective_bits)
    pred_dir = Path(args.output_root) / run_name
    pred_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "model_name_or_path": args.model_name_or_path,
        "model_source": args.model_source,
        "method": args.method,
        "prefix_key": (
            args.prefix_entry.key
            if getattr(args, "prefix_entry", None) is not None
            else None
        ),
        "k_bits": 16 if args.method == "fp16" else args.k_bits,
        "v_bits": 16 if args.method == "fp16" else args.v_bits,
        "group_size": args.group_size,
        "residual_length": args.residual_length,
        "max_length": args.max_length,
        "prefill_chunk": args.prefill_chunk,
        "query_fraction": args.query_fraction,
        "dual_pool": getattr(args, "dual_pool", False),
        "seed": args.seed,
        "plan": plan.to_dict() if plan is not None else None,
        "metadata": metadata,
        "tasks": tasks,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if getattr(args, "decode_kernel", None) is not None:
        meta["decode_kernel"] = args.decode_kernel

    from utils.resume import load_or_write_meta, read_valid_jsonl_count

    meta_path = pred_dir / "run_meta.json"
    try:
        load_or_write_meta(str(meta_path), meta, resume=args.resume)
    except ValueError as exc:
        raise SystemExit(f"[resume] {exc}") from exc

    prefix_stats = None

    def _prefix_hook(model, input_ids, _entry=args.prefix_entry):
        nonlocal prefix_stats
        if _entry is not None:
            prefix_stats = merge_prefix_stats(
                prefix_stats,
                apply_prefix_to_model(model, _entry, input_ids),
            )

    longbench.seed_everything(args.seed)
    results = {}
    for task in tasks:
        data = load_long_bench_task(
            task,
            split="test",
            data_source=args.data_source or args.model_source,
            data_dir=args.data_dir,
            cache_dir=args.cache_dir,
        )
        if args.max_samples is not None:
            data = data.select(range(min(args.max_samples, len(data))))
        out_path = pred_dir / f"{task}.jsonl"
        done = 0
        if args.resume:
            done = read_valid_jsonl_count(str(out_path), expected_total=len(data))
            if done >= len(data):
                _log(f"skip completed {task}: {done}/{len(data)}")
                results[task] = {"path": str(out_path), "samples": done, "skipped": True}
                continue
        _log(f"predicting {task}: {len(data)} samples (start={done})")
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
        results[task] = {"path": str(out_path), "samples": len(data), "skipped": False}

    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_name": run_name,
        "pred_dir": str(pred_dir),
        "eval_command": f"python eval_long_bench.py --model {run_name}",
        "method": args.method,
        "prefix": (
            {"key": prefix_entry.key, "stats": prefix_stats}
            if prefix_entry is not None
            else None
        ),
        "meta": meta,
        "tasks": results,
    }
    json_out = Path(args.json_out) if args.json_out else pred_dir / "m3_run.json"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _log(f"wrote {json_out}")
    _log(f"score with: python eval_long_bench.py --model {run_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
