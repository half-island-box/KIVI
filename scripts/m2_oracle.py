#!/usr/bin/env python3
# coding=utf-8
"""M2 oracle runner: fake-quant KIVI protection under a fixed FP budget.

This is the M2 go/no-go experiment from
``docs/kv_cache_sink_protection_roadmap.md``.  It loads a normal KIVI model,
patches every attention layer with the fake-quant prototype
(:mod:`kivi_sink.prototype`), and measures the decode-based WikiText
continuation loss for several layer budgets and token-selection rules.  No CUDA
kernel is modified: the prototype only changes the numbers, so the run answers
"is protection worth building?" rather than "how much memory does it save?".

Typical first run::

    python scripts/m2_oracle.py \
        --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
        --device 0 --k_bits 2 --v_bits 2 \
        --prefill_length 512 --decode_length 512 --windows 4 \
        --total_budget 256 --force_prefix 2 \
        --configs baseline,uniform,attention \
        --json_out results/sink/m2/llama31_oracle.json

The baseline is un-protected KIVI (same 2-bit cache).  Positive deltas are PPL
recovered by protection; compare them against the ``all_prefill`` ceiling.
Calibration for ``A_l`` / ``E_l`` defaults to LongBench ``narrativeqa`` (kept
out of the evaluation task lists); pass ``--calibration-jsonl`` for a local
held-out set, or ``--a_l_json`` / ``--e_l_json`` to reuse an earlier artifact.

Use ``--plans-only`` to build and inspect the per-layer plans without loading a
model (requires ``--a_l_json``/``--e_l_json`` or ``--num_layers``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_CONFIGS = (
    "baseline,uniform,random,reverse,attention,quant_error,combined"
)
CONFIG_NAMES = (
    "baseline",
    "uniform",
    "random",
    "reverse",
    "attention",
    "quant_error",
    "combined",
    "all_prefill",
)
SELECTION_MODES = (
    "attention",
    "oracle",
    "key_norm",
    "sampled_query",
    "random",
    "first",
)
PLAN_CONFIGS = tuple(name for name in CONFIG_NAMES if name not in ("baseline", "all_prefill"))


def _log(message: str) -> None:
    print(f"[m2] {message}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure fake-quant KIVI protection under a fixed FP budget (M2)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--cache_dir", default=None)

    from utils.modelscope_hub import add_model_source_argument
    from utils.device_utils import add_device_argument

    add_model_source_argument(parser)
    add_device_argument(parser)

    parser.add_argument("--k_bits", type=int, default=2, choices=(2, 4, 8))
    parser.add_argument("--v_bits", type=int, default=2, choices=(2, 4, 8))
    parser.add_argument("--group_size", type=int, default=32)
    parser.add_argument("--residual_length", type=int, default=128)

    parser.add_argument("--prefill_length", type=int, default=512)
    parser.add_argument("--decode_length", type=int, default=2048)
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)

    parser.add_argument("--data_file", default=None)
    parser.add_argument("--dataset", default="modelscope/wikitext")
    parser.add_argument("--subset", default="wikitext-2-raw-v1")
    parser.add_argument("--split", default="test")

    parser.add_argument("--total_budget", type=int, default=256,
                        help="dynamic protected slots across all layers (excluding force_prefix)")
    parser.add_argument("--eta", type=float, default=0.1)
    parser.add_argument("--lambda_", "--lambda", dest="lambda_", type=float, default=0.5)
    parser.add_argument("--p_max", type=int, default=None)
    parser.add_argument("--force_prefix", type=int, default=2)
    parser.add_argument("--score_mode", choices=("full", "residual"), default="residual")
    parser.add_argument("--top_m", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--query_fraction", type=float, default=0.25,
                        help="fraction of the last prefill queries used for token scores")
    parser.add_argument("--selection", choices=(
        "attention", "oracle", "key_norm", "sampled_query", "random", "first",
        "fixed_window"
    ), default="attention")
    parser.add_argument("--proxy_num_queries", type=int, default=16,
                        help="sampled_query proxy: number of sampled query rows")
    parser.add_argument("--proxy_query_mode", default="stratified",
                        choices=("stratified", "last", "random"),
                        help="sampled_query proxy: query sampling rule")
    parser.add_argument("--proxy_query_seed", type=int, default=0)
    parser.add_argument("--proxy_chunk_size", type=int, default=0,
                        help="sampled_query proxy: key-axis chunk size (0 off)")
    parser.add_argument("--selection_offset", type=int, default=2,
                        help="absolute start position for --selection fixed_window")
    parser.add_argument("--residual_side", choices=("v", "k", "none"),
                        default="v",
                        help="M4.5 residual-aware selection bound; 'none' "
                        "restores the pre-M4.5 [fp, T) interval")
    parser.add_argument("--prefix_registry", default=None,
                        help="M4.5 prefix registry JSON; validates the leading "
                        "token ids per batch and degrades fp to 0 on mismatch")
    parser.add_argument("--prefix_key", default=None,
                        help="Registry key override; default is the identity "
                        "stored in --a_l_json (prefix_detection.registry_identity)")
    parser.add_argument("--no_normalize_components", action="store_true",
                        help="use raw A_l/E_l in the combined score")

    parser.add_argument("--calibration_jsonl", default=None)
    parser.add_argument("--longbench_task", default="narrativeqa")
    parser.add_argument("--calibration_samples", type=int, default=4)
    parser.add_argument("--calibration_max_length", type=int, default=512)
    parser.add_argument("--text_field", default=None)
    parser.add_argument("--chat_template", default="auto", choices=("auto", "none", "always"))
    parser.add_argument("--data_source", default="modelscope", choices=("modelscope", "hf"))
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--allow_eval_task", action="store_true")
    parser.add_argument("--skip_calibration", action="store_true")

    parser.add_argument("--a_l_json", default=None,
                        help="artifact with a_l or M1 layers[].exact_A[_resid]_mean")
    parser.add_argument("--e_l_json", default=None,
                        help="artifact with e_l or layers[].e_l")
    parser.add_argument("--calibration_out", default=None,
                        help="optional JSON path for the measured A_l/E_l")

    parser.add_argument("--configs", default=DEFAULT_CONFIGS,
                        help=f"comma separated subset of: {', '.join(CONFIG_NAMES)}")
    parser.add_argument("--plan_in", default=None,
                        help="evaluate this budget plan only (JSON)")
    parser.add_argument("--plan_out", default=None,
                        help="write the generated plans to a JSON directory/prefix")
    parser.add_argument("--json_out", default=None)
    parser.add_argument("--plans_only", action="store_true")
    parser.add_argument("--measure_only", action="store_true",
                        help="measure A_l/E_l, write --calibration_out, and exit")
    parser.add_argument("--num_layers", type=int, default=None,
                        help="required with --plans_only when no score vector is given")
    return parser


def _load_vector(path: str, kind: str, force_prefix: int, score_mode: str):
    payload = json.loads(Path(os.path.expanduser(path)).read_text(encoding="utf-8"))
    if kind in payload and isinstance(payload[kind], (list, tuple)):
        return [float(value) for value in payload[kind]]
    layers = payload.get("layers")
    if not isinstance(layers, list) or not layers:
        raise SystemExit(f"{path}: no {kind!r} list and no layers[] array")
    if kind == "a_l":
        if score_mode == "residual" and force_prefix > 0:
            candidates = ("exact_A_resid_mean", "exact_A_mean", "proxy_A_resid_mean", "proxy_A_mean")
        else:
            candidates = ("exact_A_mean", "proxy_A_mean")
    else:
        candidates = ("e_l", "E_l", "exact_e_l", "quant_error")
    for key in candidates:
        values = [entry.get(key) for entry in layers]
        if all(value is not None for value in values):
            return [float(value) for value in values]
    raise SystemExit(
        f"{path}: none of {candidates} present in every layers[] entry"
    )


def _parse_configs(spec: str):
    names = []
    for piece in spec.split(","):
        name = piece.strip()
        if not name:
            continue
        if name in SELECTION_MODES and name not in CONFIG_NAMES:
            raise SystemExit(
                f"{name!r} is a token-selection mode, not a layer budget; "
                f"use --selection {name} (configs are {CONFIG_NAMES})"
            )
        if name not in CONFIG_NAMES:
            raise SystemExit(f"unknown config {name!r}; choose from {CONFIG_NAMES}")
        names.append(name)
    if not names:
        raise SystemExit("--configs selected nothing")
    return names


def _calibration_texts(args, tokenizer):
    from kivi_sink.bench.calibration import _maybe_chat_template, load_calibration_records

    cal_args = argparse.Namespace(
        calibration_jsonl=args.calibration_jsonl,
        longbench_task=None if args.calibration_jsonl else args.longbench_task,
        samples=args.calibration_samples,
        text_field=args.text_field,
        allow_eval_task=args.allow_eval_task,
        data_source=args.data_source,
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        model=args.model_name_or_path,
    )
    records = load_calibration_records(cal_args)
    return [
        _maybe_chat_template(
            record["text"], tokenizer, args.model_name_or_path, args.chat_template
        )
        for record in records
    ]


def _build_plans(args, num_layers, a_l, e_l, names):
    from kivi_sink.allocation import build_plan

    calibration_set = (
        args.calibration_jsonl
        or args.longbench_task
        or ("corpus" if args.skip_calibration else "unmeasured")
    )
    plans = {}
    for name in names:
        if name in ("baseline", "all_prefill"):
            continue
        if name in ("attention", "reverse", "combined") and a_l is None:
            raise SystemExit(
                f"config {name!r} needs A_l: pass --a_l_json or enable calibration"
            )
        if name in ("quant_error", "combined") and e_l is None:
            raise SystemExit(
                f"config {name!r} needs E_l: pass --e_l_json or enable calibration"
            )
        plans[name] = build_plan(
            model=args.model_name_or_path,
            calibration_set=calibration_set,
            metric=name,
            total_budget=args.total_budget,
            num_layers=num_layers,
            a_l=a_l,
            e_l=e_l,
            lambda_=args.lambda_,
            force_prefix=args.force_prefix,
            R=args.residual_length,
            score_mode=args.score_mode,
            seed=args.seed,
            p_max=args.p_max,
            normalize_components=not args.no_normalize_components,
        )
    return plans


def _plan_to_dict(plan) -> dict:
    return plan.to_dict() if plan is not None else None


def _write_plan_dir(prefix: str, plans) -> None:
    from kivi_sink.config import save_plan

    for name, plan in plans.items():
        if plan is None:
            continue
        path = Path(f"{prefix}_{name}.json")
        save_plan(plan, path)
        _log(f"wrote plan {path}")


def _resolve_device(args):
    import torch
    from utils.device_utils import resolve_device

    device = resolve_device(args.device)
    if device.type == "cuda" and device.index is not None:
        return torch.device(f"cuda:{device.index}")
    return device


def _load_model_and_tokenizer(args, device):
    import torch
    from utils.modelscope_hub import resolve_model_path
    from utils.tokenizer_utils import load_llama_tokenizer

    import ppl_eval

    model_path = resolve_model_path(
        args.model_name_or_path,
        model_source=args.model_source,
        cache_dir=args.cache_dir,
    )
    tokenizer = load_llama_tokenizer(model_path, args.model_name_or_path)
    load_args = argparse.Namespace(**vars(args))
    load_args.protect_prefix = 0
    model = ppl_eval.load_model(load_args, model_path, device)
    model.eval()
    return model, tokenizer


def _segments(args, tokenizer):
    import ppl_eval

    text = ppl_eval.load_corpus(args)
    ids = ppl_eval.tokenize_corpus(tokenizer, text)
    span = args.prefill_length + args.decode_length
    starts = ppl_eval.window_starts(len(ids), span, args.windows)
    if not starts:
        raise SystemExit(
            f"corpus has {len(ids)} tokens, fewer than one {span}-token window"
        )
    return [ids[start:start + span] for start in starts]


def _run_ppl(model, segments, args, device):
    import torch

    import ppl_eval
    from kivi_sink.prefix_runtime import apply_prefix_to_model, merge_prefix_stats

    total_nll = 0.0
    tokens = 0
    prefix_stats = None
    prefix_entry = getattr(args, "prefix_entry", None)
    started = time.perf_counter()
    with torch.no_grad():
        for index in range(0, len(segments), args.batch_size):
            batch = segments[index:index + args.batch_size]
            input_ids = torch.tensor(batch, dtype=torch.long, device=device)
            if prefix_entry is not None:
                prefix_stats = merge_prefix_stats(
                    prefix_stats,
                    apply_prefix_to_model(model, prefix_entry, input_ids),
                )
            total_nll += ppl_eval.segment_nll(
                model, input_ids, args.prefill_length, args.decode_length
            )
            tokens += input_ids.shape[0] * args.decode_length
    seconds = time.perf_counter() - started
    mean_nll = total_nll / max(tokens, 1)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    record = {
        "ppl": math.exp(mean_nll),
        "seconds": seconds,
        "tokens": tokens,
    }
    if prefix_stats is not None:
        record["prefix"] = prefix_stats
    return record


def _options_for(plan, args, num_layers):
    from kivi_sink.prototype import LayerOptions

    if plan is None:
        return [LayerOptions(budget=0) for _ in range(num_layers)]
    options = []
    for layer, dynamic in enumerate(plan.P):
        options.append(
            LayerOptions(
                budget=plan.force_prefix + int(dynamic),
                force_prefix=plan.force_prefix,
                mode=args.selection,
                query_fraction=args.query_fraction,
                seed=args.seed + layer,
                offset=args.selection_offset,
                residual_side=getattr(args, "residual_side", "v"),
                proxy_num_queries=int(getattr(args, "proxy_num_queries", 16)),
                proxy_query_mode=str(
                    getattr(args, "proxy_query_mode", "stratified")
                ),
                proxy_query_seed=int(
                    getattr(args, "proxy_query_seed", 0)
                ),
                proxy_chunk_size=int(
                    getattr(args, "proxy_chunk_size", 0)
                ),
            )
        )
        if options[-1].budget > args.prefill_length:
            raise SystemExit(
                f"layer {layer} budget {options[-1].budget} exceeds "
                f"--prefill_length {args.prefill_length}; lower --total_budget"
            )
        if (
            args.selection == "fixed_window"
            and args.selection_offset + int(dynamic) > args.prefill_length
        ):
            raise SystemExit(
                f"layer {layer} fixed_window [{args.selection_offset}, "
                f"{args.selection_offset + int(dynamic)}) exceeds "
                f"--prefill_length {args.prefill_length}"
            )
    return options


def _all_prefill_options(args, num_layers):
    from kivi_sink.prototype import LayerOptions

    return [
        LayerOptions(
            budget=args.prefill_length,
            force_prefix=0,
            mode="first",
            query_fraction=args.query_fraction,
            seed=args.seed + layer,
            residual_side=getattr(args, "residual_side", "v"),
        )
        for layer in range(num_layers)
    ]


def _peak_memory(device):
    import torch

    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / 1024 ** 3


def _print_table(results):
    baseline = results.get("baseline", {}).get("ppl")
    print()
    print("config          | ppl      | delta vs baseline | seconds")
    for name, record in results.items():
        delta = (
            baseline - record["ppl"]
            if baseline is not None and record.get("ppl") is not None
            else None
        )
        delta_text = f"{delta:+.4f}" if delta is not None else "    -"
        print(
            f"{name:<15} | {record['ppl']:8.4f} | {delta_text:>17} | "
            f"{record.get('seconds', 0):7.0f}"
        )


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    names = _parse_configs(args.configs)
    if args.plans_only and args.plan_in:
        raise SystemExit("--plans_only and --plan_in are mutually exclusive")
    if args.plans_only and args.measure_only:
        raise SystemExit("--plans_only and --measure_only are mutually exclusive")
    if args.calibration_samples < 1:
        parser.error("--calibration_samples must be >= 1")
    if args.query_fraction <= 0 or args.query_fraction > 1:
        parser.error("--query_fraction must be in (0, 1]")

    a_l = _load_vector(args.a_l_json, "a_l", args.force_prefix, args.score_mode) if args.a_l_json else None
    e_l = _load_vector(args.e_l_json, "e_l", args.force_prefix, args.score_mode) if args.e_l_json else None

    num_layers = args.num_layers
    if num_layers is None:
        for vector in (a_l, e_l):
            if vector is not None:
                num_layers = len(vector)
                break
    if num_layers is None and not args.plans_only:
        num_layers = None  # resolved after model load

    calibration_meta = None
    plan_in = None
    if args.plan_in:
        from kivi_sink.config import load_plan

        plan_in = load_plan(args.plan_in)
        num_layers = len(plan_in.P)
        names = ["plan_in"]

    needs_a = any(
        name in ("attention", "reverse", "combined") for name in names
    )
    needs_e = any(name in ("quant_error", "combined") for name in names)
    if plan_in is not None:
        needs_a = needs_e = False
    if args.measure_only:
        if not args.calibration_out:
            parser.error("--measure_only requires --calibration_out")
        needs_a = needs_e = True

    model = tokenizer = device = None
    segments = None
    if not args.plans_only:
        device = _resolve_device(args)
        model, tokenizer = _load_model_and_tokenizer(args, device)
        num_layers = len(model.model.layers)
        need_calibration = (needs_a and a_l is None) or (needs_e and e_l is None)
        if args.measure_only:
            need_calibration = True
        if need_calibration:
            if args.skip_calibration:
                warnings.warn(
                    "calibration skipped but a selected config needs the "
                    "missing score vector; pass --a_l_json/--e_l_json",
                    stacklevel=2,
                )
            else:
                from kivi_sink.bench.measure import measure_layer_statistics

                texts = _calibration_texts(args, tokenizer)
                calibration_meta = measure_layer_statistics(
                    model,
                    tokenizer,
                    texts,
                    max_length=args.calibration_max_length,
                    top_m=args.top_m,
                    force_prefix=args.force_prefix,
                    score_mode=args.score_mode,
                    collect_errors=needs_e,
                    query_fraction=args.query_fraction,
                )
                if needs_a and a_l is None:
                    a_l = calibration_meta["a_l"]
                if needs_e and e_l is None:
                    e_l = calibration_meta.get("e_l")
                parts = [f"calibration: {calibration_meta['samples']} samples"]
                if a_l is not None:
                    parts.append(f"A_l range={max(a_l) - min(a_l):.4f}")
                if e_l is not None:
                    parts.append(f"E_l range={max(e_l) - min(e_l):.6f}")
                _log(", ".join(parts))
                if args.calibration_out:
                    _write_json(
                        {
                            "a_l": a_l,
                            "e_l": e_l,
                            **calibration_meta,
                        },
                        args.calibration_out,
                    )
        if args.measure_only:
            if calibration_meta is None:
                raise SystemExit(
                    "--measure_only cannot run with --skip_calibration"
                )
            _log("measured A_l/E_l; no PPL evaluation requested")
            return 0
        segments = _segments(args, tokenizer)

    if num_layers is None:
        raise SystemExit(
            "--num_layers is required with --plans_only when no score vector is given"
        )

    if plan_in is not None:
        plans = {"plan_in": plan_in}
    else:
        plans = _build_plans(args, num_layers, a_l, e_l, names)
    if args.plan_out:
        _write_plan_dir(args.plan_out, plans)

    from kivi_sink.prefix_runtime import resolve_prefix_entry_from_args

    prefix_entry = resolve_prefix_entry_from_args(args)
    args.prefix_entry = prefix_entry

    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model_name_or_path,
        "device": str(device) if device is not None else None,
        "k_bits": args.k_bits,
        "v_bits": args.v_bits,
        "group_size": args.group_size,
        "residual_length": args.residual_length,
        "prefill_length": args.prefill_length,
        "decode_length": args.decode_length,
        "windows": args.windows,
        "selection": args.selection,
        "selection_offset": args.selection_offset,
        "query_fraction": args.query_fraction,
        "force_prefix": args.force_prefix,
        "score_mode": args.score_mode,
        "total_budget": args.total_budget,
        "eta": args.eta,
        "lambda": args.lambda_,
        "p_max": args.p_max,
        "num_layers": num_layers,
        "a_l": a_l,
        "e_l": e_l,
        "calibration": calibration_meta,
        "prefix": (
            {"key": prefix_entry.key, **prefix_entry.to_dict()}
            if prefix_entry is not None
            else None
        ),
        "plans": {name: _plan_to_dict(plan) for name, plan in plans.items()},
        "results": {},
    }

    if args.plans_only:
        if args.json_out:
            _write_json(payload, args.json_out)
        _log(f"built {len(plans)} plan(s); no model loaded")
        return 0

    from kivi_sink.prototype import (
        LayerOptions,
        disable_fake_quant,
        enable_fake_quant,
    )

    results = {}
    try:
        for name in names:
            if name == "baseline":
                options = [LayerOptions(budget=0) for _ in range(num_layers)]
            elif name == "all_prefill":
                options = _all_prefill_options(args, num_layers)
            elif plan_in is not None:
                options = _options_for(plan_in, args, num_layers)
            else:
                options = _options_for(plans[name], args, num_layers)
            from kivi_sink.prefix_runtime import validate_entry_against_options

            active_prefix = prefix_entry
            if active_prefix is not None:
                base_fps = {
                    int(option.force_prefix)
                    for option in options
                    if int(option.budget) > 0
                }
                if base_fps != {active_prefix.fp}:
                    active_prefix = None
            args.prefix_entry = active_prefix
            validate_entry_against_options(options, active_prefix)
            enable_fake_quant(model, options)
            _log(f"running {name} ...")
            record = _run_ppl(model, segments, args, device)
            results[name] = record
            _log(
                f"{name}: ppl={record['ppl']:.4f} "
                f"in {record['seconds']:.0f}s"
            )
            payload["results"] = results
            payload["peak_mem_gb"] = _peak_memory(device)
            if args.json_out:
                _write_json(payload, args.json_out)
    finally:
        try:
            disable_fake_quant(model)
        except Exception:
            pass

    payload["results"] = results
    baseline = results.get("baseline", {}).get("ppl")
    for name, record in results.items():
        record["delta_vs_baseline"] = (
            baseline - record["ppl"] if baseline is not None else None
        )
    payload["peak_mem_gb"] = _peak_memory(device)
    if args.json_out:
        _write_json(payload, args.json_out)
    _print_table(results)
    return 0


def _write_json(payload, path: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _log(f"wrote {path}")


if __name__ == "__main__":
    raise SystemExit(main())
