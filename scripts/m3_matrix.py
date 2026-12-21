#!/usr/bin/env python3
# coding=utf-8
"""M3 main-matrix PPL runner (fake-quant protection).

Runs the frozen M3 matrix from :mod:`kivi_sink.bench.m3` under one model / one KIVI
configuration and one decode-based WikiText-2 measurement contract (512-token
prefill + 2048 decode steps, 8 windows).  The numbers are therefore directly
comparable with M0/M2's ``7.4027`` KIVI-2bit baseline.

What it adds over ``scripts/m2_oracle.py``:

- the matrix is a registry (``kivi_sink.bench.m3.M3_MATRIX``), not a hand-written
  ``--configs`` list, so PPL / LongBench / NIAH runners agree on every row;
- ``full_random`` runs three seeds and reports mean / sample std; deterministic
  rows run once and report ``std=None``;
- every row carries a theoretical FP-byte and selection-index overhead;
- the static-top-k ablation (``static_attention``) freezes attention-selected
  positions on a calibration prefill and reuses them at evaluation time.

Examples
--------
CPU plan check (no model)::

    python scripts/m3_matrix.py --plans_only --num_layers 32 \
        --a_l_json results/sink/calibration/llama31_both_prefix2.json \
        --out_dir results/sink/m3/plans_only

GPU main matrix (nohup survives ssh disconnect)::

    nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
        python scripts/m3_matrix.py \
        --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
        --device 0 --k_bits 2 --v_bits 2 \
        --a_l_json results/sink/calibration/llama31_both_prefix2.json \
        --fp16_json results/sink/ppl/llama31_fp16.json \
        --freeze_static_out results/sink/m3/plans/static_selection.json \
        --out_dir results/sink/m3 \
        > logs/m3_matrix.log 2>&1 &
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kivi_sink.bench.m3 import (  # noqa: E402
    M3_MATRIX,
    MethodSpec,
    aggregate_seed_records,
    budget_metadata,
    get_method,
    render_markdown_table,
    summary_row,
    write_runs_jsonl,
    write_summary_csv,
    write_summary_markdown,
)


def _log(message: str) -> None:
    print(f"[m3] {message}", flush=True)


_M2_MODULE = None


def _load_m2():
    """Reuse the tested M2 model / corpus / PPL helpers by path."""
    global _M2_MODULE
    if _M2_MODULE is not None:
        return _M2_MODULE
    path = REPO_ROOT / "scripts" / "m2_oracle.py"
    spec = importlib.util.spec_from_file_location("m2_oracle_for_m3", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _M2_MODULE = module
    return module


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the frozen M3 PPL main matrix (fake-quant protection).",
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

    parser.add_argument("--methods", default="all",
                        help="comma separated matrix keys, or 'all' / 'main'")
    parser.add_argument("--eta", type=float, default=0.1)
    parser.add_argument("--lambda_", "--lambda", dest="lambda_", type=float, default=0.5)
    parser.add_argument("--score_mode", choices=("full", "residual"), default="residual")
    parser.add_argument("--query_fraction", type=float, default=0.25)
    parser.add_argument(
        "--residual_side",
        choices=("v", "k", "none"),
        default="v",
        help="M4.5 residual-aware selection bound; 'none' restores [fp, T)",
    )
    parser.add_argument(
        "--prefix_registry",
        default=None,
        help="M4.5 prefix registry; applied to rows whose force_prefix matches "
        "the entry fp (other rows keep their manual prefix)",
    )
    parser.add_argument("--prefix_key", default=None)
    parser.add_argument("--top_m", type=int, default=4,
                        help="top-M tokens used by the A_l calibration")
    parser.add_argument("--prefill_chunk", type=int, default=0,
                        help="chunk the eager prefill over queries (0 = off; \n"
                             "use 256-512 for 4k LongBench/NIAH runs)")
    parser.add_argument("--dual_pool", action="store_true",
                        help="use the M5 logical dual-pool cache + segmented attention")
    parser.add_argument("--decode_kernel", default=None,
                        choices=("torch", "triton"),
                        help="M6 fused segmented decode kernel (requires --dual_pool)")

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
    parser.add_argument("--a_l_json", default=None)
    parser.add_argument("--e_l_json", default=None)
    parser.add_argument("--calibration_out", default=None)

    parser.add_argument("--static_selection_json", default=None,
                        help="frozen positions for the static_attention row")
    parser.add_argument("--freeze_static_out", default=None,
                        help="write attention-selected calibration positions here")
    parser.add_argument("--static_calibration_samples", type=int, default=1,
                        help="calibration prefills used to freeze static positions")

    parser.add_argument("--fp16_json", default=None,
                        help="ppl_eval.py JSON used for the Δ vs FP16 column")
    parser.add_argument("--kivi_json", default=None,
                        help="reference KIVI baseline JSON if kivi_default is skipped")

    parser.add_argument("--out_dir", default="results/sink/m3")
    parser.add_argument("--json_out", default=None)
    parser.add_argument("--resume", action="store_true",
                        help="skip (method, seed) pairs already in runs/runs.jsonl")
    parser.add_argument("--num_layers", type=int, default=None)
    parser.add_argument("--num_kv_heads", type=int, default=8,
                        help="metadata only; overridden by the loaded model config")
    parser.add_argument("--head_dim", type=int, default=128,
                        help="metadata only; overridden by the loaded model config")
    parser.add_argument("--dtype_bytes", type=int, default=2)
    parser.add_argument("--plans_only", action="store_true",
                        help="build plans + metadata without loading a model")
    return parser


# ---------------------------------------------------------------------------
# method selection / plan construction
# ---------------------------------------------------------------------------


def _parse_methods(spec: str) -> List[MethodSpec]:
    text = (spec or "all").strip()
    if text == "all":
        return list(M3_MATRIX)
    if text == "main":
        return [item for item in M3_MATRIX if item.main]
    selected = []
    seen = set()
    for piece in text.split(","):
        key = piece.strip()
        if not key:
            continue
        spec = get_method(key)
        if spec.key not in seen:
            selected.append(spec)
            seen.add(spec.key)
    if not selected:
        raise SystemExit("--methods selected nothing")
    return selected


def _calibration_set_name(args) -> str:
    return args.calibration_jsonl or args.longbench_task or "provided"


def _build_plan_for_spec(
    spec: MethodSpec,
    args,
    num_layers: int,
    a_l: Optional[Sequence[float]],
    e_l: Optional[Sequence[float]],
):
    if spec.special is not None or spec.allocation is None:
        return None
    from kivi_sink.allocation import build_plan

    return build_plan(
        model=args.model_name_or_path,
        calibration_set=_calibration_set_name(args),
        metric=spec.allocation,
        total_budget=spec.total_budget,
        num_layers=num_layers,
        a_l=a_l,
        e_l=e_l,
        lambda_=args.lambda_,
        force_prefix=spec.force_prefix,
        R=args.residual_length,
        score_mode=args.score_mode,
        seed=0,
        p_max=None,
        normalize_components=True,
    )


def _options_for_spec(
    spec: MethodSpec,
    plan,
    args,
    num_layers: int,
    seed: int,
    static_positions: Optional[Sequence[Sequence[int]]] = None,
):
    from kivi_sink.prototype import LayerOptions

    dual_pool = bool(getattr(args, "dual_pool", False))
    decode_kernel = getattr(args, "decode_kernel", None)
    if spec.special == "kivi_default":
        return [
            LayerOptions(
                budget=0, dual_pool=dual_pool, decode_kernel=decode_kernel
            )
            for _ in range(num_layers)
        ]
    if spec.special == "all_prefill":
        return [
            LayerOptions(
                budget=args.prefill_length,
                force_prefix=0,
                mode="first",
                query_fraction=args.query_fraction,
                seed=seed + layer,
                prefill_chunk=args.prefill_chunk,
                dual_pool=dual_pool,
                decode_kernel=decode_kernel,
                residual_side="none",
            )
            for layer in range(num_layers)
        ]
    if plan is None:
        if spec.total_budget != 0:
            raise ValueError(
                f"{spec.key} has no plan but total_budget={spec.total_budget}"
            )
        # prefix-only: no dynamic slots, just the forced prefix in every layer.
        return [
            LayerOptions(
                budget=spec.force_prefix,
                force_prefix=spec.force_prefix,
                mode="first",
                query_fraction=args.query_fraction,
                seed=seed + layer,
                prefill_chunk=args.prefill_chunk,
                dual_pool=dual_pool,
                decode_kernel=decode_kernel,
                residual_side="none",
            )
            for layer in range(num_layers)
        ]

    options = []
    for layer, dynamic in enumerate(plan.P):
        budget = spec.force_prefix + int(dynamic)
        positions = None
        if spec.selection == "static":
            if static_positions is None:
                raise SystemExit(
                    "static_attention needs --static_selection_json "
                    "(or --freeze_static_out on a run that also freezes it)"
                )
            positions = static_positions[layer]
        option = LayerOptions(
            budget=budget,
            force_prefix=spec.force_prefix,
            mode=spec.selection,
            query_fraction=args.query_fraction,
            seed=seed + layer,
            offset=spec.selection_offset,
            static_positions=positions,
            prefill_chunk=args.prefill_chunk,
            dual_pool=dual_pool,
            decode_kernel=decode_kernel,
            residual_side=getattr(args, "residual_side", "v"),
            proxy_num_queries=int(getattr(args, "proxy_num_queries", 16)),
            proxy_query_mode=str(
                getattr(args, "proxy_query_mode", "stratified")
            ),
            proxy_query_seed=int(getattr(args, "proxy_query_seed", 0)),
            proxy_chunk_size=int(getattr(args, "proxy_chunk_size", 0)),
        )
        option.validate()
        if budget > args.prefill_length:
            raise SystemExit(
                f"{spec.key} layer {layer}: budget {budget} exceeds "
                f"--prefill_length {args.prefill_length}"
            )
        if (
            spec.selection == "fixed_window"
            and spec.selection_offset + int(dynamic) > args.prefill_length
        ):
            raise SystemExit(
                f"{spec.key} layer {layer}: fixed_window "
                f"[{spec.selection_offset}, {spec.selection_offset + int(dynamic)}) "
                f"exceeds --prefill_length {args.prefill_length}"
            )
        options.append(option)
    return options


def _protected_per_layer(
    spec: MethodSpec, plan, num_layers: int, prefill_length: int
) -> List[int]:
    if spec.special == "kivi_default":
        return [0] * num_layers
    if spec.special == "all_prefill":
        return [prefill_length] * num_layers
    if plan is None:
        return [spec.force_prefix] * num_layers
    return [spec.force_prefix + int(value) for value in plan.P]


def _metadata_for_spec(
    spec: MethodSpec, plan, args, num_layers: int
) -> Dict[str, object]:
    return budget_metadata(
        _protected_per_layer(spec, plan, num_layers, args.prefill_length),
        residual_length=args.residual_length,
        num_kv_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        dtype_bytes=args.dtype_bytes,
        index_bytes=4,
        store_indices=spec.stores_indices(),
        prefill_length=args.prefill_length,
    )


# ---------------------------------------------------------------------------
# static selection artifact
# ---------------------------------------------------------------------------


def _normalise_static_payload(payload, num_layers: int) -> List[List[int]]:
    layers = payload.get("layers")
    if not isinstance(layers, list) or len(layers) != num_layers:
        raise SystemExit(
            f"static selection has {len(layers) if isinstance(layers, list) else 'no'} "
            f"layers, expected {num_layers}"
        )
    result = []
    for index, entry in enumerate(layers):
        if isinstance(entry, dict):
            positions = entry.get("positions", entry.get("residual_positions"))
        else:
            positions = entry
        if positions is None:
            raise SystemExit(f"static selection layer {index} has no positions")
        result.append([int(value) for value in positions])
    return result


def _load_static_selection(
    path: str,
    num_layers: int,
    expected_force_prefix: Optional[int] = None,
    expected_total_budget: Optional[int] = None,
    expected_plan_fingerprint: Optional[str] = None,
) -> List[List[int]]:
    payload = json.loads(Path(os.path.expanduser(path)).read_text(encoding="utf-8"))
    recorded_plan = payload.get("plan_fingerprint")
    if (
        expected_plan_fingerprint is not None
        and recorded_plan is not None
        and recorded_plan != expected_plan_fingerprint
    ):
        raise SystemExit(
            f"{path}: frozen positions were selected under a different layer "
            "plan; re-freeze with --freeze_static_out"
        )
    if (
        expected_force_prefix is not None
        and payload.get("force_prefix") is not None
        and int(payload["force_prefix"]) != expected_force_prefix
    ):
        raise SystemExit(
            f"{path}: force_prefix={payload['force_prefix']} does not match the "
            f"M3 method ({expected_force_prefix})"
        )
    if (
        expected_total_budget is not None
        and payload.get("total_budget") is not None
        and int(payload["total_budget"]) != expected_total_budget
    ):
        raise SystemExit(
            f"{path}: total_budget={payload['total_budget']} does not match the "
            f"M3 method ({expected_total_budget})"
        )
    return _normalise_static_payload(payload, num_layers)


def _write_static_selection(path: str, payload: Dict[str, object]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _freeze_static_selection(
    model,
    tokenizer,
    args,
    device,
    num_layers: int,
    plan,
) -> Dict[str, object]:
    """Run a calibration prefill and store the attention-selected positions.

    The static ablation deliberately uses the same attention scores as the
    online method; only the *time* of selection changes.  Positions are frozen
    from the first ``--static_calibration_samples`` calibration prefills (a
    single sample by default); later evaluation sequences reuse them, dropping
    out-of-range positions and backfilling by position order.
    """
    import torch

    from kivi_sink.prototype import (
        LayerOptions,
        collect_last_stats,
        disable_fake_quant,
        enable_fake_quant,
    )

    texts = _calibration_texts(args, tokenizer)
    if not texts:
        raise SystemExit("no calibration texts available to freeze static selection")
    method = get_method("method")
    options = [
        LayerOptions(
            budget=method.force_prefix + int(plan.P[layer]),
            force_prefix=method.force_prefix,
            mode="attention",
            query_fraction=args.query_fraction,
            seed=layer,
            prefill_chunk=args.prefill_chunk,
            residual_side=getattr(args, "residual_side", "v"),
        )
        for layer in range(num_layers)
    ]
    frozen: List[List[int]] = [[] for _ in range(num_layers)]
    used = 0
    try:
        enable_fake_quant(model, options)
        with torch.no_grad():
            for text in texts[: max(1, args.static_calibration_samples)]:
                encoded = tokenizer(
                    text,
                    truncation=True,
                    max_length=args.calibration_max_length,
                    return_tensors="pt",
                )
                input_ids = encoded["input_ids"].to(device)
                attention_mask = encoded.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)
                model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
                stats = collect_last_stats(model)
                for layer in range(num_layers):
                    entry = stats.get(layer, {}).get("selection")
                    if entry is None:
                        continue
                    indices = entry.indices[0][entry.mask[0]].tolist()
                    frozen[layer].extend(
                        position
                        for position in indices
                        if position >= method.force_prefix
                    )
                used += 1
    finally:
        disable_fake_quant(model)
    # Deduplicate while preserving the first selection order, then sort.
    # With the main method now at fp=0, positions 0/1 are eligible; recording
    # how many layers select them is the evidence for the "selection rediscovers
    # the prefix" observation.
    prefix_hits = {
        "position_0_layers": sum(
            1 for positions in frozen if 0 in set(positions)
        ),
        "position_1_layers": sum(
            1 for positions in frozen if 1 in set(positions)
        ),
        "num_layers": num_layers,
    }
    _log(
        "static freeze prefix hits: "
        f"position 0 in {prefix_hits['position_0_layers']}/{num_layers} layers, "
        f"position 1 in {prefix_hits['position_1_layers']}/{num_layers} layers"
    )
    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model_name_or_path,
        "source": "attention selection on calibration prefill",
        "prefill_length": args.calibration_max_length,
        "force_prefix": method.force_prefix,
        "total_budget": method.total_budget,
        "plan_fingerprint": _plan_fingerprint(plan),
        "query_fraction": args.query_fraction,
        "samples": used,
        "prefix_hits": prefix_hits,
        "layers": [
            {"positions": sorted(set(frozen[layer]))} for layer in range(num_layers)
        ],
    }
    return payload


# ---------------------------------------------------------------------------
# references and run loop
# ---------------------------------------------------------------------------


def _read_ppl(path: Optional[str]) -> Optional[float]:
    if not path:
        return None
    payload = json.loads(Path(os.path.expanduser(path)).read_text(encoding="utf-8"))
    if "ppl" in payload and payload["ppl"] is not None:
        return float(payload["ppl"])
    results = payload.get("results") or {}
    for key in ("kivi_default", "baseline"):
        if key in results and results[key].get("ppl") is not None:
            return float(results[key]["ppl"])
    raise SystemExit(f"{path}: no ppl found")


def _calibration_texts(args, tokenizer):
    return _load_m2()._calibration_texts(args, tokenizer)


def _resolve_device(args):
    return _load_m2()._resolve_device(args)


def _load_model_and_tokenizer(args, device):
    return _load_m2()._load_model_and_tokenizer(args, device)


def _segments(args, tokenizer):
    return _load_m2()._segments(args, tokenizer)


def _run_ppl(model, segments, args, device):
    return _load_m2()._run_ppl(model, segments, args, device)


def _write_json(payload, path: str) -> None:
    _load_m2()._write_json(payload, path)


_MATCH_FIELDS = (
    "k_bits",
    "v_bits",
    "group_size",
    "residual_length",
    "prefill_length",
    "decode_length",
    "windows",
    "query_fraction",
    "score_mode",
    "prefill_chunk",
    "dual_pool",
    "decode_kernel",
    "a_l_json",
    "static_selection_json",
    "a_l_fingerprint",
    "a_l_full_fingerprint",
    "prefix_key",
)


def _value_fingerprint(values: Optional[Sequence[float]]) -> Optional[str]:
    """Short stable hash of a score vector (detects a different calibration)."""
    if values is None:
        return None
    text = ",".join(f"{float(value):.6f}" for value in values)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _plan_fingerprint(plan) -> Optional[str]:
    """Hash the per-layer P distribution (same total, different allocation)."""
    if plan is None:
        return None
    return _value_fingerprint([float(value) for value in plan.P])


def _record_matches(record: Dict[str, object], args) -> bool:
    """Only aggregate runs measured under this invocation's contract."""
    method = record.get("method")
    try:
        spec = get_method(method)
    except KeyError:
        return False
    # The matrix definition is part of the contract: after a framing change
    # (e.g. moving the main method to fp=0 / 320) old rows must not be reused.
    if record.get("allocation") != spec.allocation:
        return False
    if record.get("selection") != spec.selection:
        return False
    if record.get("force_prefix") != spec.force_prefix:
        return False
    if record.get("total_budget") != spec.total_budget:
        return False
    if record.get("selection_offset", spec.selection_offset) != spec.selection_offset:
        return False
    for field in _MATCH_FIELDS:
        if field == "dual_pool":
            # Records written before M5 have no field; treat them as dense.
            if bool(record.get(field, False)) != bool(getattr(args, field, False)):
                return False
            continue
        if field == "prefix_key":
            entry = getattr(args, "resolved_prefix_entry", None)
            expected = (
                entry.key
                if entry is not None and spec.force_prefix == entry.fp
                else None
            )
            if record.get(field) != expected:
                return False
            continue
        if record.get(field) != getattr(args, field, None):
            return False
    model = record.get("model")
    return model is None or model == args.model_name_or_path


def _read_run_records(path: Path, args) -> List[Dict[str, object]]:
    """Read runs.jsonl, keeping the latest record per (method, seed)."""
    if not path.exists():
        return []
    latest: Dict[tuple, Dict[str, object]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not _record_matches(record, args):
            continue
        key = (record.get("method"), record.get("seed"))
        if key[0] is None or key[1] is None:
            continue
        latest[key] = record
    return list(latest.values())


def _existing_runs(records: Sequence[Dict[str, object]]) -> set:
    return {(record["method"], int(record["seed"])) for record in records}


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.query_fraction <= 0 or args.query_fraction > 1:
        parser.error("--query_fraction must be in (0, 1]")
    if args.prefill_chunk < 0:
        parser.error("--prefill_chunk must be >= 0")
    methods = _parse_methods(args.methods)

    out_dir = Path(args.out_dir)
    plan_dir = out_dir / "plans"
    runs_path = out_dir / "runs" / "runs.jsonl"
    summary_dir = out_dir / "summaries"
    json_out = Path(args.json_out) if args.json_out else out_dir / "matrix.json"

    m2 = _load_m2()
    # The matrix mixes two prefix bases: rows with force_prefix>0 use the
    # residual A_l, rows with force_prefix=0 use the full A_l.  The M1
    # artifact carries both; a top-level "a_l" list is used for both.
    a_l_resid = None
    a_l_full = None
    if args.a_l_json:
        a_l_resid = m2._load_vector(args.a_l_json, "a_l", 2, args.score_mode)
        try:
            a_l_full = m2._load_vector(args.a_l_json, "a_l", 0, "full")
        except SystemExit:
            a_l_full = a_l_resid
            _log("warning: artifact has no full A_l; fp=0 rows reuse residual A_l")
    a_l = a_l_resid if a_l_resid is not None else a_l_full
    e_l = m2._load_vector(args.e_l_json, "e_l", 2, args.score_mode) if args.e_l_json else None

    num_layers = args.num_layers
    if num_layers is None:
        for vector in (a_l, e_l):
            if vector is not None:
                num_layers = len(vector)
                break

    needs_a = any(spec.allocation == "attention" for spec in methods)
    needs_e = any(spec.allocation in ("quant_error", "combined") for spec in methods)

    static_positions = None
    model = tokenizer = device = segments = None
    if not args.plans_only:
        device = _resolve_device(args)
        model, tokenizer = _load_model_and_tokenizer(args, device)
        num_layers = len(model.model.layers)
        config = model.config
        args.num_kv_heads = int(getattr(config, "num_key_value_heads", args.num_kv_heads))
        args.head_dim = int(config.hidden_size // config.num_attention_heads)

    if num_layers is None:
        raise SystemExit(
            "--num_layers is required with --plans_only when no score vector is given"
        )

    if args.plans_only and needs_a and a_l is None:
        raise SystemExit(
            "--plans_only with an attention-allocation row needs --a_l_json "
            "(or --num_layers plus calibration, which needs a model)"
        )

    if needs_a and a_l is None:
        if args.skip_calibration:
            raise SystemExit(
                "attention allocation needs A_l: pass --a_l_json or enable calibration"
            )
        from kivi_sink.bench.measure import measure_layer_statistics

        texts = _calibration_texts(args, tokenizer)
        calibration_meta = measure_layer_statistics(
            model,
            tokenizer,
            texts,
            max_length=args.calibration_max_length,
            top_m=args.top_m,
            force_prefix=2,
            score_mode=args.score_mode,
            collect_errors=needs_e,
            query_fraction=args.query_fraction,
        )
        a_l_resid = calibration_meta["a_l"]
        a_l_full = a_l_resid
        a_l = a_l_resid
        if needs_e and e_l is None:
            e_l = calibration_meta.get("e_l")
        _log(
            f"calibrated A_l on {calibration_meta['samples']} samples "
            "(fp=0 rows reuse the residual A_l if no full A_l was provided)"
        )
        if args.calibration_out:
            _write_json(
                {"a_l": a_l, "e_l": e_l, **calibration_meta}, args.calibration_out
            )

    args.a_l_fingerprint = _value_fingerprint(a_l_resid)
    args.a_l_full_fingerprint = _value_fingerprint(a_l_full)

    plans: Dict[str, object] = {}
    for spec in methods:
        basis = a_l_resid if spec.force_prefix > 0 else (a_l_full or a_l_resid)
        plan = _build_plan_for_spec(spec, args, num_layers, basis, e_l)
        plans[spec.key] = plan
        if plan is not None:
            from kivi_sink.config import save_plan

            plan_dir.mkdir(parents=True, exist_ok=True)
            save_plan(plan, plan_dir / f"{spec.key}.json")

    if args.plans_only:
        payload = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": args.model_name_or_path,
            "num_layers": num_layers,
            "a_l": a_l,
            "a_l_resid": a_l_resid,
            "a_l_full": a_l_full,
            "plans": {
                key: (plan.to_dict() if plan is not None else None)
                for key, plan in plans.items()
            },
            "metadata": {
                spec.key: _metadata_for_spec(spec, plans[spec.key], args, num_layers)
                for spec in methods
            },
        }
        _write_json(payload, str(json_out))
        built = sum(1 for plan in plans.values() if plan is not None)
        _log(f"built {built} plan(s); no model loaded")
        return 0

    if any(spec.selection == "static" for spec in methods):
        if args.static_selection_json:
            method_plan = plans.get("method")
            if method_plan is None:
                method_plan = _build_plan_for_spec(
                    get_method("method"), args, num_layers, a_l_resid, e_l
                )
            static_positions = _load_static_selection(
                args.static_selection_json,
                num_layers,
                expected_force_prefix=get_method("method").force_prefix,
                expected_total_budget=get_method("method").total_budget,
                expected_plan_fingerprint=_plan_fingerprint(method_plan),
            )
        elif args.freeze_static_out:
            _log("freezing static selection on a calibration prefill ...")
            method_plan = plans.get("method")
            if method_plan is None:
                method_spec = get_method("method")
                method_plan = _build_plan_for_spec(
                    method_spec, args, num_layers, a_l_resid, e_l
                )
            frozen = _freeze_static_selection(
                model, tokenizer, args, device, num_layers, method_plan
            )
            _write_static_selection(args.freeze_static_out, frozen)
            _log(f"wrote static selection {args.freeze_static_out}")
            static_positions = [
                entry["positions"] for entry in frozen["layers"]
            ]
        else:
            raise SystemExit(
                "static_attention needs --static_selection_json or --freeze_static_out"
            )

    segments = _segments(args, tokenizer)

    from kivi_sink.prefix_runtime import (
        resolve_prefix_entry_from_args,
        validate_entry_against_options,
    )
    from kivi_sink.prototype import disable_fake_quant, enable_fake_quant

    prefix_entry = resolve_prefix_entry_from_args(args)
    args.resolved_prefix_entry = prefix_entry
    if prefix_entry is not None:
        _log(
            f"prefix registry entry fp={prefix_entry.fp} key={prefix_entry.key}; "
            "rows with a different force_prefix keep their manual prefix"
        )

    existing = _read_run_records(runs_path, args)
    done = _existing_runs(existing) if args.resume else set()
    run_records = []
    results_by_method: Dict[str, List[Dict[str, object]]] = {}
    started = time.perf_counter()
    try:
        for spec in methods:
            plan = plans[spec.key]
            for seed in spec.run_seeds():
                options = _options_for_spec(
                    spec,
                    plan,
                    args,
                    num_layers,
                    seed,
                    static_positions,
                )
                if (spec.key, seed) in done:
                    _log(f"skip {spec.key} seed={seed} (resume)")
                    continue
                args.prefix_entry = (
                    prefix_entry
                    if prefix_entry is not None
                    and spec.force_prefix == prefix_entry.fp
                    else None
                )
                validate_entry_against_options(options, args.prefix_entry)
                enable_fake_quant(model, options)
                _log(f"running {spec.key} seed={seed} ...")
                record = _run_ppl(model, segments, args, device)
                record.update(
                    {
                        "schema_version": 1,
                        "created_at": datetime.now(timezone.utc).isoformat(
                            timespec="seconds"
                        ),
                        "model": args.model_name_or_path,
                        "method": spec.key,
                        "seed": seed,
                        "allocation": spec.allocation,
                        "selection": spec.selection,
                        "force_prefix": spec.force_prefix,
                        "total_budget": spec.total_budget,
                        "selection_offset": spec.selection_offset,
                        "k_bits": args.k_bits,
                        "v_bits": args.v_bits,
                        "group_size": args.group_size,
                        "residual_length": args.residual_length,
                        "prefill_length": args.prefill_length,
                        "decode_length": args.decode_length,
                        "windows": args.windows,
                        "query_fraction": args.query_fraction,
                        "score_mode": args.score_mode,
                        "prefill_chunk": args.prefill_chunk,
                        "dual_pool": bool(getattr(args, "dual_pool", False)),
                        "decode_kernel": getattr(args, "decode_kernel", None),
                        "a_l_json": args.a_l_json,
                        "static_selection_json": args.static_selection_json,
                        "a_l_fingerprint": args.a_l_fingerprint,
                        "a_l_full_fingerprint": args.a_l_full_fingerprint,
                        "plan_fingerprint": _plan_fingerprint(plan),
                        "prefix_key": (
                            args.prefix_entry.key
                            if getattr(args, "prefix_entry", None) is not None
                            else None
                        ),
                    }
                )
                run_records.append(record)
                results_by_method.setdefault(spec.key, []).append(record)
                write_runs_jsonl([record], str(runs_path))
                _log(
                    f"{spec.key} seed={seed}: ppl={record['ppl']:.4f} "
                    f"in {record['seconds']:.0f}s"
                )
    finally:
        try:
            disable_fake_quant(model)
        except Exception:
            pass

    # Re-read runs so a resumed invocation still aggregates earlier seeds.
    all_records = _read_run_records(runs_path, args)
    if not all_records:
        all_records = run_records
    results_by_method = {}
    for record in all_records:
        results_by_method.setdefault(record["method"], []).append(record)

    fp16_ppl = _read_ppl(args.fp16_json)
    kivi_reference = None
    for record in results_by_method.get("kivi_default", []):
        if record.get("ppl") is not None:
            kivi_reference = float(record["ppl"])
            break
    if kivi_reference is None:
        kivi_reference = _read_ppl(args.kivi_json)
    if kivi_reference is None:
        _log("warning: no kivi_default row/reference; Δ vs KIVI is empty")

    rows = []
    metadata_payload = {}
    for spec in methods:
        aggregated = aggregate_seed_records(results_by_method.get(spec.key, []))
        metadata = _metadata_for_spec(spec, plans[spec.key], args, num_layers)
        metadata_payload[spec.key] = metadata
        rows.append(
            summary_row(
                spec,
                aggregated,
                metadata=metadata,
                kivi_ppl=kivi_reference,
                fp16_ppl=fp16_ppl,
            )
        )

    summary_dir.mkdir(parents=True, exist_ok=True)
    write_summary_csv(rows, str(summary_dir / "ppl_summary.csv"))
    write_summary_markdown(rows, str(summary_dir / "ppl_summary.md"))
    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model_name_or_path,
        "device": str(device),
        "k_bits": args.k_bits,
        "v_bits": args.v_bits,
        "group_size": args.group_size,
        "residual_length": args.residual_length,
        "prefill_length": args.prefill_length,
        "decode_length": args.decode_length,
        "windows": args.windows,
        "query_fraction": args.query_fraction,
        "num_layers": num_layers,
        "a_l": a_l,
        "a_l_resid": a_l_resid,
        "a_l_full": a_l_full,
        "e_l": e_l,
        "plans": {
            key: (plan.to_dict() if plan is not None else None)
            for key, plan in plans.items()
        },
        "metadata": metadata_payload,
        "prefix": (
            {"key": prefix_entry.key, **prefix_entry.to_dict()}
            if prefix_entry is not None
            else None
        ),
        "kivi_reference": kivi_reference,
        "fp16_reference": fp16_ppl,
        "rows": rows,
        "seconds": time.perf_counter() - started,
    }
    peak = None
    try:
        import torch

        if device.type == "cuda":
            peak = torch.cuda.max_memory_allocated(device) / 1024 ** 3
    except Exception:
        peak = None
    payload["peak_mem_gb"] = peak
    _write_json(payload, str(json_out))
    print()
    print(render_markdown_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
