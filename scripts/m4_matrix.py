#!/usr/bin/env python3
# coding=utf-8
"""M4 PPL matrix: combined static vs decode-time delayed quantization.

One model, one KIVI configuration and the M0/M2/M3 decode contract
(512-token prefill + 2048 teacher-forced decode steps, 8 windows).  Every
dynamic row uses the same ``P_l = S_l + D_l`` budget as ``combined_static``:
the ``D_l`` slots move from prefill protection to decode keep/quantize
decisions, so the PPL delta isolates the M4 mechanism.

CPU plan check (no model)::

    python scripts/m4_matrix.py --plans_only \
        --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
        --num_layers 32 \
        --a_l_json results/sink/calibration/llama31_both_prefix2.json \
        --out_dir results/sink/m4/plans_only

GPU run (detached from ssh)::

    nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
        python scripts/m4_matrix.py \
        --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
        --device 4 --k_bits 2 --v_bits 2 \
        --a_l_json results/sink/calibration/llama31_both_prefix2.json \
        --fp16_json results/sink/ppl/llama31_fp16.json \
        --out_dir results/sink/m4 --resume \
        > logs/m4_ppl.log 2>&1 &
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kivi_sink.allocation import build_plan  # noqa: E402
from kivi_sink.config import load_plan, save_plan  # noqa: E402
from kivi_sink.bench.m4 import (  # noqa: E402
    M4_MODES,
    build_layer_options,
    ensure_decode_retired,
    get_mode,
    mode_metadata,
    no_plan_options,
)
from kivi_sink.memory_accounting import collect_dual_pool_memory  # noqa: E402
from kivi_sink.metrics import collect_decode_metrics  # noqa: E402
from kivi_sink.prototype import disable_fake_quant, enable_fake_quant  # noqa: E402


def _log(message: str) -> None:
    print(f"[m4] {message}", flush=True)


_M2_MODULE = None


def _load_m2():
    global _M2_MODULE
    if _M2_MODULE is not None:
        return _M2_MODULE
    path = REPO_ROOT / "scripts" / "m2_oracle.py"
    spec = importlib.util.spec_from_file_location("m2_oracle_for_m4", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _M2_MODULE = module
    return module


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the M4 PPL comparison (static vs delayed decode quantization).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--cache_dir", default=None)

    from utils.device_utils import add_device_argument
    from utils.modelscope_hub import add_model_source_argument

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

    parser.add_argument("--a_l_json", default=None,
                        help="M1 calibration artifact with residual A_l")
    parser.add_argument("--plan_in", default=None,
                        help="use an existing budget plan instead of rebuilding")
    parser.add_argument("--total_budget", type=int, default=256)
    parser.add_argument("--force_prefix", type=int, default=2)
    parser.add_argument("--eta", type=float, default=0.1,
                        help="fraction of P_l moved to dynamic D_l slots")
    parser.add_argument("--lambda_", type=float, default=0.5)
    parser.add_argument("--score_mode", default="residual",
                        choices=("residual", "full"))
    parser.add_argument("--num_layers", type=int, default=None)
    parser.add_argument("--num_kv_heads", type=int, default=8,
                        help="metadata-only KV head count before the model loads")
    parser.add_argument("--head_dim", type=int, default=128,
                        help="metadata-only head dim before the model loads")

    parser.add_argument("--modes", default=",".join(mode.key for mode in M4_MODES))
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
    parser.add_argument("--prefix_registry", default=None)
    parser.add_argument("--prefix_key", default=None)
    parser.add_argument("--prefill_chunk", type=int, default=512)
    parser.add_argument("--dual_pool", action="store_true",
                        help="use the M5 logical dual-pool cache + segmented attention")
    parser.add_argument("--decode_kernel", default=None,
                        choices=("torch", "triton"),
                        help="M6 fused segmented decode kernel (requires --dual_pool)")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--fp16_json", default=None,
                        help="FP16 PPL JSON used for the gap-to-FP16 column")
    parser.add_argument("--out_dir", default="results/sink/m4")
    parser.add_argument("--json_out", default=None)
    parser.add_argument("--plans_only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser


# ---------------------------------------------------------------------------
# plan / modes
# ---------------------------------------------------------------------------


def _parse_modes(value: str) -> List:
    modes = []
    for piece in value.split(","):
        piece = piece.strip()
        if not piece:
            continue
        modes.append(get_mode(piece))
    if not modes:
        raise SystemExit("--modes selected nothing")
    return modes


def _plan_fingerprint(plan) -> str:
    text = f"fp={int(plan.force_prefix)};R={int(plan.R)};P=" + ",".join(
        str(int(p)) for p in plan.P
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _load_a_l(args) -> Optional[Sequence[float]]:
    if not args.a_l_json:
        return None
    return _load_m2()._load_vector(
        args.a_l_json, "a_l", args.force_prefix, args.score_mode
    )


def _build_or_load_plan(args, num_layers: int):
    if args.plan_in:
        plan = load_plan(args.plan_in)
        if len(plan.P) != num_layers:
            raise SystemExit(
                f"{args.plan_in} has {len(plan.P)} layers, expected {num_layers}"
            )
        return plan
    a_l = _load_a_l(args)
    if a_l is None:
        raise SystemExit(
            "building a plan needs --a_l_json (or pass --plan_in); "
            "run the M1 calibration first"
        )
    if len(a_l) != num_layers:
        raise SystemExit(
            f"A_l has {len(a_l)} layers, expected {num_layers}"
        )
    return build_plan(
        model=args.model_name_or_path,
        calibration_set=args.a_l_json,
        metric="attention",
        total_budget=args.total_budget,
        num_layers=num_layers,
        a_l=a_l,
        lambda_=args.lambda_,
        force_prefix=args.force_prefix,
        R=args.residual_length,
        score_mode=args.score_mode,
        seed=args.seed,
    )


def _options_for_mode(mode, plan, args, num_layers):
    if mode.prefill == "none":
        return no_plan_options(
            mode,
            num_layers,
            query_fraction=args.query_fraction,
            prefill_chunk=args.prefill_chunk,
            seed=args.seed,
            dual_pool=getattr(args, "dual_pool", False),
            decode_kernel=getattr(args, "decode_kernel", None),
        )
    return build_layer_options(
        plan,
        mode,
        query_fraction=args.query_fraction,
        prefill_chunk=args.prefill_chunk,
        selection="attention",
        seed=args.seed,
        dual_pool=getattr(args, "dual_pool", False),
        decode_kernel=getattr(args, "decode_kernel", None),
        residual_side=getattr(args, "residual_side", "v"),
    )


def _metadata_for_mode(mode, plan, args, num_layers, num_kv_heads, head_dim):
    return mode_metadata(
        plan,
        mode,
        residual_length=args.residual_length,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        prefill_length=args.prefill_length,
    )


# ---------------------------------------------------------------------------
# records / summary
# ---------------------------------------------------------------------------


_MATCH_FIELDS = (
    "k_bits",
    "v_bits",
    "group_size",
    "residual_length",
    "prefill_length",
    "decode_length",
    "windows",
    "decode_threshold",
    "decode_obs_window",
    "decode_score_decay",
    "decode_reorder_every",
    "plan_fingerprint",
    "dual_pool",
    "decode_kernel",
    "prefix_key",
)


def _record_matches(record, args, fingerprint: str) -> bool:
    for field in _MATCH_FIELDS:
        if field == "dual_pool":
            # Records written before M5 have no field; treat them as dense.
            if bool(record.get(field, False)) != bool(getattr(args, field, False)):
                return False
            continue
        if field == "prefix_key":
            entry = getattr(args, "prefix_entry", None)
            expected = entry.key if entry is not None else None
        else:
            expected = (
                fingerprint
                if field == "plan_fingerprint"
                else getattr(args, field, None)
            )
        if record.get(field) != expected:
            return False
    model = record.get("model")
    return model is None or model == args.model_name_or_path


def _read_runs(path: Path, args, fingerprint: str) -> Dict[str, Dict[str, object]]:
    latest: Dict[str, Dict[str, object]] = {}
    if not path.exists():
        return latest
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not _record_matches(record, args, fingerprint):
            continue
        mode = record.get("mode")
        if mode:
            latest[mode] = record
    return latest


def _write_json(payload, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _summary_rows(records: Sequence[Dict[str, object]], fp16_ppl: Optional[float]):
    by_mode = {record["mode"]: record for record in records}
    kivi = by_mode.get("kivi_default", {}).get("ppl")
    combined = by_mode.get("combined_static", {}).get("ppl")
    rows = []
    for record in records:
        ppl = record.get("ppl")
        metrics = (record.get("decode_metrics") or {}).get("totals", {})
        overhead = (record.get("decode_metrics") or {}).get("overhead") or {}
        rows.append(
            {
                "mode": record["mode"],
                "ppl": ppl,
                "delta_vs_kivi": (
                    kivi - float(ppl)
                    if kivi is not None and ppl is not None
                    else None
                ),
                "delta_vs_combined_static": (
                    combined - float(ppl)
                    if combined is not None and ppl is not None
                    else None
                ),
                "gap_to_fp16": (
                    float(ppl) - fp16_ppl
                    if fp16_ppl is not None and ppl is not None
                    else None
                ),
                "kept": metrics.get("kept"),
                "quantized": metrics.get("quantized"),
                "evicted": metrics.get("evicted"),
                "ms_per_step": metrics.get("ms_per_step"),
                "decode_overhead_bytes": overhead.get("per_layer_bytes"),
                "seconds": record.get("seconds"),
            }
        )
    return rows


def _format(value, digits=4):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _render_markdown(rows: Sequence[Dict[str, object]]) -> str:
    columns = (
        ("mode", "mode"),
        ("ppl", "PPL"),
        ("delta_vs_kivi", "Δ vs KIVI"),
        ("delta_vs_combined_static", "Δ vs static"),
        ("gap_to_fp16", "gap FP16"),
        ("kept", "kept"),
        ("quantized", "quant"),
        ("evicted", "evict"),
        ("ms_per_step", "ms/step"),
        ("decode_overhead_bytes", "M4 B/layer"),
    )
    lines = [
        "| " + " | ".join(label for _, label in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(_format(row.get(key)) for key, _ in columns)
            + " |"
        )
    return "\n".join(lines)


def _write_summary(rows, out_dir: Path) -> None:
    csv_path = out_dir / "summaries" / "m4_ppl.csv"
    md_path = out_dir / "summaries" / "m4_ppl.md"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0]) if rows else ["mode", "ppl"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    md_path.write_text(_render_markdown(rows) + "\n", encoding="utf-8")
    _log(f"wrote {csv_path} and {md_path}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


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
    if args.decode_reorder_every < 0:
        parser.error("--decode_reorder_every must be >= 0")
    if args.eta < 0 or args.eta > 1:
        parser.error("--eta must be in [0, 1]")

    modes = _parse_modes(args.modes)
    if any(mode.prefill != "none" for mode in modes) and (
        args.k_bits >= 16 or args.v_bits >= 16
    ):
        raise SystemExit(
            "protected M4 modes need the KIVI path (k_bits/v_bits < 16); "
            "run kivi_default alone for a full-precision reference"
        )
    out_dir = Path(args.out_dir)
    runs_path = out_dir / "runs" / "runs.jsonl"
    json_out = Path(args.json_out) if args.json_out else out_dir / "matrix.json"

    num_layers = args.num_layers
    if args.plan_in:
        plan = load_plan(args.plan_in)
        num_layers = len(plan.P)
    else:
        if num_layers is None:
            a_l = _load_a_l(args)
            if a_l is None:
                raise SystemExit("--num_layers is required with --plans_only")
            num_layers = len(a_l)
        plan = _build_or_load_plan(args, num_layers)
    assert num_layers == len(plan.P)
    fingerprint = _plan_fingerprint(plan)
    save_plan(plan, out_dir / "plans" / "m4_plan.json")

    # Metadata needs the model's KV geometry; use explicit defaults before a
    # model is loaded, then overwrite after loading.
    num_kv_heads = args.num_kv_heads
    head_dim = args.head_dim
    fp16_ppl = None
    if args.fp16_json:
        payload = json.loads(Path(args.fp16_json).read_text(encoding="utf-8"))
        fp16_ppl = float(payload["ppl"])

    if args.plans_only:
        mode_payload = {}
        for mode in modes:
            options = _options_for_mode(mode, plan, args, num_layers)
            mode_payload[mode.key] = {
                "metadata": _metadata_for_mode(
                    mode, plan, args, num_layers, num_kv_heads, head_dim
                ),
                "layers": [{"budget": option.budget} for option in options],
            }
        _write_json(
            {
                "schema_version": 1,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "model": args.model_name_or_path,
                "num_layers": num_layers,
                "plan": plan.to_dict(),
                "plan_fingerprint": fingerprint,
                "modes": mode_payload,
            },
            json_out,
        )
        for mode in modes:
            meta = mode_payload[mode.key]["metadata"]
            _log(
                f"{mode.key}: prefill={meta['prefill_slots']} "
                f"dynamic={meta['dynamic_slots']} total={meta['total_slots']} "
                f"overhead={meta.get('decode_overhead_bytes_total', 0)} B"
            )
        _log(f"built {len(modes)} mode plan(s); no model loaded")
        return 0

    m2 = _load_m2()
    device = m2._resolve_device(args)
    model, tokenizer = m2._load_model_and_tokenizer(args, device)
    num_layers = len(model.model.layers)
    if len(plan.P) != num_layers:
        raise SystemExit(f"plan has {len(plan.P)} layers, model has {num_layers}")
    config = model.config
    num_kv_heads = int(getattr(config, "num_key_value_heads", 8))
    head_dim = int(config.hidden_size // config.num_attention_heads)
    segments = m2._segments(args, tokenizer)
    _log(
        f"loaded {args.model_name_or_path} ({num_layers} layers) on {device}; "
        f"{len(segments)} windows"
    )
    from kivi_sink.prefix_runtime import (
        resolve_prefix_entry_from_args,
        validate_entry_against_options,
    )

    prefix_entry = resolve_prefix_entry_from_args(args)
    args.prefix_entry = prefix_entry

    existing = _read_runs(runs_path, args, fingerprint)
    results: List[Dict[str, object]] = []
    try:
        for mode in modes:
            args.prefix_entry = (
                prefix_entry
                if mode.prefill != "none"
                and prefix_entry is not None
                and plan.force_prefix == prefix_entry.fp
                else None
            )
            if args.resume and mode.key in existing:
                _log(f"skip {mode.key} (resume)")
                results.append(existing[mode.key])
                continue
            options = _options_for_mode(mode, plan, args, num_layers)
            patched = mode.prefill != "none"
            if patched:
                validate_entry_against_options(options, args.prefix_entry)
                enable_fake_quant(model, options)
            _log(f"running {mode.key} ...")
            record = m2._run_ppl(model, segments, args, device)
            decode_metrics = collect_decode_metrics(model) if patched else None
            dual_pool_memory = (
                collect_dual_pool_memory(model)
                if patched and getattr(args, "dual_pool", False)
                else None
            )
            if patched:
                disable_fake_quant(model)
            record.update(
                {
                    "schema_version": 1,
                    "created_at": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                    "model": args.model_name_or_path,
                    "mode": mode.key,
                    "label": mode.label,
                    "prefill": mode.prefill,
                    "policy": getattr(mode, "policy", None),
                    "score_mode": getattr(mode, "score_mode", "attention"),
                    "obs_window": getattr(mode, "obs_window", None),
                    "k_bits": args.k_bits,
                    "v_bits": args.v_bits,
                    "group_size": args.group_size,
                    "residual_length": args.residual_length,
                    "prefill_length": args.prefill_length,
                    "decode_length": args.decode_length,
                    "windows": args.windows,
                    "decode_threshold": args.decode_threshold,
                    "decode_obs_window": args.decode_obs_window,
                    "decode_score_decay": args.decode_score_decay,
                    "decode_reorder_every": args.decode_reorder_every,
                    "dual_pool": bool(getattr(args, "dual_pool", False)),
                    "decode_kernel": getattr(args, "decode_kernel", None),
                    "plan_fingerprint": fingerprint,
                    "prefix_key": (
                        args.prefix_entry.key
                        if getattr(args, "prefix_entry", None) is not None
                        else None
                    ),
                    "metadata": _metadata_for_mode(
                        mode, plan, args, num_layers, num_kv_heads, head_dim
                    ),
                    "decode_metrics": decode_metrics,
                    "dual_pool_memory": dual_pool_memory,
                }
            )
            runs_path.parent.mkdir(parents=True, exist_ok=True)
            with runs_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            results.append(record)
            _log(
                f"{mode.key}: ppl={record['ppl']:.4f} "
                f"seconds={record['seconds']:.0f}"
            )
    finally:
        try:
            disable_fake_quant(model)
        except Exception:
            pass

    rows = _summary_rows(results, fp16_ppl)
    _write_summary(rows, out_dir)
    _write_json(
        {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": args.model_name_or_path,
            "contract": {
                "k_bits": args.k_bits,
                "v_bits": args.v_bits,
                "group_size": args.group_size,
                "residual_length": args.residual_length,
                "prefill_length": args.prefill_length,
                "decode_length": args.decode_length,
                "windows": args.windows,
                "dual_pool": bool(getattr(args, "dual_pool", False)),
                "decode_kernel": getattr(args, "decode_kernel", None),
            },
            "plan": plan.to_dict(),
            "plan_fingerprint": fingerprint,
            "prefix": (
                {"key": prefix_entry.key, **prefix_entry.to_dict()}
                if prefix_entry is not None
                else None
            ),
            "fp16_ppl": fp16_ppl,
            "records": results,
            "summary": rows,
        },
        json_out,
    )
    print(_render_markdown(rows))
    _log(f"wrote {json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
