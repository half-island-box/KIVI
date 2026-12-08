# coding=utf-8
"""Long-output GSM8K benchmark for M4 decode-time delayed quantization.

GSM8K is the first M4 task where the *decode* stream is long enough for the
observation window and dynamic slots to matter (WikiText PPL also decodes 2048
steps, but task accuracy is the research question).  The runner keeps the M0
generation contract: Llama-3-Instruct chat-free ``Question/Answer`` prompt,
5-shot train prefix, greedy generation, and exact match of the final numeric
answer.

Modes come from :mod:`kivi_sink.bench.m4`::

    kivi_default         upstream KIVI, no protection, no decode policy
    combined_static      M3 method: prefill P_l, no decode policy
    dynamic_immediate    D_l slots, decide in the generation step
    dynamic_threshold    D_l slots, threshold-only policy
    dynamic_score_rank   D_l slots, rank replacement over the residual window
    dynamic_key_norm     D_l slots, key-norm proxy score

``combined_static`` and every ``dynamic_*`` row spend the same
``force_prefix * layers + sum(P_l)`` FP slots.

Examples
--------
CPU build check (no model/data)::

    python benchmarks/gsm8k.py --build_only \
        --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
        --num_layers 32 \
        --a_l_json results/sink/calibration/llama31_both_prefix2.json \
        --out_dir results/sink/m4

GPU small-scale run (nohup keeps it alive after ssh disconnects)::

    nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
        python benchmarks/gsm8k.py \
        --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
        --device 4 --k_bits 2 --v_bits 2 \
        --a_l_json results/sink/calibration/llama31_both_prefix2.json \
        --modes combined_static,dynamic_immediate,dynamic_threshold,dynamic_score_rank \
        --limit 200 --max_new_tokens 256 \
        --out_dir results/sink/m4 --resume \
        > logs/m4_gsm8k.log 2>&1 &
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kivi_sink.allocation import build_plan  # noqa: E402
from kivi_sink.config import load_plan  # noqa: E402
from kivi_sink.bench.m4 import (  # noqa: E402
    build_layer_options,
    ensure_decode_retired,
    get_mode,
    mode_metadata,
    no_plan_options,
)
from kivi_sink.metrics import collect_decode_metrics  # noqa: E402
from kivi_sink.prototype import disable_fake_quant, enable_fake_quant  # noqa: E402

DEFAULT_MODES = (
    "kivi_default",
    "combined_static",
)

_NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")

# The 5-shot prefix is a repeated ``Question:/Answer:`` stream, so after the
# target answer the model naturally starts the next question instead of EOS.
# Stop and truncate there; otherwise ``extract_final_number`` picks a number
# from the next generated problem.
STOP_SEQUENCES = ("\nQuestion:", "\n\nQuestion:")

_M2_MODULE = None


def _log(message: str) -> None:
    print(f"[m4-gsm8k] {message}", flush=True)


def _load_m2():
    global _M2_MODULE
    if _M2_MODULE is not None:
        return _M2_MODULE
    path = REPO_ROOT / "scripts" / "m2_oracle.py"
    spec = importlib.util.spec_from_file_location("m2_oracle_for_m4_gsm8k", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _M2_MODULE = module
    return module


def _load_a_l(args) -> List[float]:
    return _load_m2()._load_vector(
        args.a_l_json, "a_l", args.force_prefix, args.score_mode
    )


# ---------------------------------------------------------------------------
# answer extraction
# ---------------------------------------------------------------------------


def truncate_at_next_question(text: str) -> str:
    """Cut the generated continuation before a new ``Question:`` block."""
    cut = len(text)
    for marker in STOP_SEQUENCES:
        index = text.find(marker)
        if index != -1:
            cut = min(cut, index)
    return text[:cut]


def extract_final_number(text: str) -> Optional[str]:
    """Return the last number in the answer (or after ``####``), normalised."""
    if "####" in text:
        text = text.rsplit("####", 1)[-1]
    matches = _NUMBER.findall(text)
    if not matches:
        return None
    return normalise_number(matches[-1])


def normalise_number(value: str) -> str:
    text = str(value).replace(",", "").strip()
    try:
        number = float(text)
    except ValueError:
        return text
    if number.is_integer():
        return str(int(number))
    return f"{number:.6f}".rstrip("0").rstrip(".")


def gold_answer(answer: str) -> Optional[str]:
    if "####" in answer:
        answer = answer.rsplit("####", 1)[-1]
    return extract_final_number(answer)


# ---------------------------------------------------------------------------
# prompts / model
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GSM8K long-output evaluation for M4 decode policies.",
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
    parser.add_argument(
        "--decode_obs_window",
        type=int,
        default=None,
        help=(
            "override the observation window for modes that use the default "
            "(dynamic_threshold / dynamic_score_rank); explicit ablations "
            "such as dynamic_immediate keep obs_window=0"
        ),
    )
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

    parser.add_argument("--split", default="test")
    parser.add_argument("--shots", type=int, default=5)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_prompt_length", type=int, default=2048)
    parser.add_argument(
        "--stop_at_question",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "stop generation and truncate the completion at the next "
            "\\nQuestion: block (default on; the 5-shot stream otherwise "
            "continues into a new problem and corrupts answer extraction)"
        ),
    )
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--out_dir", default="results/sink/m4")
    parser.add_argument("--json_out", default=None)
    parser.add_argument("--build_only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser


def _parse_modes(value: str) -> List:
    modes = []
    for piece in value.split(","):
        piece = piece.strip()
        if piece:
            modes.append(get_mode(piece))
    if not modes:
        raise SystemExit("--modes selected nothing")
    for mode in modes:
        if mode.prefill != "none" and not mode.dynamic and mode.prefill != "P":
            raise SystemExit(f"unsupported mode {mode.key}")
    return modes


def _plan_fingerprint(plan) -> str:
    text = f"fp={int(plan.force_prefix)};R={int(plan.R)};P=" + ",".join(
        str(int(p)) for p in plan.P
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _build_plan(args, num_layers: int):
    if args.plan_in:
        plan = load_plan(args.plan_in)
        if len(plan.P) != num_layers:
            raise SystemExit(
                f"{args.plan_in} has {len(plan.P)} layers, expected {num_layers}"
            )
        return plan
    if not args.a_l_json:
        raise SystemExit("building a plan needs --a_l_json or --plan_in")
    a_l = _load_a_l(args)
    if len(a_l) != num_layers:
        raise SystemExit(f"A_l has {len(a_l)} layers, expected {num_layers}")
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
        )
    return build_layer_options(
        plan,
        mode,
        query_fraction=args.query_fraction,
        prefill_chunk=args.prefill_chunk,
        selection="attention",
        seed=args.seed,
        dual_pool=getattr(args, "dual_pool", False),
        residual_side=getattr(args, "residual_side", "v"),
    )


def _load_model(args, device):
    import ppl_eval
    from utils.modelscope_hub import resolve_model_path
    from utils.tokenizer_utils import load_llama_tokenizer

    model_path = resolve_model_path(
        args.model_name_or_path,
        model_source=args.model_source,
        cache_dir=args.cache_dir,
    )
    tokenizer = load_llama_tokenizer(model_path, args.model_name_or_path)
    load_args = SimpleNamespace(**vars(args))
    load_args.protect_prefix = 0
    model = ppl_eval.load_model(load_args, model_path, device)
    model.eval()
    return model, tokenizer, model_path


def _few_shot_prefix(train, shots: int) -> str:
    pieces = []
    for index in range(min(shots, len(train))):
        record = train[index]
        pieces.append(
            f"Question: {record['question']}\nAnswer: {record['answer']}\n"
        )
    return "".join(pieces)


def _generate(model, tokenizer, prompt: str, args, device) -> str:
    import torch

    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=args.max_prompt_length,
    )
    input_ids = encoded["input_ids"].to(device)
    from kivi_sink.prefix_runtime import apply_prefix_to_model

    prefix_entry = getattr(args, "prefix_entry", None)
    if prefix_entry is not None:
        args._last_prefix_stats = apply_prefix_to_model(
            model, prefix_entry, input_ids
        )
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    generate_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "num_beams": 1,
        "use_cache": True,
        "pad_token_id": pad_token_id,
    }
    if getattr(args, "stop_at_question", True):
        from transformers import StoppingCriteria

        stop_tokens = [
            torch.tensor(
                tokenizer.encode(sequence, add_special_tokens=False),
                dtype=torch.long,
                device=input_ids.device,
            )
            for sequence in STOP_SEQUENCES
        ]
        stop_tokens = [ids for ids in stop_tokens if ids.numel() > 0]

        class _StopAtQuestion(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):  # noqa: D401
                for ids in stop_tokens:
                    if input_ids.shape[1] < ids.numel():
                        continue
                    if torch.equal(input_ids[0, -ids.numel():], ids):
                        return True
                return False

        if stop_tokens:
            generate_kwargs["stopping_criteria"] = [_StopAtQuestion()]

    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generate_kwargs,
        )
    prediction = tokenizer.decode(
        output[0, input_ids.shape[1]:].tolist(), skip_special_tokens=True
    )
    if getattr(args, "stop_at_question", True):
        prediction = truncate_at_next_question(prediction)
    return prediction


# ---------------------------------------------------------------------------
# output helpers
# ---------------------------------------------------------------------------


def _write_summary(rows: Sequence[Dict[str, object]], out_dir: Path) -> None:
    if not rows:
        return
    csv_path = out_dir / "summaries" / "m4_gsm8k.csv"
    md_path = out_dir / "summaries" / "m4_gsm8k.md"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0])
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                "-" if value is None else f"{value:.4f}" if isinstance(value, float)
                else str(value)
                for value in row.values()
            )
            + " |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _log(f"wrote {csv_path} and {md_path}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ensure_decode_retired(args, parser)
    for name in ("shots", "limit", "max_new_tokens", "max_prompt_length"):
        if getattr(args, name) < 0:
            parser.error(f"--{name} must be >= 0")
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

    modes = _parse_modes(args.modes)
    needs_protection = any(mode.prefill != "none" for mode in modes)
    if needs_protection and (args.k_bits >= 16 or args.v_bits >= 16):
        raise SystemExit(
            "protected M4 modes need the KIVI path (k_bits/v_bits < 16); "
            "use kivi_default for a full-precision reference"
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
    if num_layers != len(plan.P):
        raise SystemExit(f"plan has {len(plan.P)} layers, expected {num_layers}")

    if args.build_only:
        payload = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": args.model_name_or_path,
            "num_layers": num_layers,
            "plan": plan.to_dict(),
            "plan_fingerprint": fingerprint,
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
                        for option in _options_for_mode(mode, plan, args, num_layers)
                    ],
                }
                for mode in modes
            },
        }
        json_out = Path(args.json_out) if args.json_out else out_dir / "gsm8k_plan.json"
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
    from utils.modelscope_hub import load_gsm8k_split
    from utils.resume import load_or_write_meta, read_valid_jsonl_count

    device = resolve_device(args.device)
    if device.type == "cuda" and device.index is not None:
        device = torch.device(f"cuda:{device.index}")
    model, tokenizer, model_path = _load_model(args, device)
    num_layers = len(model.model.layers)
    if len(plan.P) != num_layers:
        raise SystemExit(f"plan has {len(plan.P)} layers, model has {num_layers}")
    config = model.config
    num_kv_heads = int(getattr(config, "num_key_value_heads", 8))
    head_dim = int(config.hidden_size // config.num_attention_heads)

    data_source = args.data_source or args.model_source
    train = load_gsm8k_split(
        "train", data_source, args.data_dir, args.cache_dir
    )
    test = load_gsm8k_split(args.split, data_source, args.data_dir, args.cache_dir)
    if args.limit and args.limit < len(test):
        test = test.select(range(args.limit))
    prefix = _few_shot_prefix(train, args.shots)
    _log(f"GSM8K {args.split}: {len(test)} samples, {args.shots}-shot prefix")

    from kivi_sink.prefix_runtime import (
        merge_prefix_stats,
        resolve_prefix_entry_from_args,
        validate_entry_against_options,
    )

    prefix_entry = resolve_prefix_entry_from_args(args)

    rows = []
    for mode in modes:
        mode_dir = out_dir / "gsm8k"
        mode_dir.mkdir(parents=True, exist_ok=True)
        out_path = mode_dir / f"{mode.key}.jsonl"
        args.prefix_entry = (
            prefix_entry
            if mode.prefill != "none"
            and prefix_entry is not None
            and plan.force_prefix == prefix_entry.fp
            else None
        )
        meta = {
            "model": args.model_name_or_path,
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
            "limit": args.limit,
            "shots": args.shots,
            "max_new_tokens": args.max_new_tokens,
            "stop_at_question": bool(args.stop_at_question),
            "dual_pool": bool(getattr(args, "dual_pool", False)),
            "decode_threshold": args.decode_threshold,
            "decode_obs_window": args.decode_obs_window,
            "decode_score_decay": args.decode_score_decay,
            "decode_reorder_every": args.decode_reorder_every,
        }
        load_or_write_meta(str(mode_dir / f"{mode.key}.meta.json"), meta, resume=args.resume)
        done = read_valid_jsonl_count(str(out_path), expected_total=len(test)) if args.resume else 0
        existing_correct = 0
        if done:
            with out_path.open(encoding="utf-8") as handle:
                existing_correct = sum(
                    1
                    for line in handle
                    if line.strip() and json.loads(line).get("correct")
                )
        if done >= len(test):
            _log(f"skip completed {mode.key}: {done}/{len(test)}")
            rows.append(
                {
                    "mode": mode.key,
                    "accuracy": existing_correct / max(len(test), 1),
                    "correct": existing_correct,
                    "total": len(test),
                    "mean_new_tokens": None,
                    "seconds": None,
                    "peak_mem_gb": None,
                    "kept": None,
                    "quantized": None,
                    "evicted": None,
                    "ms_per_step": None,
                    "skipped": True,
                }
            )
            continue

        options = _options_for_mode(mode, plan, args, num_layers)
        patched = mode.prefill != "none"
        args.prefix_entry = (
            prefix_entry
            if patched
            and prefix_entry is not None
            and plan.force_prefix == prefix_entry.fp
            else None
        )
        if patched:
            validate_entry_against_options(options, args.prefix_entry)
            enable_fake_quant(model, options)
        mode_prefix_stats = None
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        correct = 0
        generated_tokens = 0
        with out_path.open("a" if done else "w", encoding="utf-8") as handle:
            for index in range(done, len(test)):
                record = test[index]
                prompt = prefix + f"Question: {record['question']}\nAnswer:"
                prediction = _generate(model, tokenizer, prompt, args, device)
                if getattr(args, "prefix_entry", None) is not None:
                    mode_prefix_stats = merge_prefix_stats(
                        mode_prefix_stats,
                        getattr(args, "_last_prefix_stats", {}),
                    )
                predicted = extract_final_number(prediction)
                gold = gold_answer(record["answer"])
                is_correct = predicted is not None and predicted == gold
                correct += int(is_correct)
                generated_tokens += len(
                    tokenizer(prediction, add_special_tokens=False)["input_ids"]
                )
                handle.write(
                    json.dumps(
                        {
                            "index": index,
                            "question": record["question"],
                            "gold": gold,
                            "prediction": prediction,
                            "predicted": predicted,
                            "correct": bool(is_correct),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                handle.flush()
                if (index + 1) % 20 == 0:
                    _log(f"{mode.key}: {index + 1}/{len(test)}")
        seconds = time.perf_counter() - started
        metrics = collect_decode_metrics(model) if patched else None
        if patched:
            disable_fake_quant(model)
        peak_gb = (
            torch.cuda.max_memory_allocated(device) / 1024 ** 3
            if device.type == "cuda"
            else None
        )
        total_correct = existing_correct + correct
        accuracy = total_correct / max(len(test), 1)
        totals = (metrics or {}).get("totals", {})
        rows.append(
            {
                "mode": mode.key,
                "accuracy": accuracy,
                "correct": total_correct,
                "total": len(test),
                "mean_new_tokens": generated_tokens / max(len(test) - done, 1),
                "seconds": seconds,
                "peak_mem_gb": peak_gb,
                "kept": totals.get("kept"),
                "quantized": totals.get("quantized"),
                "evicted": totals.get("evicted"),
                "ms_per_step": totals.get("ms_per_step"),
                "prefix": mode_prefix_stats,
                "skipped": False,
            }
        )
        _log(
            f"{mode.key}: accuracy={accuracy:.4f} "
            f"({total_correct}/{len(test)}) seconds={seconds:.0f}"
        )

    _write_summary(rows, out_dir)
    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model_name_or_path,
        "split": args.split,
        "limit": args.limit,
        "plan": plan.to_dict(),
        "plan_fingerprint": fingerprint,
        "contract": {
            "k_bits": args.k_bits,
            "v_bits": args.v_bits,
            "group_size": args.group_size,
            "residual_length": args.residual_length,
            "shots": args.shots,
            "max_new_tokens": args.max_new_tokens,
            "max_prompt_length": args.max_prompt_length,
            "stop_at_question": bool(args.stop_at_question),
            "decode_obs_window": args.decode_obs_window,
        },
        "rows": rows,
    }
    json_out = Path(args.json_out) if args.json_out else out_dir / "gsm8k.json"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _log(f"wrote {json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
