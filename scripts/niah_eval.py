#!/usr/bin/env python3
# coding=utf-8
"""M3 RULER/NIAH subset runner (single needle, <= 8k context).

RULER's full suite targets 32k-128k, which does not fit a 24GB card because the
``T x vocab`` logits tensor dominates.  M3 uses the controllable single-needle
subset in :mod:`kivi_sink.bench.niah`: fixed filler, exact token budget, depths
``0..1``, greedy generation, exact-number match.

The runner accepts the same method rows as ``scripts/m3_longbench.py`` and
shares its model / plan / option wiring.

Examples
--------
CPU case generation (no model)::

    python scripts/niah_eval.py --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
        --cases_only --lengths 1024,2048 --depths 0,0.5,1 --case_seeds 0 \
        --json_out results/sink/m3/niah/cases.json

GPU method run (nohup survives ssh disconnect)::

    nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \\
        python scripts/niah_eval.py \\
        --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \\
        --device 5 --k_bits 2 --v_bits 2 --method method \\
        --a_l_json results/sink/calibration/llama31_both_prefix2.json \\
        --lengths 1024,2048,4096,8192 --depths 0,0.25,0.5,0.75,1 \\
        --case_seeds 0,1,2 --prefill_chunk 512 \\
        --json_out results/sink/m3/niah/llama31_method.json \\
        > logs/m3_niah_method.log 2>&1 &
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
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
# Reduce allocator fragmentation on 24GB cards; must be set before CUDA init.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from kivi_sink.bench.m3 import get_method  # noqa: E402
from kivi_sink.bench.niah import (  # noqa: E402
    DEFAULT_DEPTHS,
    DEFAULT_LENGTHS,
    NiahCase,
    build_case,
    score_predictions,
)

REFERENCE_METHODS = ("fp16", "kivi_default")


def _log(message: str) -> None:
    print(f"[m3-niah] {message}", flush=True)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_LONG = None


def _longbench_runner():
    global _LONG
    if _LONG is None:
        _LONG = _load_module(
            "m3_longbench_for_niah", REPO_ROOT / "scripts" / "m3_longbench.py"
        )
    return _LONG


def _csv_ints(text: str) -> List[int]:
    return [int(piece) for piece in text.split(",") if piece.strip()]


def _csv_floats(text: str) -> List[float]:
    return [float(piece) for piece in text.split(",") if piece.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the M3 single-needle NIAH subset for one method row.",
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
    parser.add_argument("--method", required=True,
                        choices=_longbench_runner().RUN_METHODS)
    parser.add_argument("--a_l_json", default="results/sink/calibration/llama31_both_prefix2.json")
    parser.add_argument("--static_selection_json", default=None)
    parser.add_argument("--plan_in", default=None)

    parser.add_argument("--lengths", default=",".join(str(v) for v in DEFAULT_LENGTHS))
    parser.add_argument("--depths", default=",".join(str(v) for v in DEFAULT_DEPTHS))
    parser.add_argument("--case_seeds", default="0,1,2")
    parser.add_argument("--max_new_tokens", type=int, default=24)
    parser.add_argument(
        "--generation",
        choices=("low_memory", "model"),
        default="low_memory",
        help=(
            "low_memory: prefill via model.model + lm_head on the last token, "
            "then greedy decode (avoids the [T, vocab] prefill logits); "
            "model: HF model.generate"
        ),
    )
    parser.add_argument("--prefill_chunk", type=int, default=512)
    parser.add_argument("--query_fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cases_only", action="store_true",
                        help="build and write cases without loading a model")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--json_out", default=None)
    return parser


def _make_cases(tokenizer, lengths, depths, seeds) -> List[NiahCase]:
    cases = []
    for length in lengths:
        for depth in depths:
            for seed in seeds:
                cases.append(
                    build_case(
                        tokenizer,
                        context_length=length,
                        depth=depth,
                        seed=seed,
                    )
                )
    return cases


def _case_key(case: NiahCase) -> Tuple[int, float, int]:
    return (case.context_length, case.depth, case.seed)


def _generate_low_memory(
    model,
    input_ids,
    max_new_tokens: int,
    eos_token_id: Optional[int] = None,
) -> List[int]:
    """Greedy generation without the ``[T, vocab]`` prefill logits.

    HF ``generate`` runs the LM head over every prefill position, which is the
    dominant memory spike at 8192 tokens (~2.1GB for Llama-3.1-8B).  NIAH only
    needs the next token, so run the decoder stack (``model.model``) for the
    prefill and apply ``lm_head`` to the **last hidden state only**; then keep
    decoding one token at a time with the returned cache.
    """
    import torch

    generated: List[int] = []
    past = None
    current = input_ids
    for _ in range(max_new_tokens):
        outputs = model.model(
            input_ids=current,
            past_key_values=past,
            use_cache=True,
            return_dict=True,
        )
        past = outputs.past_key_values
        last_hidden = outputs.last_hidden_state[:, -1:, :]
        logits = model.lm_head(last_hidden)
        del outputs, last_hidden
        next_id = int(torch.argmax(logits[:, -1, :], dim=-1).item())
        del logits
        generated.append(next_id)
        if eos_token_id is not None and next_id == eos_token_id:
            break
        current = torch.tensor([[next_id]], dtype=torch.long, device=input_ids.device)
    return generated


def _load_done(path: Optional[str]) -> Dict[Tuple[int, float, int], str]:
    if not path or not Path(path).exists():
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    done = {}
    for record in payload.get("records", []):
        key = (
            int(record["context_length"]),
            float(record["depth"]),
            int(record["seed"]),
        )
        done[key] = record.get("prediction", "")
    return done


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    lengths = _csv_ints(args.lengths)
    depths = _csv_floats(args.depths)
    seeds = _csv_ints(args.case_seeds)
    if not lengths or not depths or not seeds:
        parser.error("--lengths/--depths/--case_seeds must not be empty")
    if any(length < 1 for length in lengths):
        parser.error("--lengths must be positive")
    if any(not (0.0 <= depth <= 1.0) for depth in depths):
        parser.error("--depths must be in [0, 1]")

    from utils.modelscope_hub import resolve_model_path
    from utils.tokenizer_utils import load_llama_tokenizer
    from utils.device_utils import resolve_device

    model_path = resolve_model_path(
        args.model_name_or_path,
        model_source=args.model_source,
        cache_dir=args.cache_dir,
    )
    tokenizer = load_llama_tokenizer(model_path, args.model_name_or_path)
    cases = _make_cases(tokenizer, lengths, depths, seeds)
    _log(f"built {len(cases)} NIAH cases")

    json_out = (
        Path(args.json_out)
        if args.json_out
        else REPO_ROOT / "results" / "sink" / "m3" / "niah" / f"{args.method}.json"
    )
    if args.cases_only:
        payload = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": args.model_name_or_path,
            "lengths": lengths,
            "depths": depths,
            "case_seeds": seeds,
            "cases": [
                {
                    "context_length": case.context_length,
                    "depth": case.depth,
                    "seed": case.seed,
                    "length": case.length,
                    "answer": case.answer,
                    "needle_offset": case.needle_offset,
                    "token_ids": case.token_ids,
                }
                for case in cases
            ],
        }
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        _log(f"wrote {json_out}")
        return 0

    import torch
    import ppl_eval

    device = resolve_device(args.device)
    if device.type == "cuda" and device.index is not None:
        device = torch.device(f"cuda:{device.index}")
    is_fp16 = args.method == "fp16"
    load_args = SimpleNamespace(
        k_bits=16 if is_fp16 else args.k_bits,
        v_bits=16 if is_fp16 else args.v_bits,
        group_size=args.group_size,
        residual_length=args.residual_length,
        protect_prefix=0,
        cache_dir=args.cache_dir,
    )
    model = ppl_eval.load_model(load_args, model_path, device)
    model.eval()
    num_layers = len(model.model.layers)
    config = model.config
    num_kv_heads = int(
        getattr(config, "num_key_value_heads", getattr(config, "num_attention_heads", 8))
    )
    head_dim = int(config.hidden_size // config.num_attention_heads)
    max_length = max(case.length for case in cases) + 32
    # The shared plan/option builders read these from the args namespace.
    args.max_length = max_length
    args.num_kv_heads = num_kv_heads
    args.head_dim = head_dim
    _log(f"loaded model ({num_layers} layers); max case length {max_length}")

    options = None
    metadata = None
    plan = None
    if args.method not in REFERENCE_METHODS:
        longbench = _longbench_runner()
        spec = get_method(args.method)
        basis = None
        if spec.allocation == "attention":
            a_l = longbench._load_scores(args.a_l_json, "a_l", 2, "residual")
            a_l_full = None
            if spec.force_prefix == 0:
                try:
                    a_l_full = longbench._load_scores(args.a_l_json, "a_l", 0, "full")
                except SystemExit:
                    a_l_full = a_l
            basis = a_l if spec.force_prefix > 0 else (a_l_full or a_l)
            if basis is None:
                raise SystemExit(f"{args.method} needs --a_l_json")
        plan = longbench._plan_for_method(args.method, args, num_layers, basis)

        static_positions = None
        if spec.selection == "static":
            if not args.static_selection_json:
                raise SystemExit("static_attention needs --static_selection_json")
            matrix = longbench._matrix_module()
            static_positions = matrix._load_static_selection(
                args.static_selection_json,
                num_layers,
                expected_force_prefix=spec.force_prefix,
                expected_total_budget=spec.total_budget,
                expected_plan_fingerprint=matrix._plan_fingerprint(plan),
            )
        # ``_options_for_method`` uses args.max_length as the length basis,
        # which was set to the longest NIAH case above.
        options = longbench._options_for_method(
            args.method, plan, args, num_layers, static_positions
        )
        metadata = longbench._matrix_module()._metadata_for_spec(
            spec,
            plan,
            SimpleNamespace(
                prefill_length=max_length,
                residual_length=args.residual_length,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                dtype_bytes=2,
            ),
            num_layers,
        )
        from kivi_sink.prototype import enable_fake_quant

        enable_fake_quant(model, options)
        _log(
            f"patched fake-quant protection: budget={spec.total_budget}, "
            f"selection={spec.selection}"
        )
    else:
        _log(f"reference row {args.method}: upstream path, no protection patch")

    done = _load_done(args.json_out or str(json_out)) if args.resume else {}
    predictions = []
    for index, case in enumerate(cases):
        key = _case_key(case)
        if key in done:
            predictions.append(done[key])
            continue
        input_ids = torch.tensor([case.token_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            if args.generation == "low_memory":
                generated = _generate_low_memory(
                    model,
                    input_ids,
                    args.max_new_tokens,
                    tokenizer.eos_token_id,
                )
                prediction = tokenizer.decode(generated, skip_special_tokens=True)
            else:
                attention_mask = torch.ones_like(input_ids)
                generate_kwargs = dict(
                    max_new_tokens=args.max_new_tokens,
                    num_beams=1,
                    do_sample=False,
                    temperature=1.0,
                )
                if tokenizer.eos_token_id is not None:
                    generate_kwargs["pad_token_id"] = tokenizer.eos_token_id
                output = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    **generate_kwargs,
                )
                prediction = tokenizer.decode(
                    output[0, input_ids.shape[1] :], skip_special_tokens=True
                )
        predictions.append(prediction)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if (index + 1) % 5 == 0 or index + 1 == len(cases):
            _log(f"generated {index + 1}/{len(cases)}")

    summary = score_predictions(cases, predictions)
    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model_name_or_path,
        "method": args.method,
        "k_bits": 16 if is_fp16 else args.k_bits,
        "v_bits": 16 if is_fp16 else args.v_bits,
        "group_size": args.group_size,
        "residual_length": args.residual_length,
        "lengths": lengths,
        "depths": depths,
        "case_seeds": seeds,
        "max_new_tokens": args.max_new_tokens,
        "prefill_chunk": args.prefill_chunk,
        "generation": args.generation,
        "plan": plan.to_dict() if plan is not None else None,
        "metadata": metadata,
        **summary,
    }
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _log(f"overall accuracy {summary['overall_accuracy']:.3f}")
    print()
    print("length | accuracy")
    for length, accuracy in summary["by_length"].items():
        print(f"{length:>6} | {accuracy:.3f}")
    print()
    print("depth | accuracy")
    for depth, accuracy in summary["by_depth"].items():
        print(f"{depth:>5} | {accuracy:.3f}")
    _log(f"wrote {json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
