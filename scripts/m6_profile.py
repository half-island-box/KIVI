#!/usr/bin/env python3
# coding=utf-8
"""M6 profiling + kernel prototype benchmark runner.

Two modes share one measurement contract (same output length, same timed token
count, same KV state):

- **synthetic** (default; no model weights needed): a stub attention layer
  compared across ``dense_dequant``, ``logical_dual_pool`` and
  ``segmented_kernel``.  Fast CPU correctness + profiling smoke.
- **model** (``--model_name_or_path``): the real Llama KIVI model, comparing
  the native KIVI path (``kivi_default``), the M2 dense fake-quant prototype,
  the M5 logical dual-pool and the M6 fused kernel prototype.  Use
  ``--kernel_backend triton`` on a CUDA machine to measure the Triton kernel.

Each control runs two passes:

1. an **un-profiled timing pass** for latency (ms/step), tokens/s and peak
   memory (CUDA), collecting outputs for equivalence checks and the final
   dual-pool cache signature;
2. a **profiling pass** with :mod:`kivi_sink.profiling` attached, yielding the
   attention / score_update / index_maintenance / quantize_dequantize /
   python_overhead breakdown.  The profiling pass's absolute time is not used
   for latency because CUDA synchronisation around sections inflates it.

Examples
--------
CPU synthetic smoke (no GPU/model)::

    python scripts/m6_profile.py --synthetic \\
        --prefill_length 64 --decode_steps 16 --slots_per_layer 4 \\
        --json_out results/sink/m6/profile_cpu.json \\
        --md_out results/sink/m6/profile_cpu.md \\
        --csv_out results/sink/m6/profile_cpu.csv

GPU model benchmark (detached from ssh)::

    nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \\
        python scripts/m6_profile.py \\
        --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \\
        --device 4 --k_bits 2 --v_bits 2 --group_size 32 --residual_length 128 \\
        --prefill_length 512 --decode_steps 128 --profile_steps 32 \\
        --slots_per_layer 10 --force_prefix 0 \\
        --kernel_backend triton \\
        --json_out results/sink/m6/profile_gpu.json \\
        --md_out results/sink/m6/profile_gpu.md \\
        --csv_out results/sink/m6/profile_gpu.csv \\
        > logs/m6_profile.log 2>&1 &
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kivi_sink.bench.m6 import (  # noqa: E402
    build_summary,
    render_markdown,
    write_summary_csv,
    write_summary_json,
)
from kivi_sink.kernel_attention import (  # noqa: E402
    cache_state_signature,
    cache_state_structure,
    collect_cache_signatures,
    signature_digest,
)
from kivi_sink.memory_accounting import dual_pool_memory  # noqa: E402
from kivi_sink.profiling import (  # noqa: E402
    disable_profiling,
    enable_profiling,
)
from kivi_sink.prototype import (  # noqa: E402
    LayerOptions,
    disable_fake_quant,
    enable_fake_quant,
    fake_quant_attention_forward,
)

SYNTHETIC_CONTROLS = ("dense_dequant", "logical_dual_pool", "segmented_kernel")
MODEL_CONTROLS = (
    "kivi_default",
    "dense_dequant",
    "logical_dual_pool",
    "segmented_kernel",
)


def _log(message: str) -> None:
    print(f"[m6] {message}", flush=True)


# ---------------------------------------------------------------------------
# synthetic stub attention (mirrors scripts/m5_validate.py)
# ---------------------------------------------------------------------------


class _IdentityRotary(nn.Module):
    def forward(self, value, position_ids):
        batch, _, seq_len, head_dim = value.shape
        cos = torch.ones(
            (batch, seq_len, head_dim), dtype=value.dtype, device=value.device
        )
        sin = torch.zeros_like(cos)
        return cos, sin


class _StubAttention(nn.Module):
    def __init__(
        self,
        *,
        num_heads: int = 8,
        num_kv_heads: int = 2,
        head_dim: int = 64,
        group_size: int = 32,
        residual_length: int = 128,
        k_bits: int = 2,
        v_bits: int = 2,
    ) -> None:
        super().__init__()
        hidden_size = num_heads * head_dim
        self.config = SimpleNamespace(pretraining_tp=1)
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_key_value_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_key_value_groups = num_heads // num_kv_heads
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.rotary_emb = _IdentityRotary()
        self.k_bits = k_bits
        self.v_bits = v_bits
        self.group_size = group_size
        self.residual_length = residual_length
        self.m2_options = LayerOptions()


def _stub_wrapper(attention):
    return SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attention)])
    )


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------


def _parse_controls(value: str, available: Sequence[str]) -> List[str]:
    if value.strip().lower() == "all":
        return list(available)
    requested = [piece.strip() for piece in value.split(",") if piece.strip()]
    if not requested:
        raise SystemExit("--controls selected nothing")
    unknown = [key for key in requested if key not in available]
    if unknown:
        raise SystemExit(
            f"unknown or unavailable controls {unknown}; choose from {list(available)}"
        )
    if len(set(requested)) != len(requested):
        raise SystemExit("--controls contains duplicates")
    return requested


def _options_for(args, *, num_layers: int, control: str) -> List[LayerOptions]:
    dual_pool = control in ("logical_dual_pool", "segmented_kernel")
    decode_kernel = args.kernel_backend if control == "segmented_kernel" else None
    budget = int(args.force_prefix) + int(args.slots_per_layer)
    selection = args.selection
    offset = int(args.force_prefix) if selection == "fixed_window" else 0
    options = []
    for layer in range(num_layers):
        option = LayerOptions(
            budget=budget,
            force_prefix=int(args.force_prefix),
            mode=selection,
            query_fraction=float(args.query_fraction),
            seed=int(args.seed) + layer,
            offset=offset,
            dual_pool=dual_pool,
            decode_kernel=decode_kernel,
        )
        option.validate()
        options.append(option)
    return options


def _backend_for(control: str, args) -> str:
    if control == "kivi_default":
        return "cuda_kivi"
    if control == "segmented_kernel":
        return args.kernel_backend
    return "torch"


def _logical_cache_bytes(model) -> Optional[int]:
    total = 0
    found = False
    try:
        layers = list(model.model.layers)
    except AttributeError:
        layers = []
    for layer in layers:
        cache = getattr(layer.self_attn, "m5_cache", None)
        if cache is None:
            continue
        found = True
        total += int(dual_pool_memory(cache)["total_bytes"])
    return total if found else None


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _max_mem_gb(device: torch.device) -> Optional[float]:
    if device.type != "cuda":
        return None
    return float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)


# ---------------------------------------------------------------------------
# synthetic harness
# ---------------------------------------------------------------------------


def _make_stub_inputs(args, attention, device, dtype):
    generator = torch.Generator(device="cpu").manual_seed(int(args.seed))
    prefill = torch.randn(
        (args.batch_size, args.prefill_length, attention.hidden_size),
        generator=generator,
        dtype=dtype,
    ).to(device)
    decode = [
        torch.randn(
            (args.batch_size, 1, attention.hidden_size),
            generator=generator,
            dtype=dtype,
        ).to(device)
        for _ in range(int(args.warmup_steps) + int(args.decode_steps))
    ]
    return prefill, decode


def _stub_prefill(attention, hidden, device):
    position_ids = torch.arange(
        hidden.shape[1], device=device, dtype=torch.long
    ).unsqueeze(0).expand(hidden.shape[0], -1)
    with torch.no_grad():
        output, _, cache = fake_quant_attention_forward(
            attention, hidden, position_ids=position_ids, use_cache=True
        )
    return output, cache


def _stub_decode(attention, hidden, cache, device):
    position_ids = torch.full(
        (hidden.shape[0], 1), int(cache[-1]), dtype=torch.long, device=device
    )
    with torch.no_grad():
        output, _, next_cache = fake_quant_attention_forward(
            attention,
            hidden,
            position_ids=position_ids,
            past_key_value=cache,
            use_cache=True,
        )
    return output, next_cache


def _stub_timing_pass(attention, args, prefill_hidden, decode_hidden, device):
    prefill_output, cache = _stub_prefill(attention, prefill_hidden, device)
    for step in range(int(args.warmup_steps)):
        _, cache = _stub_decode(attention, decode_hidden[step], cache, device)
    _sync(device)
    started = time.perf_counter()
    outputs = []
    for step in range(
        int(args.warmup_steps), int(args.warmup_steps) + int(args.decode_steps)
    ):
        output, cache = _stub_decode(
            attention, decode_hidden[step], cache, device
        )
        outputs.append(output.detach().cpu().float())
    _sync(device)
    seconds = time.perf_counter() - started
    decode_output = torch.cat(outputs, dim=1) if outputs else torch.empty(0)
    return {
        "prefill_output": prefill_output.detach().cpu().float(),
        "decode_output": decode_output,
        "cache": cache,
        "seconds": seconds,
        "timed_steps": int(args.decode_steps),
        "state": getattr(attention, "m5_cache", None),
    }


def _stub_profile_pass(attention, args, prefill_hidden, decode_hidden, device):
    wrapper = _stub_wrapper(attention)
    profiler = enable_profiling(wrapper, sync_cuda=(device.type == "cuda"))
    _, cache = _stub_prefill(attention, prefill_hidden, device)
    profiler.count_step(
        "prefill", tokens=int(args.batch_size * args.prefill_length)
    )
    prefill_snapshot = profiler.snapshot()
    profiler.reset()
    for step in range(int(args.warmup_steps) + int(args.profile_steps)):
        if step >= int(args.warmup_steps):
            profiler.count_step("decode", tokens=int(args.batch_size))
        _, cache = _stub_decode(attention, decode_hidden[step], cache, device)
    decode_snapshot = profiler.snapshot()
    disable_profiling(wrapper)
    return prefill_snapshot, decode_snapshot


def _run_synthetic(args, controls: Sequence[str], device):
    dtype = torch.float32
    torch.manual_seed(int(args.seed))
    base = _StubAttention(
        num_heads=8,
        num_kv_heads=2,
        head_dim=64,
        group_size=int(args.group_size),
        residual_length=int(args.residual_length),
        k_bits=int(args.k_bits),
        v_bits=int(args.v_bits),
    ).to(device=device, dtype=dtype)
    prefill_hidden, decode_hidden = _make_stub_inputs(args, base, device, dtype)

    reference_key = "dense_dequant" if "dense_dequant" in controls else controls[0]
    reference_prefill = None
    reference_decode = None
    reference_state = None
    records_by_control: Dict[str, Dict[str, object]] = {}
    ordered = [reference_key] + [key for key in controls if key != reference_key]

    for key in ordered:
        _log(f"synthetic control={key}")
        attention = copy.deepcopy(base)
        attention.m2_options = _options_for(
            args, num_layers=1, control=key
        )[0]
        wrapper = _stub_wrapper(attention)
        timing = _stub_timing_pass(
            attention, args, prefill_hidden, decode_hidden, device
        )
        state = timing["state"]
        state_digest = None
        state_value_digest = None
        if state is not None:
            state_digest = signature_digest(cache_state_structure(state))
            state_value_digest = signature_digest(
                cache_state_signature(state)
            )
        if key == reference_key:
            reference_prefill = timing["prefill_output"]
            reference_decode = timing["decode_output"]
            reference_state = state_digest
        diff = None
        if reference_decode is not None and timing["decode_output"].numel():
            diff = float(
                (timing["decode_output"] - reference_decode).abs().max()
            )
            diff = max(
                diff,
                float(
                    (timing["prefill_output"] - reference_prefill).abs().max()
                ),
            )
        logical_bytes = _logical_cache_bytes(wrapper)

        attention2 = copy.deepcopy(base)
        attention2.m2_options = _options_for(
            args, num_layers=1, control=key
        )[0]
        prefill_snapshot, decode_snapshot = _stub_profile_pass(
            attention2, args, prefill_hidden, decode_hidden, device
        )

        seconds = float(timing["seconds"])
        timed_steps = int(timing["timed_steps"])
        tokens = timed_steps * int(args.batch_size)
        records_by_control[key] = {
            "control": key,
            "backend": _backend_for(key, args),
            "timed_steps": timed_steps,
            "tokens": tokens,
            "output_length": int(args.prefill_length)
            + int(args.warmup_steps)
            + int(args.decode_steps),
            "seconds": seconds,
            "ms_per_step": 1000.0 * seconds / timed_steps if timed_steps else None,
            "tokens_per_s": tokens / seconds if seconds > 0 else None,
            "peak_mem_gb": None,
            "peak_mem_decode_gb": None,
            "output_max_abs_diff": diff,
            "output_diff_reference": reference_key,
            "output_comparable": True,
            "state_digest": state_digest,
            "state_value_digest": state_value_digest,
            "state_matches_reference": (
                None
                if state_digest is None or reference_state is None
                else state_digest == reference_state
            ),
            "logical_cache_bytes": logical_bytes,
            "profile": decode_snapshot,
            "prefill_profile": prefill_snapshot,
            "profile_steps": int(args.profile_steps),
        }
        _log(
            f"  {key}: seconds={seconds:.4f} steps={timed_steps} "
            f"max_diff={diff} state={state_digest}"
        )
    return [records_by_control[key] for key in controls]


# ---------------------------------------------------------------------------
# model harness
# ---------------------------------------------------------------------------


def _load_model(args, device):
    import ppl_eval
    from utils.modelscope_hub import resolve_model_path

    model_path = resolve_model_path(
        args.model_name_or_path,
        model_source=args.model_source,
        cache_dir=args.cache_dir,
    )
    load_ns = argparse.Namespace(
        k_bits=int(args.k_bits),
        v_bits=int(args.v_bits),
        group_size=int(args.group_size),
        residual_length=int(args.residual_length),
        protect_prefix=0,
        cache_dir=args.cache_dir,
    )
    model = ppl_eval.load_model(load_ns, model_path, device)
    model.eval()
    return model


def _make_model_inputs(args, model, device):
    vocab = int(model.config.vocab_size)
    low = 3 if vocab > 8 else 0
    high = max(vocab - 1, low + 1)
    generator = torch.Generator(device="cpu").manual_seed(int(args.seed))
    prefill = torch.randint(
        low,
        high,
        (int(args.batch_size), int(args.prefill_length)),
        generator=generator,
        dtype=torch.long,
    ).to(device)
    decode = [
        torch.randint(
            low,
            high,
            (int(args.batch_size), 1),
            generator=generator,
            dtype=torch.long,
        ).to(device)
        for _ in range(int(args.warmup_steps) + int(args.decode_steps))
    ]
    return prefill, decode


def _model_forward(model, input_ids, cache):
    outputs = model(
        input_ids=input_ids,
        past_key_values=cache,
        use_cache=True,
    )
    return outputs.logits, outputs.past_key_values


def _run_model_control(model, args, prefill_ids, decode_ids, control, device):
    disable_fake_quant(model)
    disable_profiling(model)
    if control == "kivi_default":
        options = None
    else:
        num_layers = len(model.model.layers)
        options = _options_for(args, num_layers=num_layers, control=control)
        enable_fake_quant(model, options)

    # ---- pass 1: un-profiled timing pass ----
    _reset_peak(device)
    collected = []
    with torch.no_grad():
        _, cache = _model_forward(model, prefill_ids, None)
        peak_prefill = _max_mem_gb(device)
        _reset_peak(device)
        started = None
        for step in range(int(args.warmup_steps) + int(args.decode_steps)):
            if step == int(args.warmup_steps):
                _sync(device)
                started = time.perf_counter()
            logits, cache = _model_forward(model, decode_ids[step], cache)
            if step >= int(args.warmup_steps):
                collected.append(logits.detach())
        _sync(device)
        seconds = time.perf_counter() - started
        peak_decode = _max_mem_gb(device)
    peak_total = (
        max(peak_prefill or 0.0, peak_decode or 0.0)
        if device.type == "cuda"
        else None
    )
    outputs_cpu = (
        torch.cat(collected, dim=1).detach().cpu()
        if collected
        else torch.empty(0)
    )
    del collected
    if device.type == "cuda":
        torch.cuda.empty_cache()

    state_digest = None
    state_value_digest = None
    if options is not None and any(option.dual_pool for option in options):
        signature = collect_cache_signatures(model)
        if int(signature["num_with_cache"]) > 0:
            state_digest = signature["structure_combined"]
            state_value_digest = signature["combined"]
    logical_bytes = _logical_cache_bytes(model)

    # ---- pass 2: profiling pass (fresh cache, profiler attached) ----
    prefill_snapshot = None
    decode_snapshot = None
    profile_steps = int(args.profile_steps)
    if control != "kivi_default":
        disable_fake_quant(model)
        disable_profiling(model)
        if options is not None:
            enable_fake_quant(model, options)
        profiler = enable_profiling(
            model, sync_cuda=(device.type == "cuda")
        )
        with torch.no_grad():
            _, cache = _model_forward(model, prefill_ids, None)
        profiler.count_step(
            "prefill", tokens=int(args.batch_size * args.prefill_length)
        )
        prefill_snapshot = profiler.snapshot()
        profiler.reset()
        with torch.no_grad():
            for step in range(int(args.warmup_steps) + profile_steps):
                if step >= int(args.warmup_steps):
                    profiler.count_step("decode", tokens=int(args.batch_size))
                _, cache = _model_forward(model, decode_ids[step], cache)
        decode_snapshot = profiler.snapshot()
        disable_profiling(model)
        disable_fake_quant(model)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        profile_steps = 0

    return {
        "outputs_cpu": outputs_cpu,
        "seconds": seconds,
        "timed_steps": int(args.decode_steps),
        "peak_mem_gb": peak_total,
        "peak_mem_decode_gb": peak_decode,
        "state_digest": state_digest,
        "state_value_digest": state_value_digest,
        "logical_cache_bytes": logical_bytes,
        "profile": decode_snapshot,
        "prefill_profile": prefill_snapshot,
        "profile_steps": profile_steps,
    }


def _run_model(args, controls: Sequence[str], device):
    model = _load_model(args, device)
    prefill_ids, decode_ids = _make_model_inputs(args, model, device)
    reference_key = "dense_dequant" if "dense_dequant" in controls else controls[0]
    reference_outputs = None
    reference_state = None
    records_by_control: Dict[str, Dict[str, object]] = {}
    ordered = [reference_key] + [key for key in controls if key != reference_key]

    for key in ordered:
        _log(f"model control={key}")
        result = _run_model_control(
            model, args, prefill_ids, decode_ids, key, device
        )
        outputs = result["outputs_cpu"]
        if key == reference_key:
            reference_outputs = outputs
            reference_state = result["state_digest"]
        diff = None
        if reference_outputs is not None and outputs.numel():
            diff = float(
                (outputs.float() - reference_outputs.float()).abs().max()
            )
        seconds = float(result["seconds"])
        timed_steps = int(result["timed_steps"])
        tokens = timed_steps * int(args.batch_size)
        state_digest = result["state_digest"]
        state_matches = (
            None
            if state_digest is None or reference_state is None
            else state_digest == reference_state
        )
        records_by_control[key] = {
            "control": key,
            "backend": _backend_for(key, args),
            "timed_steps": timed_steps,
            "tokens": tokens,
            "output_length": int(args.prefill_length)
            + int(args.warmup_steps)
            + int(args.decode_steps),
            "seconds": seconds,
            "ms_per_step": 1000.0 * seconds / timed_steps if timed_steps else None,
            "tokens_per_s": tokens / seconds if seconds > 0 else None,
            "peak_mem_gb": result["peak_mem_gb"],
            "peak_mem_decode_gb": result["peak_mem_decode_gb"],
            "output_max_abs_diff": diff,
            "output_diff_reference": reference_key,
            "output_comparable": key != "kivi_default",
            "state_digest": state_digest,
            "state_value_digest": result["state_value_digest"],
            "state_matches_reference": state_matches,
            "logical_cache_bytes": result["logical_cache_bytes"],
            "profile": result["profile"],
            "prefill_profile": result["prefill_profile"],
            "profile_steps": result["profile_steps"],
        }
        _log(
            f"  {key}: seconds={seconds:.3f} ms/step={records_by_control[key]['ms_per_step']} "
            f"tokens/s={records_by_control[key]['tokens_per_s']} "
            f"max_diff={diff} state={state_digest}"
        )
        if key != reference_key:
            del outputs
    return [records_by_control[key] for key in controls]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "M6 profiling and fused segmented decode kernel prototype benchmark."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model_name_or_path",
        default=None,
        help="Run the real-model harness with this model; omit for synthetic mode.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Force the synthetic stub harness (default when no model is given).",
    )
    from utils.device_utils import add_device_argument

    add_device_argument(parser)
    parser.add_argument("--cache_dir", default=None)
    from utils.modelscope_hub import add_model_source_argument

    add_model_source_argument(parser)
    parser.add_argument("--k_bits", type=int, default=2, choices=(2, 4, 8))
    parser.add_argument("--v_bits", type=int, default=2, choices=(2, 4, 8))
    parser.add_argument("--group_size", type=int, default=32)
    parser.add_argument("--residual_length", type=int, default=128)
    parser.add_argument("--prefill_length", type=int, default=512)
    parser.add_argument("--decode_steps", type=int, default=128)
    parser.add_argument(
        "--profile_steps",
        type=int,
        default=32,
        help="Timed decode steps in the profiling pass (0 = decode_steps).",
    )
    parser.add_argument("--warmup_steps", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--slots_per_layer", type=int, default=10)
    parser.add_argument("--force_prefix", type=int, default=0)
    parser.add_argument(
        "--selection",
        default="attention",
        choices=("attention", "fixed_window", "first", "random"),
    )
    parser.add_argument("--query_fraction", type=float, default=0.25)
    parser.add_argument(
        "--kernel_backend",
        default="torch",
        choices=("torch", "triton"),
        help="Backend for the segmented_kernel control.",
    )
    parser.add_argument("--block_size", type=int, default=64)
    parser.add_argument("--triton_block_n", type=int, default=32)
    parser.add_argument(
        "--controls",
        default="all",
        help="'all' or comma-separated subset of dense_dequant,logical_dual_pool,"
        "segmented_kernel (model mode also allows kivi_default).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="Output-equivalence tolerance (default 1e-3 synthetic, 0.1 model).",
    )
    parser.add_argument("--json_out", default=None)
    parser.add_argument("--md_out", default=None)
    parser.add_argument("--csv_out", default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.model_name_or_path and args.synthetic:
        raise SystemExit("--model_name_or_path and --synthetic are mutually exclusive")
    if args.prefill_length < 1 or args.decode_steps < 1:
        raise SystemExit("--prefill_length and --decode_steps must be >= 1")
    if args.residual_length % args.group_size != 0:
        raise SystemExit("--residual_length must be a multiple of --group_size")
    if args.slots_per_layer < 0 or args.force_prefix < 0:
        raise SystemExit("--slots_per_layer and --force_prefix must be >= 0")
    if args.profile_steps == 0:
        args.profile_steps = int(args.decode_steps)
    if args.profile_steps < 1 or args.profile_steps > int(args.decode_steps):
        raise SystemExit(
            "--profile_steps must be in [1, --decode_steps] (or 0 for all)"
        )
    if args.triton_block_n < 1 or args.block_size < 1:
        raise SystemExit("--triton_block_n and --block_size must be >= 1")

    from utils.device_utils import resolve_device

    device = resolve_device(args.device)
    if device.type == "cuda" and device.index is not None:
        device = torch.device(f"cuda:{device.index}")
    mode = "model" if args.model_name_or_path else "synthetic"
    available = MODEL_CONTROLS if mode == "model" else SYNTHETIC_CONTROLS
    controls = _parse_controls(args.controls, available)
    if args.kernel_backend == "triton" and "segmented_kernel" in controls:
        if device.type != "cuda":
            raise SystemExit("--kernel_backend triton requires a CUDA --device")
        from kivi_sink.triton_segmented import HAS_TRITON

        if not HAS_TRITON:
            raise SystemExit(
                "--kernel_backend triton requested but Triton is not installed"
            )
    tolerance = (
        args.tolerance
        if args.tolerance is not None
        else (1e-3 if mode == "synthetic" else 0.1)
    )
    if mode == "synthetic":
        if 64 % int(args.group_size) != 0:
            raise SystemExit(
                "synthetic stub head_dim=64 requires --group_size to divide 64"
            )
        records = _run_synthetic(args, controls, device)
        num_layers = 1
    else:
        records = _run_model(args, controls, device)
        num_layers = None

    config = {
        "mode": mode,
        "model": args.model_name_or_path,
        "device": str(device),
        "dtype": "float32" if mode == "synthetic" else "float16",
        "k_bits": int(args.k_bits),
        "v_bits": int(args.v_bits),
        "group_size": int(args.group_size),
        "residual_length": int(args.residual_length),
        "prefill_length": int(args.prefill_length),
        "decode_steps": int(args.decode_steps),
        "warmup_steps": int(args.warmup_steps),
        "profile_steps": int(args.profile_steps),
        "batch_size": int(args.batch_size),
        "slots_per_layer": int(args.slots_per_layer),
        "force_prefix": int(args.force_prefix),
        "selection": args.selection,
        "query_fraction": float(args.query_fraction),
        "kernel_backend": args.kernel_backend,
        "block_size": int(args.block_size),
        "triton_block_n": int(args.triton_block_n),
        "seed": int(args.seed),
        "num_layers": num_layers,
    }
    summary = build_summary(config, records, tolerance=float(tolerance))
    out_root = Path("results/sink/m6")
    json_path = (
        Path(args.json_out) if args.json_out else out_root / f"profile_{mode}.json"
    )
    md_path = Path(args.md_out) if args.md_out else out_root / f"profile_{mode}.md"
    csv_path = (
        Path(args.csv_out) if args.csv_out else out_root / f"profile_{mode}.csv"
    )
    write_summary_json(summary, json_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown(summary), encoding="utf-8")
    write_summary_csv(summary, csv_path)
    print(render_markdown(summary))
    _log(f"wrote {json_path}, {md_path}, {csv_path}")
    return 0 if summary["all_acceptance_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
