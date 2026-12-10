#!/usr/bin/env python3
# coding=utf-8
"""CPU/GPU correctness harness for the M5 logical dual-pool cache.

The script builds two identical stub attention layers, runs the M2 fake-quant
prototype on one and the M5 dual-pool path on the other, and compares every
prefill/decode output.  It also validates the three-segment partition after
every step and prints the logical memory accounting.

No model weights or datasets are needed, so this is the cheapest reproducible
check for M5::

    python scripts/m5_validate.py
    python scripts/m5_validate.py --seq-len 64 --steps 32 --budget 8
    python scripts/m5_validate.py --json-out results/sink/m5/validate.json

E5 adds a residual-length scan.  Every ``R`` runs the same dense-vs-dual
harness, validates the three-segment partition and the logical ledger, and
checks that a disabled (empty) dynamic overlay is a read-only no-op::

    python scripts/m5_validate.py --residual-lengths 32,128,256 \
        --seq-len 512 --steps 64 --budget 32 \
        --json-out results/sink/m5/e5_residual_scan.json

The scan payload contains one case per ``R`` plus a summary table; a single
``--residual-length`` keeps the original flat report.

The script is CPU-first.  ``--device`` can move the tensors to a GPU, but this
is still a *prototype* correctness check, not an efficiency benchmark.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kivi_sink.dual_pool_cache import DynamicOverlay  # noqa: E402
from kivi_sink.memory_accounting import (  # noqa: E402
    actual_tensor_bytes,
    collect_dual_pool_memory,
    dual_pool_memory,
)
from kivi_sink.prototype import (  # noqa: E402
    LayerOptions,
    fake_quant_attention_forward,
)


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
        hidden_size: int = 32,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        head_dim: int = 8,
        group_size: int = 8,
        residual_length: int = 8,
        bits: int = 2,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        super().__init__()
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
        self.k_bits = bits
        self.v_bits = bits
        self.group_size = group_size
        self.residual_length = residual_length
        self.m2_options = LayerOptions()
        self.to(device)

    def forward(self, *args, **kwargs):
        raise RuntimeError(
            "the M5 harness calls fake_quant_attention_forward directly"
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate the M5 logical dual-pool cache against the dense "
        "fake-quant prototype.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--budget", type=int, default=5,
                        help="protected tokens per layer")
    parser.add_argument("--force-prefix", type=int, default=0)
    parser.add_argument("--selection", default="fixed_window",
                        choices=("attention", "fixed_window", "first", "random"))
    parser.add_argument("--selection-offset", type=int, default=0)
    parser.add_argument("--k-bits", type=int, default=2, choices=(2, 4, 8))
    parser.add_argument("--v-bits", type=int, default=2, choices=(2, 4, 8))
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--residual-length", type=int, default=8)
    parser.add_argument(
        "--residual-lengths",
        default=None,
        help="comma-separated R scan for E5 (overrides --residual-length)",
    )
    parser.add_argument("--dtype", default="float32", choices=("float32", "float16"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--json-out", default=None)
    return parser


def _residual_values(args) -> list:
    """Resolve the single R or the E5 scan list, validating each value."""
    if args.residual_lengths:
        raw = [piece for piece in str(args.residual_lengths).split(",") if piece.strip()]
        values = [int(piece) for piece in raw]
    else:
        values = [int(args.residual_length)]
    if not values:
        raise SystemExit("--residual-lengths selected nothing")
    if len(values) != len(set(values)):
        raise SystemExit("--residual-lengths contains duplicate values")
    for value in values:
        if value <= 0:
            raise SystemExit(f"residual length must be positive, got {value}")
        if value % args.group_size != 0:
            raise SystemExit(
                f"residual length {value} must be a multiple of the group size "
                f"{args.group_size}"
            )
    return values


def _run_prefill(attention, hidden, position_ids):
    with torch.no_grad():
        return fake_quant_attention_forward(
            attention, hidden, position_ids=position_ids, use_cache=True
        )


def _run_decode(attention, hidden, position_ids, cache):
    with torch.no_grad():
        return fake_quant_attention_forward(
            attention,
            hidden,
            position_ids=position_ids,
            past_key_value=cache,
            use_cache=True,
        )


def _partition_report(cache) -> dict:
    """Explicit three-segment counts plus the invariants E5 checks per R."""
    length = int(cache.length)
    batch = int(cache.batch_size)
    k_recent = 0 if cache.k_recent is None else int(cache.k_recent.shape[2])
    v_recent = 0 if cache.v_recent is None else int(cache.v_recent.shape[2])
    k_quant = sum(int(row.num_tokens) for row in cache.k_rows)
    v_quant = sum(int(row.num_tokens) for row in cache.v_rows)
    k_fp = sum(int(row.num_tokens) for row in cache.k_fp)
    v_fp = sum(int(row.num_tokens) for row in cache.v_fp)
    checks = {
        "k_recent_matches_quant_len": k_recent == length - int(cache.quant_len_k),
        "v_recent_matches_quant_len": v_recent == length - int(cache.quant_len_v),
        "k_partition_complete": k_quant + k_fp + k_recent * batch == length * batch,
        "v_partition_complete": v_quant + v_fp + v_recent * batch == length * batch,
        "k_recent_within_r": 0 <= k_recent <= int(cache.residual_length),
        "v_recent_within_r": 0 <= v_recent <= int(cache.residual_length),
        "residual_length_matches": int(cache.residual_length) > 0,
    }
    return {
        "length": length,
        "batch_size": batch,
        "residual_length": int(cache.residual_length),
        "k_quant_len": int(cache.quant_len_k),
        "v_quant_len": int(cache.quant_len_v),
        "k_quant_tokens": k_quant,
        "v_quant_tokens": v_quant,
        "k_fp_tokens": k_fp,
        "v_fp_tokens": v_fp,
        "k_recent_tokens": k_recent,
        "v_recent_tokens": v_recent,
        "checks": checks,
        "ok": all(checks.values()),
    }


def _empty_overlay(cache) -> DynamicOverlay:
    """A zero-capacity overlay: the retired M4 path, explicitly disabled."""
    positions = torch.empty(
        (cache.batch_size, 0), dtype=torch.long, device=cache.device
    )
    mask = torch.zeros(
        (cache.batch_size, 0), dtype=torch.bool, device=cache.device
    )
    shape = (cache.batch_size, cache.num_heads, 0, cache.head_dim)
    key = torch.zeros(shape, dtype=cache.dtype, device=cache.device)
    value = torch.zeros(shape, dtype=cache.value_dtype, device=cache.device)
    return DynamicOverlay(positions=positions, mask=mask, key=key, value=value)


def _dynamic_overlay_report(cache) -> dict:
    """An empty overlay must not change the three segments."""
    baseline = cache.segments()
    disabled = cache.segments(dynamic=_empty_overlay(cache))
    same = True
    for field in ("k_fp", "k_quant", "v_fp", "v_quant"):
        left = getattr(baseline, field)
        right = getattr(disabled, field)
        same = same and torch.equal(left.values, right.values)
        same = same and torch.equal(left.positions, right.positions)
        same = same and torch.equal(left.mask, right.mask)
    return {"empty_overlay_noop": bool(same)}


def _ledger_report(cache) -> dict:
    """Logical ledger split: FP (P + recent), quantised, metadata."""
    memory = dual_pool_memory(cache)
    checks = {
        "fp_quant_metadata_total": (
            int(memory["fp_bytes"])
            + int(memory["quant_bytes"])
            + int(memory["metadata_bytes"])
            == int(memory["total_bytes"])
        ),
        "tensor_bytes_match": actual_tensor_bytes(cache)
        == int(memory["tensor_bytes"]),
        "effective_bits_positive": float(memory["effective_bits_per_token"]) > 0.0,
    }
    return {"memory": memory, "checks": checks, "ok": all(checks.values())}


def _run_case(args, residual_length: int, device: torch.device, dtype) -> dict:
    """Run one dense-vs-dual case at a fixed residual length."""
    torch.manual_seed(args.seed)
    base = _StubAttention(
        group_size=args.group_size,
        residual_length=residual_length,
        bits=args.k_bits,
        device=device,
    ).to(dtype)
    dense = copy.deepcopy(base)
    dual = copy.deepcopy(base)
    kwargs = dict(
        budget=args.budget,
        force_prefix=args.force_prefix,
        mode=args.selection,
        offset=args.selection_offset,
        query_fraction=0.25,
    )
    dense.m2_options = LayerOptions(dual_pool=False, **kwargs)
    dual.m2_options = LayerOptions(dual_pool=True, **kwargs)
    assert args.k_bits == args.v_bits, "the stub uses one bit width for K and V"

    generator = torch.Generator(device=device).manual_seed(args.seed)
    hidden = torch.randn(
        (1, args.seq_len, base.hidden_size),
        generator=generator,
        device=device,
        dtype=dtype,
    )
    position_ids = torch.arange(args.seq_len, device=device).unsqueeze(0)

    dense_output, _, dense_cache = _run_prefill(dense, hidden, position_ids)
    dual_output, _, dual_cache = _run_prefill(dual, hidden, position_ids)
    max_error = float((dense_output.float() - dual_output.float()).abs().max())
    failures = [] if max_error <= args.tolerance else ["prefill"]
    if dual.m5_cache is None:
        raise SystemExit("dual-pool cache was not built")
    dual.m5_cache.validate()
    prefill_partition = _partition_report(dual.m5_cache)
    if not prefill_partition["ok"]:
        failures.append("prefill partition")

    step_errors = []
    for step in range(args.steps):
        hidden = torch.randn(
            (1, 1, base.hidden_size),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        position_ids = torch.full(
            (1, 1), dual_cache[-1], dtype=torch.long, device=device
        )
        dense_output, _, dense_cache = _run_decode(
            dense, hidden, position_ids, dense_cache
        )
        dual_output, _, dual_cache = _run_decode(
            dual, hidden, position_ids, dual_cache
        )
        error = float((dense_output.float() - dual_output.float()).abs().max())
        step_errors.append(error)
        if error > args.tolerance:
            failures.append(f"decode step {step} error={error:.3e}")
        dual.m5_cache.validate()

    cache = dual.m5_cache
    partition = _partition_report(cache)
    ledger = _ledger_report(cache)
    overlay = _dynamic_overlay_report(cache)
    if not partition["ok"]:
        failures.append("final partition")
    if not ledger["ok"]:
        failures.append("memory ledger")
    if not overlay["empty_overlay_noop"]:
        failures.append("dynamic overlay no-op")

    stub_model = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=dual)])
    )
    memory = collect_dual_pool_memory(stub_model)
    return {
        "config": {
            "seq_len": args.seq_len,
            "steps": args.steps,
            "budget": args.budget,
            "force_prefix": args.force_prefix,
            "selection": args.selection,
            "selection_offset": args.selection_offset,
            "k_bits": args.k_bits,
            "v_bits": args.v_bits,
            "group_size": args.group_size,
            "residual_length": residual_length,
            "dtype": args.dtype,
            "device": str(device),
            "seed": args.seed,
            "tolerance": args.tolerance,
        },
        "prefill_max_abs_error": max_error,
        "decode_max_abs_error": max(step_errors) if step_errors else None,
        "decode_step_errors": step_errors,
        "cache_length": int(dual_cache[-1]),
        "passed": not failures,
        "failures": failures,
        "prefill_partition": prefill_partition,
        "partition": partition,
        "ledger": ledger,
        "dynamic_overlay": overlay,
        "dual_pool_memory": memory,
    }


def _scan_summary(cases) -> dict:
    recent = {}
    bits = {}
    total_bytes = {}
    for case in cases:
        key = str(case["config"]["residual_length"])
        recent[key] = {
            "k": case["partition"]["k_recent_tokens"],
            "v": case["partition"]["v_recent_tokens"],
        }
        bits[key] = case["ledger"]["memory"]["effective_bits_per_token"]
        total_bytes[key] = case["ledger"]["memory"]["total_bytes"]
    return {
        "all_passed": all(case["passed"] for case in cases),
        "residual_lengths": [case["config"]["residual_length"] for case in cases],
        "max_prefill_abs_error": max(
            case["prefill_max_abs_error"] for case in cases
        ),
        "max_decode_abs_error": max(
            case["decode_max_abs_error"] or 0.0 for case in cases
        ),
        "partition_ok": all(case["partition"]["ok"] for case in cases),
        "ledger_ok": all(case["ledger"]["ok"] for case in cases),
        "dynamic_overlay_stable": all(
            case["dynamic_overlay"]["empty_overlay_noop"] for case in cases
        ),
        "recent_tokens": recent,
        "effective_bits_per_token": bits,
        "total_bytes": total_bytes,
    }


def _print_scan(cases, summary) -> None:
    print("[m5] residual-length scan")
    header = (
        f"{'R':>6}  {'prefill_err':>12}  {'decode_err':>12}  "
        f"{'k_recent':>8}  {'v_recent':>8}  {'partition':>9}  "
        f"{'ledger':>6}  {'dyn_noop':>8}  {'bits/token':>10}"
    )
    print(header)
    for case in cases:
        config = case["config"]
        partition = case["partition"]
        print(
            f"{config['residual_length']:>6}  "
            f"{case['prefill_max_abs_error']:>12.3e}  "
            f"{(case['decode_max_abs_error'] or 0.0):>12.3e}  "
            f"{partition['k_recent_tokens']:>8}  "
            f"{partition['v_recent_tokens']:>8}  "
            f"{str(partition['ok']):>9}  "
            f"{str(case['ledger']['ok']):>6}  "
            f"{str(case['dynamic_overlay']['empty_overlay_noop']):>8}  "
            f"{case['ledger']['memory']['effective_bits_per_token']:>10.2f}"
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    residual_values = _residual_values(args)
    if args.budget > args.seq_len:
        raise SystemExit("--budget must not exceed --seq-len")

    device = torch.device(args.device)
    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    cases = [
        _run_case(args, residual_length, device, dtype)
        for residual_length in residual_values
    ]

    if len(cases) == 1:
        report = cases[0]
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        summary = _scan_summary(cases)
        report = {
            "schema_version": 1,
            "scan": {
                "residual_lengths": residual_values,
                "group_size": args.group_size,
                "seq_len": args.seq_len,
                "steps": args.steps,
                "budget": args.budget,
                "force_prefix": args.force_prefix,
                "selection": args.selection,
                "tolerance": args.tolerance,
            },
            "cases": cases,
            "summary": summary,
        }
        _print_scan(cases, summary)

    if args.json_out:
        target = Path(args.json_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"[m5] wrote {target}")
    return 0 if all(case["passed"] for case in cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
