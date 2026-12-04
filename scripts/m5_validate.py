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

from kivi_sink.memory_accounting import collect_dual_pool_memory  # noqa: E402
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
    parser.add_argument("--dtype", default="float32", choices=("float32", "float16"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--json-out", default=None)
    return parser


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


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    if args.residual_length % args.group_size != 0:
        raise SystemExit("--residual-length must be a multiple of --group-size")
    if args.budget > args.seq_len:
        raise SystemExit("--budget must not exceed --seq-len")

    device = torch.device(args.device)
    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    torch.manual_seed(args.seed)

    base = _StubAttention(
        group_size=args.group_size,
        residual_length=args.residual_length,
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

    stub_model = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=dual)])
    )
    memory = collect_dual_pool_memory(stub_model)
    report = {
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
            "residual_length": args.residual_length,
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
        "dual_pool_memory": memory,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.json_out:
        target = Path(args.json_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"[m5] wrote {target}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
