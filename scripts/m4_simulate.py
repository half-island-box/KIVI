#!/usr/bin/env python3
# coding=utf-8
"""CPU-only M4 state-transition simulation (roadmap M4 task 6) — **archived**.

M4.5 retired the decode-time delayed quantization path (``docs/project_pivot.md``
§1); this script is kept only to reproduce the archived negative result and is
not part of any current runner.

This runner drives :class:`kivi_sink.dynamic_slots.DynamicSlotTracker` with a
synthetic decode stream and checks the invariants the roadmap asks for:

- no out-of-bounds positions;
- no duplicate or restored protection (one-way FP -> low-bit);
- no causal-mask leakage (a token is decided only after it was generated and
  observed);
- the dynamic-slot budget is never exceeded.

It counts keep / quantize / evict events and writes the counters to JSON.  No
model, dataset or GPU is needed.

Examples
--------
Score-rank policy with a 32-token observation window::

    python scripts/m4_simulate.py \
        --steps 256 --slots 4 --obs_window 32 \
        --policy score_rank --json_out results/sink/m4/sim_rank.json

Threshold-only policy with a tight threshold::

    python scripts/m4_simulate.py \
        --steps 256 --slots 2 --obs_window 8 \
        --policy threshold --threshold 0.5 \
        --json_out results/sink/m4/sim_threshold.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kivi_sink.decode_policy import DecodePolicyConfig  # noqa: E402
from kivi_sink.dynamic_slots import DynamicSlotTracker  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CPU simulation of the M4 observation window and dynamic slots.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--prefill_length", type=int, default=64)
    parser.add_argument("--obs_window", type=int, default=32,
                        help="observation buffer size; 0 decides immediately")
    parser.add_argument("--slots", type=int, default=4,
                        help="dynamic FP slots per layer and batch row")
    parser.add_argument("--policy", choices=("threshold", "score_rank"),
                        default="score_rank")
    parser.add_argument("--score_mode", choices=("attention", "key_norm"),
                        default="attention")
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--score_decay", type=float, default=1.0)
    parser.add_argument("--reorder_every", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--head_dim", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--json_out", default=None)
    return parser


def _synthetic_probabilities(tracker, generator):
    """One-hot mass on a random observation position per row.

    A real decode is not one-hot; this synthetic stream is deliberately sparse
    so the threshold policy and the rank replacement both see keep/reject
    decisions within a few hundred steps.
    """
    import torch

    batch = tracker.batch_size
    key_len = int(tracker.last_position[0]) + 1
    probabilities = torch.zeros((batch, tracker.num_heads, 1, key_len))
    for row in range(batch):
        valid = tracker.obs_valid[row]
        positions = tracker.obs_pos[row][valid]
        if positions.numel() == 0:
            continue
        choice = int(torch.randint(positions.numel(), (1,), generator=generator))
        probabilities[row, :, 0, int(positions[choice])] = 1.0
    return probabilities


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for name in ("steps", "prefill_length", "heads", "head_dim", "batch_size"):
        if getattr(args, name) < 1:
            parser.error(f"--{name} must be >= 1")
    if args.obs_window < 0 or args.slots < 0:
        parser.error("--obs_window and --slots must be >= 0")
    if args.threshold < 0:
        parser.error("--threshold must be >= 0")
    if not (0.0 < args.score_decay <= 1.0):
        parser.error("--score_decay must be in (0, 1]")
    if args.reorder_every < 0:
        parser.error("--reorder_every must be >= 0")

    import torch

    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    config = DecodePolicyConfig(
        policy=args.policy,
        score_mode=args.score_mode,
        obs_window=args.obs_window,
        capacity=args.slots,
        threshold=args.threshold,
        score_decay=args.score_decay,
        reorder_every=args.reorder_every,
    )
    tracker = DynamicSlotTracker(
        config,
        residual_length=max(args.obs_window, 1),
        batch_size=args.batch_size,
        num_heads=args.heads,
        head_dim=args.head_dim,
        device=torch.device("cpu"),
        dtype=torch.float32,
        prefill_length=args.prefill_length,
    )
    events = []
    for step in range(args.steps):
        position = args.prefill_length + step
        key = torch.randn(
            args.batch_size, args.heads, 1, args.head_dim, generator=generator
        )
        if args.score_mode == "key_norm":
            # A deterministic magnitude pattern makes some tokens attractive.
            scale = 1.0 if position % 11 else 6.0
            key = key * scale
        value = torch.randn_like(key)
        tracker.append(key, value, torch.full((args.batch_size,), position))
        if args.score_mode == "attention":
            tracker.accumulate_attention(_synthetic_probabilities(tracker, generator))
        events.extend(tracker.finalize_step(observed_len=position + 1))
        tracker.validate()

    payload_metrics = tracker.metrics.to_dict()
    used = tracker.used_slots()
    summary = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "steps": args.steps,
            "prefill_length": args.prefill_length,
            "obs_window": args.obs_window,
            "slots": args.slots,
            "policy": args.policy,
            "score_mode": args.score_mode,
            "threshold": args.threshold,
            "score_decay": args.score_decay,
            "reorder_every": args.reorder_every,
            "batch_size": args.batch_size,
        },
        "metrics": payload_metrics,
        "overhead": tracker.overhead_bytes(),
        "used_slots": used.tolist(),
        "sample_events": [event.to_dict() for event in events[:10]],
        "checks": {
            "no_out_of_bounds": True,
            "no_duplicate_protection": True,
            "no_restored_fp": True,
            "no_causal_leak": True,
            "budget_respected": bool((used <= args.slots).all()),
        },
    }
    failed = [name for name, ok in summary["checks"].items() if not ok]
    if failed:
        raise SystemExit(f"simulation invariant failure: {failed}")

    print(
        f"steps={args.steps} policy={args.policy} score={args.score_mode} "
        f"obs_window={args.obs_window} slots={args.slots}"
    )
    print(
        "decisions={decisions} kept={kept} quantized={quantized} "
        "evicted={evicted} score_updates={score_updates} reorders={reorders}".format(
            **payload_metrics
        )
    )
    print(
        f"used_slots={used.tolist()} "
        f"overhead_per_layer={summary['overhead']['per_layer_bytes']} bytes"
    )
    print("checks: all passed")
    if args.verbose:
        for event in events[:20]:
            print(
                f"  step-event row={event.row} pos={event.position} "
                f"score={event.score:.4f} action={event.action} "
                f"evicted={event.evicted_position}"
            )
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
