# coding=utf-8
"""E4 residual-window control: run naming and paired comparison (M4.5).

E4 asks whether a large residual window (``R=1024``, no protection) beats the
M3/M4.5 protection setup (``R=128`` + 320 protected slots, multi_news 27.28).
This module is pure Python so the statistics can be unit-tested on CPU:

- :func:`run_name` reproduces ``m4_longbench._run_name`` for the reference row;
- :func:`paired_summary` computes the per-sample delta (protected − residual),
  a bootstrap CI, win/loss/tie counts and a two-sided sign-test p-value;
- :func:`render_markdown` renders the E4 report.
"""

from __future__ import annotations

import math
import random
from typing import Dict, Optional, Sequence

__all__ = [
    "paired_summary",
    "render_markdown",
    "run_name",
    "sign_test_p_value",
]

SCHEMA_VERSION = 1


def run_name(
    model_name_or_path: str,
    *,
    mode: str = "kivi_default",
    bits: int = 2,
    group_size: int = 32,
    max_length: int = 4096,
    residual_length: int = 1024,
    run_suffix: Optional[str] = "m45-r1024",
) -> str:
    """The ``pred/`` directory name produced by ``m4_longbench.py``."""
    model = model_name_or_path.split("/")[-1]
    suffix = (
        f"{run_suffix}-{mode}" if run_suffix else f"m4-{mode}"
    )
    return (
        f"{model}_{suffix}_{max_length}_{bits}bits_"
        f"group{group_size}_residual{residual_length}"
    )


def sign_test_p_value(wins: int, losses: int) -> float:
    """Two-sided exact binomial sign test (ties excluded)."""
    n = int(wins) + int(losses)
    if n == 0:
        return 1.0
    k = min(int(wins), int(losses))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2 ** n)
    return min(1.0, 2.0 * tail)


def paired_summary(
    protected: Sequence[float],
    residual: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 0,
    ci: float = 0.95,
    margin: float = 0.0,
) -> Dict[str, object]:
    """Paired comparison of two per-sample score vectors.

    Scores use the same scale as the caller (the runner passes 0–100).
    ``delta = protected - residual``; positive favours protection.
    """
    if len(protected) != len(residual):
        raise ValueError(
            f"score vectors differ in length: {len(protected)} vs {len(residual)}"
        )
    if not protected:
        raise ValueError("score vectors must not be empty")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci}")

    diffs = [float(p) - float(r) for p, r in zip(protected, residual)]
    n = len(diffs)
    mean_delta = sum(diffs) / n
    wins = sum(1 for value in diffs if value > 1e-12)
    losses = sum(1 for value in diffs if value < -1e-12)
    ties = n - wins - losses

    rng = random.Random(int(seed))
    boot = []
    for _ in range(int(n_boot)):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot.append(sum(sample) / n)
    boot.sort()
    alpha = (1.0 - ci) / 2.0
    low = boot[min(n_boot - 1, int(alpha * (n_boot - 1)))]
    high = boot[
        min(n_boot - 1, int(math.ceil((1.0 - alpha) * (n_boot - 1))))
    ]
    median = sorted(diffs)[n // 2] if n % 2 else (
        sorted(diffs)[n // 2 - 1] + sorted(diffs)[n // 2]
    ) / 2.0
    p_value = sign_test_p_value(wins, losses)
    protected_mean = sum(float(v) for v in protected) / n
    residual_mean = sum(float(v) for v in residual) / n

    return {
        "samples": n,
        "protected_mean": protected_mean,
        "residual_mean": residual_mean,
        "mean_delta": mean_delta,
        "median_delta": median,
        "ci": ci,
        "ci_low": low,
        "ci_high": high,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "sign_test_p": p_value,
        "margin": float(margin),
        "non_inferior": bool(mean_delta >= -float(margin) and low >= -float(margin)),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def render_markdown(payload: Dict[str, object]) -> str:
    config = payload.get("config", {})
    stats = payload["paired"]
    lines = [
        "# E4: large residual window vs protected prefill",
        "",
        f"- protected: `{config.get('protected_pred')}` (`{config.get('protected_label', 'R=128 + 320 protection')}`)",
        f"- residual:  `{config.get('residual_pred')}` (`{config.get('residual_label', 'R=1024, no protection')}`)",
        f"- task: {config.get('task')}, samples: {stats['samples']}",
        f"- bootstrap: {stats['n_boot']} draws, seed {stats['seed']}, {stats['ci']:.0%} CI",
        "",
        "| metric | value |",
        "| --- | ---: |",
        f"| protected mean | {stats['protected_mean']:.2f} |",
        f"| residual mean | {stats['residual_mean']:.2f} |",
        f"| mean Δ (protected − residual) | {stats['mean_delta']:+.2f} |",
        f"| median Δ | {stats['median_delta']:+.2f} |",
        f"| {stats['ci']:.0%} CI | [{stats['ci_low']:+.2f}, {stats['ci_high']:+.2f}] |",
        f"| wins / losses / ties | {stats['wins']} / {stats['losses']} / {stats['ties']} |",
        f"| sign-test p | {stats['sign_test_p']:.3f} |",
        f"| non-inferior at margin {stats['margin']:+.2f} | "
        f"{'yes' if stats['non_inferior'] else 'NO'} |",
        "",
        "Verdict: the protection row is non-inferior to the large residual window "
        "when `mean Δ >= -margin` and the CI lower bound stays above `-margin`.",
        "",
    ]
    return "\n".join(lines)
