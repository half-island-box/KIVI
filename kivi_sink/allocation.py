# coding=utf-8
"""Layer-wise protection budget allocation (M2).

Given per-layer scores (attention-only ``A_l``, quant-error-only ``E_l`` or a
combination) and a total number of FP-protected slots, allocate an integer
``P_l`` per layer with the largest-remainder method, then split each ``P_l``
into static ``S_l`` and dynamic ``D_l`` slots.

Strategies (``docs/KV Cache量化优化.md`` §4.5 and roadmap M2):

``uniform``
    每层相同预算
``attention``
    sink score越高，保护越多
``quant_error``
    量化误差越大，保护越多
``combined``
    sink score + quant_error
``reverse``
    低依赖层反而多给
``random``
    随机保护基线

The allocator never spends more or fewer slots than requested and always
respects ``p_min <= P_l <= p_max``.  All strategies therefore share the same
effective FP byte budget (see :func:`kivi_sink.config.fp_byte_budget`).
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import torch

from kivi_sink.config import BudgetPlan

__all__ = [
    "build_plan",
    "component_scores",
    "largest_remainder",
    "normalize_component",
    "split_slots",
]

# 输入清洗
def _as_scores(values: Sequence[float], name: str, expected: Optional[int] = None) -> torch.Tensor:
    tensor = torch.as_tensor(values, dtype=torch.float32).reshape(-1)
    if tensor.numel() == 0:
        raise ValueError(f"{name} must not be empty")
    if expected is not None and tensor.numel() != expected:
        raise ValueError(
            f"{name} has {tensor.numel()} entries, expected {expected}"
        )
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")
    if (tensor < 0).any():
        raise ValueError(f"{name} must be non-negative")
    return tensor

# 归一化分数向量
def normalize_component(values: Sequence[float], name: str) -> torch.Tensor:
    """Scale a score vector to mean 1 (uniform when the mean is zero)."""
    tensor = _as_scores(values, name)
    mean = float(tensor.mean())
    if mean <= 0.0:
        return torch.ones_like(tensor)
    return tensor / mean

# 将total个槽位，按照scores比例分配给num_layers个层，
# 保证每层分配的槽位数在[p_min, p_max]范围内
def largest_remainder(
    scores: Sequence[float],
    total: int,
    p_min: int = 1,
    p_max: Optional[int] = None,
) -> List[int]:
    """Integer allocation of ``total`` slots proportional to ``scores``.

    Args:
        scores: non-negative per-layer weights.
        total: total number of slots (``sum(result) == total``).
        p_min: minimum slots per layer (use 0 for an unprotected baseline).
        p_max: optional maximum slots per layer.

    Returns:
        A list of ``len(scores)`` integers.
    """

    # 输入验证
    weights = _as_scores(scores, "scores")
    num_layers = weights.numel()
    if not isinstance(total, int) or isinstance(total, bool) or total < 0:
        raise ValueError(f"total must be a non-negative int, got {total}")
    if not isinstance(p_min, int) or isinstance(p_min, bool) or p_min < 0:
        raise ValueError(f"p_min must be a non-negative int, got {p_min}")
    if p_max is not None:
        if not isinstance(p_max, int) or isinstance(p_max, bool) or p_max < p_min:
            raise ValueError(f"p_max must be an int >= p_min, got {p_max}")
        if total > num_layers * p_max:
            raise ValueError(
                f"total={total} exceeds num_layers*p_max="
                f"{num_layers * p_max}"
            )
    if total < num_layers * p_min:
        raise ValueError(
            f"total={total} is below num_layers*p_min={num_layers * p_min}"
        )
    if total == 0:
        return [0] * num_layers

    # 理想比例和初始取整
    if float(weights.sum()) <= 0.0:
        weights = torch.ones_like(weights)
    raw = total * weights / weights.sum()
    upper = p_max if p_max is not None else total
    allocation = torch.floor(raw).clamp(min=p_min, max=upper).to(torch.long)

    # 余数分配
    remainder = total - int(allocation.sum())
    while remainder > 0:
        candidate = allocation < upper
        if not candidate.any():
            raise ValueError("cannot distribute the remaining slots under p_max")
        priority = (raw - allocation.float()).masked_fill(~candidate, -math.inf)
        index = int(torch.argmax(priority))
        allocation[index] += 1
        remainder -= 1
    while remainder < 0:
        candidate = allocation > p_min
        if not candidate.any():
            raise ValueError("cannot remove over-allocated slots under p_min")
        priority = (allocation.float() - raw).masked_fill(~candidate, -math.inf)
        index = int(torch.argmax(priority))
        allocation[index] -= 1
        remainder += 1

    result = [int(value) for value in allocation.tolist()]
    if sum(result) != total:
        raise RuntimeError(f"allocator produced {sum(result)} slots, expected {total}")
    return result

# 按照策略算每层权重
def component_scores(
    metric: str,
    a_l: Optional[Sequence[float]] = None,
    e_l: Optional[Sequence[float]] = None,
    lambda_: float = 0.5,
    seed: int = 0,
    normalize_components: bool = True,
    num_layers: Optional[int] = None,
) -> torch.Tensor:
    """Per-layer weights for one allocation strategy.

    ``a_l`` is required for attention/reverse/combined; ``e_l`` is required for
    quant_error/combined.  ``normalize_components`` scales both to mean 1
    before combining so that λ has the same meaning across calibration sets.
    """
    if not isinstance(lambda_, (int, float)) or isinstance(lambda_, bool):
        raise TypeError("lambda_ must be a number")
    if lambda_ < 0:
        raise ValueError(f"lambda_ must be >= 0, got {lambda_}")
    if metric in ("uniform", "random"):
        if a_l is not None:
            length = len(a_l)
        elif e_l is not None:
            length = len(e_l)
        elif num_layers is not None:
            length = int(num_layers)
        else:
            raise ValueError(
                f"metric {metric!r} needs a_l, e_l or num_layers to size the "
                "allocation"
            )
    if metric == "uniform":
        return torch.ones(length, dtype=torch.float32)
    if metric == "random":
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        return torch.rand(length, generator=generator) + 1e-6

    if metric in ("attention", "reverse", "combined") and a_l is None:
        raise ValueError(f"metric {metric!r} needs a_l")
    if metric in ("quant_error", "combined") and e_l is None:
        raise ValueError(f"metric {metric!r} needs e_l")

    attention = _as_scores(a_l, "a_l") if a_l is not None else None
    error = _as_scores(e_l, "e_l") if e_l is not None else None
    if attention is not None and error is not None and attention.numel() != error.numel():
        raise ValueError(
            f"a_l and e_l must have the same length, got "
            f"{attention.numel()} and {error.numel()}"
        )

    if metric == "attention":
        return attention
    if metric == "quant_error":
        return error
    if metric == "reverse":
        base = normalize_component(attention, "a_l") if normalize_components else attention
        return 1.0 / (base + 1e-6)
    if metric == "combined":
        a_base = normalize_component(attention, "a_l") if normalize_components else attention
        e_base = normalize_component(error, "e_l") if normalize_components else error
        return a_base * (1.0 + float(lambda_) * e_base)
    raise ValueError(f"unknown metric {metric!r}")

# 预算P_l拆分为静态S_l(Prefil)和动态D_l(Decode)
def split_slots(P: Sequence[int], eta: float) -> Tuple[List[int], List[int]]:
    """Split each ``P_l`` into static ``S_l`` and dynamic ``D_l`` slots.

    ``D_l = clamp(round(eta * P_l), 1, P_l)`` when ``eta > 0`` and ``P_l > 0``;
    ``eta == 0`` yields all-static slots.  ``S_l + D_l == P_l`` always holds.
    """
    if not (0.0 <= eta <= 1.0):
        raise ValueError(f"eta must be in [0, 1], got {eta}")
    S: List[int] = []
    D: List[int] = []
    for total in P:
        total = int(total)
        if total < 0:
            raise ValueError(f"P_l must be non-negative, got {total}")
        if total == 0 or eta == 0:
            dynamic = 0
        else:
            dynamic = min(total, max(1, int(round(eta * total))))
        D.append(dynamic)
        S.append(total - dynamic)
    return S, D

# 构建预算计划：组装并校验BudgetPlan
def build_plan(
    model: str,
    calibration_set: str,
    metric: str,
    total_budget: int,
    num_layers: int,
    *,
    a_l: Optional[Sequence[float]] = None,
    e_l: Optional[Sequence[float]] = None,
    lambda_: float = 0.5,
    eta: float = 0.1,
    force_prefix: int = 0,
    R: int = 0,
    score_mode: str = "residual",
    seed: int = 0,
    p_min: int = 1,
    p_max: Optional[int] = None,
    normalize_components: bool = True,
) -> BudgetPlan:
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if total_budget < 0:
        raise ValueError(f"total_budget must be >= 0, got {total_budget}")
    if total_budget == 0:
        P = [0] * num_layers
    else:
        # 按照统计的分数、指定的策略，分配层间权重
        scores = component_scores(
            metric,
            a_l=a_l,
            e_l=e_l,
            lambda_=lambda_,
            seed=seed,
            normalize_components=normalize_components,
            num_layers=num_layers,
        )
        if scores.numel() != num_layers:
            raise ValueError(
                f"score vector has {scores.numel()} entries, expected "
                f"{num_layers}"
            )
        # 根据权重分配层间预算P_l
        P = largest_remainder(scores, total_budget, p_min=p_min, p_max=p_max)
    # 将预算P_l拆分为静态S_l和动态D_l
    S, D = split_slots(P, eta)
    # 组装BudgetPlan并校验
    plan = BudgetPlan(
        model=model,
        calibration_set=calibration_set,
        metric=metric,
        total_budget=total_budget,
        P=P,
        S=S,
        D=D,
        R=R,
        force_prefix=force_prefix,
        eta=eta,
        lambda_=lambda_,
        score_mode=score_mode,
    )
    return plan.validate(num_layers=num_layers, p_max=p_max)
