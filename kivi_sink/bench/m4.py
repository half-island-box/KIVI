# coding=utf-8
"""M4 mode registry and LayerOptions builder.

M4 compares the M3 static protection ("Combined static") with decode-time
delayed quantization.  Both families share the same per-layer budget
``P_l = S_l + D_l`` and therefore the same FP-slot count:

``combined_static``
    protect ``force_prefix + P_l`` prefill tokens, no decode policy (this is
    numerically the M3 main method).
``dynamic_*``
    protect ``force_prefix + S_l`` prefill tokens statically and spend the
    ``D_l`` remaining slots on decode tokens through the M4 observation
    window.  ``S_l`` prefill tokens plus ``D_l`` dynamic slots still equal
    ``P_l``.

The registry does not load a model or touch the KIVI cache, so the
``--plans_only`` / CPU paths can build and inspect every mode without a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from kivi_sink.config import BudgetPlan
from kivi_sink.metrics import decode_overhead_bytes
from kivi_sink.prototype import LayerOptions

__all__ = [
    "M4_MODES",
    "M4Mode",
    "build_layer_options",
    "get_mode",
    "mode_metadata",
]


@dataclass(frozen=True)
class M4Mode:
    """One row of the M4 comparison."""

    key: str
    label: str
    prefill: str  # "none" | "P" | "S"
    policy: Optional[str] = None
    score_mode: str = "attention"
    obs_window: Optional[int] = None
    note: str = ""
    main: bool = True

    def __post_init__(self) -> None:
        if self.prefill not in ("none", "P", "S"):
            raise ValueError(
                f"prefill must be 'none', 'P' or 'S', got {self.prefill!r}"
            )
        if self.prefill == "S" and self.policy is None:
            raise ValueError("a dynamic ('S') mode needs a decode policy")
        if self.prefill != "S" and self.policy is not None:
            raise ValueError("only dynamic ('S') modes may set a decode policy")

    @property
    def dynamic(self) -> bool:
        return self.prefill == "S"

    def uses_dynamic_slots(self, plan: Optional[BudgetPlan]) -> bool:
        return self.dynamic and plan is not None and sum(plan.D) > 0


M4_MODES: tuple = (
    M4Mode(
        key="kivi_default",
        label="KIVI default (no protection, no decode policy)",
        prefill="none",
        note="Reference row.",
    ),
    M4Mode(
        key="combined_static",
        label="Combined static: prefill P_l, no decode policy",
        prefill="P",
        note="M3 main method; the direct baseline for the dynamic rows.",
    ),
    M4Mode(
        key="dynamic_immediate",
        label="Dynamic, decide in the generation step (no observation window)",
        prefill="S",
        policy="score_rank",
        obs_window=0,
        note="Observation-window ablation; same S/D budget as dynamic_score_rank.",
    ),
    M4Mode(
        key="dynamic_score_rank",
        label="Dynamic, residual observation window + score-rank replacement",
        prefill="S",
        policy="score_rank",
        note="Main M4 method: full observation window, rank replacement.",
    ),
    M4Mode(
        key="dynamic_threshold",
        label="Dynamic, threshold-only keep policy",
        prefill="S",
        policy="threshold",
        note="First-version threshold policy; no slot replacement.",
    ),
    M4Mode(
        key="dynamic_key_norm",
        label="Dynamic, key-norm proxy score",
        prefill="S",
        policy="score_rank",
        score_mode="key_norm",
        note="Flash-compatible proxy diagnostic, not a control group.",
    ),
)

_DYNAMIC_KEYS = tuple(mode.key for mode in M4_MODES if mode.dynamic)


def get_mode(key: str) -> M4Mode:
    for mode in M4_MODES:
        if mode.key == key:
            return mode
    known = ", ".join(mode.key for mode in M4_MODES)
    raise KeyError(f"unknown M4 mode {key!r}; choose from: {known}")


def _check_plan(plan: BudgetPlan, num_layers: Optional[int] = None) -> int:
    plan.validate()
    if num_layers is not None and len(plan.P) != num_layers:
        raise ValueError(
            f"plan has {len(plan.P)} layers, expected {num_layers}"
        )
    for index, (total, static, dynamic) in enumerate(zip(plan.P, plan.S, plan.D)):
        if static + dynamic != total:
            raise ValueError(
                f"layer {index}: S+D={static + dynamic} != P={total}"
            )
    return len(plan.P)


def build_layer_options(
    plan: Optional[BudgetPlan],
    mode: M4Mode | str,
    *,
    force_prefix: Optional[int] = None,
    query_fraction: float = 0.25,
    prefill_chunk: int = 0,
    selection: str = "attention",
    seed: int = 0,
    static_positions: Optional[Sequence[Sequence[int]]] = None,
    decode_threshold: float = 0.0,
    decode_score_decay: float = 1.0,
    decode_reorder_every: int = 0,
    decode_obs_window: Optional[int] = None,
    dual_pool: bool = False,
) -> List[LayerOptions]:
    """Build one :class:`LayerOptions` per layer for an M4 mode.

    ``static_positions`` is forwarded to the M3 ``static`` selection ablation;
    M4 evaluation uses online ``attention`` selection.  ``decode_obs_window``
    overrides the observation window for modes that use the default
    (``mode.obs_window is None``); explicit ablations such as
    ``dynamic_immediate`` (``obs_window=0``) are left untouched.
    """
    if isinstance(mode, str):
        mode = get_mode(mode)
    if decode_obs_window is not None and int(decode_obs_window) < 0:
        raise ValueError(
            f"decode_obs_window must be >= 0, got {decode_obs_window}"
        )
    resolved_obs_window = mode.obs_window
    if decode_obs_window is not None and mode.dynamic and mode.obs_window is None:
        resolved_obs_window = int(decode_obs_window)
    if plan is None:
        if mode.prefill != "none":
            raise ValueError(f"{mode.key} requires a budget plan")
        raise ValueError(
            "build_layer_options needs a plan; use no_plan_options for "
            "kivi_default"
        )
    num_layers = _check_plan(plan)
    prefix = int(plan.force_prefix if force_prefix is None else force_prefix)
    if prefix < 0:
        raise ValueError(f"force_prefix must be >= 0, got {prefix}")

    options: List[LayerOptions] = []
    for layer in range(num_layers):
        positions = None
        if selection == "static":
            if static_positions is None:
                raise ValueError("selection='static' requires static_positions")
            positions = list(static_positions[layer])
        if mode.prefill == "P":
            budget = prefix + int(plan.P[layer])
            option_prefix = prefix
            decode_slots = 0
            decode_policy = None
        elif mode.prefill == "S":
            budget = prefix + int(plan.S[layer])
            option_prefix = prefix
            decode_slots = int(plan.D[layer])
            decode_policy = mode.policy
        else:  # none
            budget = 0
            option_prefix = 0
            decode_slots = 0
            decode_policy = None
        option = LayerOptions(
            budget=budget,
            force_prefix=option_prefix,
            mode=selection,
            query_fraction=query_fraction,
            seed=seed + layer,
            static_positions=positions,
            prefill_chunk=prefill_chunk,
            dual_pool=dual_pool,
            decode_policy=decode_policy,
            decode_slots=decode_slots,
            decode_obs_window=resolved_obs_window,
            decode_threshold=decode_threshold,
            decode_score_mode=mode.score_mode,
            decode_score_decay=decode_score_decay,
            decode_reorder_every=decode_reorder_every,
        )
        option.validate()
        options.append(option)
    return options


def no_plan_options(
    mode: M4Mode | str,
    num_layers: int,
    *,
    query_fraction: float = 0.25,
    prefill_chunk: int = 0,
    seed: int = 0,
    dual_pool: bool = False,
) -> List[LayerOptions]:
    """Zero-budget options for the plan-less ``kivi_default`` reference."""
    if isinstance(mode, str):
        mode = get_mode(mode)
    if mode.prefill != "none":
        raise ValueError(f"{mode.key} requires a budget plan")
    return [
        LayerOptions(
            budget=0,
            query_fraction=query_fraction,
            seed=seed + layer,
            prefill_chunk=prefill_chunk,
            dual_pool=dual_pool,
        ).validate()
        for layer in range(num_layers)
    ]


def mode_metadata(
    plan: BudgetPlan,
    mode: M4Mode | str,
    *,
    residual_length: int,
    num_kv_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,
    prefill_length: Optional[int] = None,
    batch_size: int = 1,
    decode_threshold: float = 0.0,
    decode_obs_window: Optional[int] = None,
) -> Dict[str, object]:
    """Budget / overhead accounting for one M4 row.

    ``prefill_slots`` and ``dynamic_slots`` are per-model counts (all layers).
    ``total_slots`` is the same quantity for every mode, which is the fairness
    check M4 needs: dynamic rows move ``sum(D_l)`` slots from prefill to
    decode, they do not add budget.
    """
    if isinstance(mode, str):
        mode = get_mode(mode)
    if decode_obs_window is not None and int(decode_obs_window) < 0:
        raise ValueError(
            f"decode_obs_window must be >= 0, got {decode_obs_window}"
        )
    resolved_obs_window = mode.obs_window
    if decode_obs_window is not None and mode.dynamic and mode.obs_window is None:
        resolved_obs_window = int(decode_obs_window)
    num_layers = _check_plan(plan)
    prefix = int(plan.force_prefix)
    if mode.prefill == "none":
        prefill_slots = 0
        dynamic_slots = 0
    elif mode.prefill == "P":
        prefill_slots = num_layers * prefix + sum(int(v) for v in plan.P)
        dynamic_slots = 0
    else:
        prefill_slots = num_layers * prefix + sum(int(v) for v in plan.S)
        dynamic_slots = sum(int(v) for v in plan.D)
    total_slots = prefill_slots + dynamic_slots
    kv_bytes = 2 * int(num_kv_heads) * int(head_dim) * int(dtype_bytes)
    payload: Dict[str, object] = {
        "mode": mode.key,
        "prefill": mode.prefill,
        "policy": mode.policy,
        "score_mode": mode.score_mode,
        "obs_window": resolved_obs_window,
        "prefill_slots": prefill_slots,
        "dynamic_slots": dynamic_slots,
        "total_slots": total_slots,
        "protected_bytes_total": total_slots * kv_bytes * batch_size,
        "fair_budget_slots": num_layers * prefix + sum(int(v) for v in plan.P),
    }
    if mode.dynamic:
        average_capacity = sum(int(v) for v in plan.D) / float(num_layers)
        obs_window = (
            int(residual_length)
            if resolved_obs_window is None
            else int(resolved_obs_window)
        )
        # Per-layer overhead is dominated by the max D_l; report both the
        # per-layer average and the bytes a single layer with D_l capacity
        # would need.  The runner sums the exact per-layer values.
        per_layer = [
            decode_overhead_bytes(
                capacity=int(dynamic),
                obs_window=obs_window,
                num_heads=num_kv_heads,
                head_dim=head_dim,
                dtype_bytes=dtype_bytes,
                batch_size=batch_size,
            )
            for dynamic in plan.D
        ]
        payload["average_dynamic_capacity"] = average_capacity
        payload["observation_bytes_total"] = num_layers * int(
            per_layer[0]["observation_bytes"]
        )
        payload["dynamic_slot_bytes_total"] = sum(
            int(item["dynamic_slot_bytes"]) for item in per_layer
        )
        payload["decode_overhead_bytes_total"] = sum(
            int(item["per_layer_bytes"]) for item in per_layer
        )
        payload["decode_overhead_bytes_per_layer_max"] = max(
            int(item["per_layer_bytes"]) for item in per_layer
        )
        payload["decode_threshold"] = float(decode_threshold)
    if prefill_length is not None and int(prefill_length) > 0:
        length = int(prefill_length)
        payload["prefill_slots_per_token"] = prefill_slots / float(length)
        payload["protected_bytes_per_token"] = (
            prefill_slots * kv_bytes * batch_size / float(length)
        )
    return payload
