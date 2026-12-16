# coding=utf-8
"""Static-only M4 registry and LayerOptions builder (M4.5 cleanup).

M4's decode-time delayed quantization is closed as an interpretable negative
result (``docs/project_pivot.md`` §1): KIVI's residual window is already a
128-step delayed quantization, and the observation window plus the single
dynamic slot per layer produced no measurable gain.  The mode table therefore
shrinks to the static family that M4.5/M5 actually use:

``kivi_default``
    no protection, no decode policy (reference row).
``combined_static``
    protect ``force_prefix + P_l`` prefill tokens, no decode policy.  This is
    the M3 main method and the prefill-only baseline kept by M4.5.

``decode_policy.py`` / ``dynamic_slots.py`` are no longer imported here; the
``D_l`` split is gone from :class:`~kivi_sink.config.BudgetPlan`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from kivi_sink.config import BudgetPlan
from kivi_sink.prototype import LayerOptions

__all__ = [
    "M4_MODES",
    "M4Mode",
    "build_layer_options",
    "ensure_decode_retired",
    "get_mode",
    "mode_metadata",
]


def ensure_decode_retired(args, parser=None) -> None:
    """Reject leftover M4 decode-policy CLI flags (M4.5 offlining).

    The runners keep the flags for command-line compatibility, but any
    non-default value now fails loudly instead of silently running static.
    """
    requested = (
        float(getattr(args, "decode_threshold", 0.0) or 0.0) != 0.0
        or getattr(args, "decode_obs_window", None) is not None
        or float(getattr(args, "decode_score_decay", 1.0) or 1.0) != 1.0
        or int(getattr(args, "decode_reorder_every", 0) or 0) != 0
    )
    if not requested:
        return
    message = (
        "M4 decode-time delayed quantization is retired (M4.5); the static "
        "family (kivi_default, combined_static) is the only supported mode"
    )
    if parser is not None:
        parser.error(message)
    raise SystemExit(message)

STATIC_PREFILL = ("none", "P")


@dataclass(frozen=True)
class M4Mode:
    """One row of the static protection comparison."""

    key: str
    label: str
    prefill: str  # "none" | "P"
    note: str = ""
    main: bool = True

    def __post_init__(self) -> None:
        if self.prefill not in STATIC_PREFILL:
            raise ValueError(
                f"prefill must be one of {STATIC_PREFILL}, got {self.prefill!r}"
            )

    @property
    def dynamic(self) -> bool:
        """Retained for callers that still branch on the retired flag."""
        return False

    def uses_dynamic_slots(self, plan: Optional[BudgetPlan]) -> bool:
        return False


M4_MODES: tuple = (
    M4Mode(
        key="kivi_default",
        label="KIVI default (no protection)",
        prefill="none",
        note="Reference row; zero-budget path.",
    ),
    M4Mode(
        key="combined_static",
        label="Combined static: prefill fp + P_l, no decode policy",
        prefill="P",
        note="M3 main method; the static family kept by M4.5.",
    ),
)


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
    dual_pool: bool = False,
    decode_kernel: Optional[str] = None,
    residual_side: str = "v",
) -> List[LayerOptions]:
    """Build one :class:`LayerOptions` per layer for a static M4 row.

    ``static_positions`` is forwarded to the M3 ``static`` selection ablation;
    the main row uses online ``attention`` selection.
    """
    if isinstance(mode, str):
        mode = get_mode(mode)
    if plan is None:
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
        else:  # none
            budget = 0
            option_prefix = 0
        option = LayerOptions(
            budget=budget,
            force_prefix=option_prefix,
            mode=selection,
            query_fraction=query_fraction,
            seed=seed + layer,
            static_positions=positions,
            prefill_chunk=prefill_chunk,
            dual_pool=dual_pool,
            decode_kernel=decode_kernel,
            residual_side=residual_side,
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
    decode_kernel: Optional[str] = None,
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
            decode_kernel=decode_kernel,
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
) -> Dict[str, object]:
    """Budget / overhead accounting for one static M4 row.

    ``prefill_slots`` is the model-level protected prefill count
    ``L * fp + sum(P_l)``.  ``R`` is reported separately because it is now the
    third term of ``B_l`` rather than part of ``P_l``.
    """
    if isinstance(mode, str):
        mode = get_mode(mode)
    num_layers = _check_plan(plan)
    prefix = int(plan.force_prefix)
    if mode.prefill == "none":
        prefill_slots = 0
    else:
        prefill_slots = num_layers * prefix + sum(int(v) for v in plan.P)
    total_slots = prefill_slots
    kv_bytes = 2 * int(num_kv_heads) * int(head_dim) * int(dtype_bytes)
    payload: Dict[str, object] = {
        "mode": mode.key,
        "prefill": mode.prefill,
        "prefill_slots": prefill_slots,
        "dynamic_slots": 0,
        "total_slots": total_slots,
        "protected_bytes_total": total_slots * kv_bytes * batch_size,
        "fair_budget_slots": num_layers * prefix + sum(int(v) for v in plan.P),
        "force_prefix": prefix,
        "residual_length": int(residual_length),
        "P_total": sum(int(v) for v in plan.P),
        "B_total": plan.B_total,
    }
    if prefill_length is not None and int(prefill_length) > 0:
        length = int(prefill_length)
        payload["prefill_slots_per_token"] = prefill_slots / float(length)
        payload["protected_bytes_per_token"] = (
            prefill_slots * kv_bytes * batch_size / float(length)
        )
    return payload
