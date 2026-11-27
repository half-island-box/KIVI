# coding=utf-8
"""Layer budget plan for M2 (serialisation + validation).

A *budget plan* freezes the offline decision of how many FP-protected token
slots each layer receives.  Per the design (``docs/KV Cache量化优化.md`` §4.5):

- ``P_l = S_l + D_l``: per-layer slots, split into static ``S_l`` and dynamic
  ``D_l`` slots;
- ``R`` is the global recent FP window and is not part of ``P_l``, but counts
  toward the FP memory budget;
- ``force_prefix`` is the always-protected leading prefix (e.g. 2 for
  Llama-3-Instruct).  It is deliberately **outside** ``P_l``: those slots are
  mandatory in every layer, so they do not participate in the proportional
  allocation.

The FP byte budget therefore is::

    sum_l (force_prefix + S_l + D_l + R) * (k_token_bytes + v_token_bytes)

where ``k_token_bytes = num_kv_heads * head_dim * dtype_bytes`` for one side.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

__all__ = [
    "ALLOCATION_METRICS",
    "BudgetPlan",
    "SCORE_MODES",
    "fp_byte_budget",
    "load_plan",
    "save_plan",
]

SCHEMA_VERSION = 1
ALLOCATION_METRICS = (
    "uniform",
    "random",
    "reverse",
    "attention",
    "quant_error",
    "combined",
)
SCORE_MODES = ("full", "residual")


@dataclass
class BudgetPlan:
    """Immutable-by-convention per-layer protection budget."""

    model: str
    calibration_set: str
    metric: str
    total_budget: int
    P: List[int]
    S: List[int]
    D: List[int]
    R: int
    force_prefix: int = 0
    eta: float = 0.1
    lambda_: float = 0.5
    score_mode: str = "residual"
    notes: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.P = [int(value) for value in self.P]
        self.S = [int(value) for value in self.S]
        self.D = [int(value) for value in self.D]

    # ------------------------------------------------------------------
    # validation
    # ------------------------------------------------------------------
    def validate(
        self,
        num_layers: Optional[int] = None,
        p_max: Optional[int] = None,
    ) -> "BudgetPlan":
        if not isinstance(self.model, str) or not self.model:
            raise ValueError("model must be a non-empty string")
        if not isinstance(self.calibration_set, str) or not self.calibration_set:
            raise ValueError("calibration_set must be a non-empty string")
        if self.metric not in ALLOCATION_METRICS:
            raise ValueError(
                f"metric must be one of {ALLOCATION_METRICS}, got {self.metric!r}"
            )
        if self.score_mode not in SCORE_MODES:
            raise ValueError(
                f"score_mode must be one of {SCORE_MODES}, got "
                f"{self.score_mode!r}"
            )
        if not all(isinstance(value, int) for value in (self.total_budget, self.R, self.force_prefix)):
            raise ValueError("total_budget, R and force_prefix must be ints")
        if self.total_budget < 0:
            raise ValueError("total_budget must be >= 0")
        if self.R < 0:
            raise ValueError("R must be >= 0")
        if self.force_prefix < 0:
            raise ValueError("force_prefix must be >= 0")
        if not (0.0 <= self.eta <= 1.0):
            raise ValueError(f"eta must be in [0, 1], got {self.eta}")
        if not (self.lambda_ >= 0.0):
            raise ValueError(f"lambda_ must be >= 0, got {self.lambda_}")
        lengths = {len(self.P), len(self.S), len(self.D)}
        if len(lengths) != 1:
            raise ValueError(
                f"P/S/D must have the same length, got {len(self.P)}/"
                f"{len(self.S)}/{len(self.D)}"
            )
        num_layers = len(self.P) if num_layers is None else num_layers
        if len(self.P) != num_layers:
            raise ValueError(
                f"plan has {len(self.P)} layers, expected {num_layers}"
            )
        if sum(self.P) != self.total_budget:
            raise ValueError(
                f"sum(P)={sum(self.P)} must equal total_budget="
                f"{self.total_budget}"
            )
        if self.total_budget > 0 and any(value < 1 for value in self.P):
            raise ValueError("every layer needs P_l >= 1 when total_budget > 0")
        if p_max is not None and any(value > p_max for value in self.P):
            raise ValueError(f"P_l exceeds p_max={p_max}: {self.P}")
        for index, (total, static, dynamic) in enumerate(
            zip(self.P, self.S, self.D)
        ):
            if static < 0 or dynamic < 0:
                raise ValueError(f"layer {index}: S/D must be non-negative")
            if static + dynamic != total:
                raise ValueError(
                    f"layer {index}: S+D={static + dynamic} != P={total}"
                )
        return self

    # ------------------------------------------------------------------
    # serialisation
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["lambda"] = payload.pop("lambda_")
        payload["schema_version"] = SCHEMA_VERSION
        return payload

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "BudgetPlan":
        if not isinstance(payload, dict):
            raise TypeError("budget plan must be a JSON object")
        data = dict(payload)
        data.pop("schema_version", None)
        if "lambda" in data and "lambda_" not in data:
            data["lambda_"] = data.pop("lambda")
        known = {
            "model",
            "calibration_set",
            "metric",
            "total_budget",
            "P",
            "S",
            "D",
            "R",
            "force_prefix",
            "eta",
            "lambda_",
            "score_mode",
            "notes",
        }
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown budget-plan fields: {sorted(unknown)}")
        for key in ("model", "calibration_set", "metric"):
            if key not in data:
                raise ValueError(f"budget plan is missing {key!r}")
        for key in ("P", "S", "D"):
            if not isinstance(data.get(key), (list, tuple)):
                raise ValueError(f"budget plan field {key!r} must be a list")
        plan = cls(
            model=str(data["model"]),
            calibration_set=str(data["calibration_set"]),
            metric=str(data["metric"]),
            total_budget=int(data["total_budget"]),
            P=[int(value) for value in data["P"]],
            S=[int(value) for value in data["S"]],
            D=[int(value) for value in data["D"]],
            R=int(data["R"]),
            force_prefix=int(data.get("force_prefix", 0)),
            eta=float(data.get("eta", 0.1)),
            lambda_=float(data.get("lambda_", data.get("lambda", 0.5))),
            score_mode=str(data.get("score_mode", "residual")),
            notes=dict(data.get("notes", {})),
        )
        return plan.validate()


def fp_byte_budget(
    plan: BudgetPlan,
    k_token_bytes: int,
    v_token_bytes: int,
) -> int:
    """Effective FP bytes for the protected slots plus the recent window.

    ``k_token_bytes`` / ``v_token_bytes`` are the FP bytes of one token in one
    layer on each side (``num_kv_heads * head_dim * dtype_bytes``).
    """
    if k_token_bytes < 0 or v_token_bytes < 0:
        raise ValueError("token byte counts must be non-negative")
    per_layer_tokens = [
        plan.force_prefix + static + dynamic + plan.R
        for static, dynamic in zip(plan.S, plan.D)
    ]
    return sum(per_layer_tokens) * (k_token_bytes + v_token_bytes)


def save_plan(plan: BudgetPlan, path: Union[str, Path]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plan.validate()
    path.write_text(
        json.dumps(plan.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def load_plan(path: Union[str, Path]) -> BudgetPlan:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return BudgetPlan.from_dict(payload)
