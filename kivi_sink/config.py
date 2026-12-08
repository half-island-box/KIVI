# coding=utf-8
"""Layer budget plan for M4.5 (serialisation + validation).

The pivot (``docs/project_pivot.md``) rewrites the per-layer FP budget as::

    B_l = fp + P_l + R

- ``P_l`` is the layer-heterogeneous scattered protection budget;
- ``fp`` is the model-level always-protected prefix (``force_prefix`` in the
  JSON for continuity with M2/M3) and is added *inside* ``B_l``;
- ``R`` is KIVI's residual window, a global system parameter, also inside
  ``B_l``.

The former static/dynamic split ``P_l = S_l + D_l`` is retired (M4 is closed),
so plans no longer carry ``S``/``D``/``eta``.  ``from_dict`` still reads the old
schema (version 1) by taking ``P_l = S_l + D_l`` and ignoring ``eta``.

The logical FP budget is therefore ``sum_l B_l`` tokens per side.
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

SCHEMA_VERSION = 2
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
    """Immutable-by-convention per-layer protection budget ``(fp, R, P_l)``."""

    model: str
    calibration_set: str
    metric: str
    total_budget: int
    P: List[int]
    R: int
    force_prefix: int = 0
    lambda_: float = 0.5
    score_mode: str = "residual"
    notes: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.P = [int(value) for value in self.P]

    # ------------------------------------------------------------------
    # derived budget
    # ------------------------------------------------------------------
    @property
    def fp(self) -> int:
        """Alias for ``force_prefix`` (the model-level prefix length)."""
        return int(self.force_prefix)

    @property
    def B(self) -> List[int]:
        """Per-layer FP budget ``B_l = fp + P_l + R``."""
        return [self.force_prefix + value + self.R for value in self.P]

    @property
    def B_total(self) -> int:
        """Model-level FP slot count ``sum_l B_l``."""
        return sum(self.B)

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
        if not all(
            isinstance(value, int)
            for value in (self.total_budget, self.R, self.force_prefix)
        ):
            raise ValueError("total_budget, R and force_prefix must be ints")
        if self.total_budget < 0:
            raise ValueError("total_budget must be >= 0")
        if self.R < 0:
            raise ValueError("R must be >= 0")
        if self.force_prefix < 0:
            raise ValueError("force_prefix must be >= 0")
        if not (self.lambda_ >= 0.0):
            raise ValueError(f"lambda_ must be >= 0, got {self.lambda_}")
        if not self.P:
            raise ValueError("P must not be empty")
        if any(value < 0 for value in self.P):
            raise ValueError(f"P_l must be non-negative, got {self.P}")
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
        if p_max is not None and any(value > p_max for value in self.P):
            raise ValueError(f"P_l exceeds p_max={p_max}: {self.P}")
        return self

    # ------------------------------------------------------------------
    # serialisation
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["lambda"] = payload.pop("lambda_")
        payload["schema_version"] = SCHEMA_VERSION
        # ``B`` is derived, exported for accounting/plots.
        payload["B"] = self.B
        payload["B_total"] = self.B_total
        return payload

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "BudgetPlan":
        if not isinstance(payload, dict):
            raise TypeError("budget plan must be a JSON object")
        data = dict(payload)
        schema_version = int(data.pop("schema_version", SCHEMA_VERSION))
        if "lambda" in data and "lambda_" not in data:
            data["lambda_"] = data.pop("lambda")
        # v1 plans carried the retired static/dynamic split; take P = S + D.
        migrated = schema_version < SCHEMA_VERSION or "S" in data or "D" in data
        if "P" not in data:
            static = data.get("S")
            dynamic = data.get("D")
            if not isinstance(static, (list, tuple)) or not isinstance(
                dynamic, (list, tuple)
            ):
                raise ValueError("budget plan is missing 'P' (and cannot derive it)")
            data["P"] = [int(s) + int(d) for s, d in zip(static, dynamic)]
        # Derived or retired fields are accepted but never stored.
        for key in ("S", "D", "eta", "B", "B_total"):
            data.pop(key, None)
        known = {
            "model",
            "calibration_set",
            "metric",
            "total_budget",
            "P",
            "R",
            "force_prefix",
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
        if not isinstance(data.get("P"), (list, tuple)):
            raise ValueError("budget plan field 'P' must be a list")
        notes = dict(data.get("notes", {}))
        if migrated:
            notes.setdefault("migrated_from_schema_version", schema_version)
        plan = cls(
            model=str(data["model"]),
            calibration_set=str(data["calibration_set"]),
            metric=str(data["metric"]),
            total_budget=int(data["total_budget"]),
            P=[int(value) for value in data["P"]],
            R=int(data.get("R", 0)),
            force_prefix=int(data.get("force_prefix", 0)),
            lambda_=float(data.get("lambda_", data.get("lambda", 0.5))),
            score_mode=str(data.get("score_mode", "residual")),
            notes=notes,
        )
        return plan.validate()


def fp_byte_budget(
    plan: BudgetPlan,
    k_token_bytes: int,
    v_token_bytes: int,
) -> int:
    """Logical FP bytes for the three-segment budget ``B_l = fp + P_l + R``.

    ``k_token_bytes`` / ``v_token_bytes`` are the FP bytes of one token in one
    layer on each side (``num_kv_heads * head_dim * dtype_bytes``).
    """
    if k_token_bytes < 0 or v_token_bytes < 0:
        raise ValueError("token byte counts must be non-negative")
    return plan.B_total * (k_token_bytes + v_token_bytes)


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
