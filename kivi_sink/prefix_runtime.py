# coding=utf-8
"""Online prefix validation for the M4.5 prefill path (stage 3).

The calibration/registry side decides ``fp`` offline; this module wires it into
the fake-quant prefill:

1. resolve the :class:`~kivi_sink.prefix_registry.PrefixEntry` for the current
   model/calibration (explicit key or the identity stored in the calibration
   JSON);
2. validate the leading token ids of every sequence in the batch;
3. if all rows match, keep ``fp``; otherwise degrade to ``fp = 0`` for that
   batch (conservative: a wrong header must never protect the wrong tokens);
4. rewrite each layer's ``LayerOptions`` from its base options while keeping
   the per-layer FP budget ``B_l = fp + P_l + R`` fixed: on a match the layer
   uses ``(force_prefix=fp, budget=fp+P_l)``; on a mismatch the ``fp`` prefix
   slots are merged uniformly into the scattered protection budget, i.e.
   ``(force_prefix=0, budget=fp+P_l)``, so ``P_l' = P_l + fp``.

The selection interval is ``[fp, T - r_side)`` when the prefix matches and
``[0, T - r_side)`` after degradation, where ``T - r_side`` excludes KIVI's
own FP residual window (E0).  Reallocating the prefix slots keeps the byte
budget identical across matched and degraded batches while never forcing the
wrong leading token ids.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Union

import torch

from kivi_sink.prefix_registry import PrefixEntry, PrefixRegistry, matches_prefix

__all__ = [
    "apply_prefix_to_model",
    "batch_matches_prefix",
    "load_prefix_entry",
    "resolve_prefix_entry_from_args",
    "validate_entry_against_options",
]


def load_prefix_entry(
    registry_path: Union[str, Path],
    *,
    key: Optional[str] = None,
    calibration_json: Optional[Union[str, Path]] = None,
    model_id: Optional[str] = None,
    warn_on_model_mismatch: bool = True,
) -> PrefixEntry:
    """Resolve one registry entry by key or by the calibration identity.

    ``calibration_json`` must be a calibration payload produced with
    ``--detect-prefix``; it carries ``prefix_detection.registry_identity``.
    """
    registry = PrefixRegistry.load(registry_path)
    if not registry.entries:
        raise ValueError(f"prefix registry {registry_path} is empty")

    resolved_key = key
    if resolved_key is None:
        if not calibration_json:
            raise ValueError(
                "prefix lookup needs --prefix_key or a calibration JSON with "
                "prefix_detection.registry_identity"
            )
        payload = json.loads(Path(calibration_json).read_text(encoding="utf-8"))
        detection = payload.get("prefix_detection")
        identity = detection.get("registry_identity") if isinstance(detection, dict) else None
        if not isinstance(identity, dict) or not identity.get("key"):
            raise ValueError(
                f"{calibration_json} has no prefix_detection.registry_identity; "
                "rerun calibration with --detect-prefix or pass --prefix_key. "
                f"Known registry keys: {sorted(registry.entries)[:8]}"
            )
        resolved_key = str(identity["key"])

    entry = registry.entries.get(str(resolved_key))
    if entry is None:
        raise ValueError(
            f"prefix registry {registry_path} has no entry {resolved_key!r}; "
            f"known keys: {sorted(registry.entries)[:8]}"
        )
    if (
        model_id
        and entry.model_id
        and str(model_id) != entry.model_id
        and warn_on_model_mismatch
    ):
        print(
            f"[prefix] warning: registry model_id={entry.model_id!r} differs "
            f"from the runner model {model_id!r}",
            file=sys.stderr,
        )
    return entry


def resolve_prefix_entry_from_args(args) -> Optional[PrefixEntry]:
    """Return the entry requested by ``args``, or ``None`` when disabled."""
    registry_path = getattr(args, "prefix_registry", None)
    if not registry_path:
        return None
    return load_prefix_entry(
        registry_path,
        key=getattr(args, "prefix_key", None),
        calibration_json=getattr(args, "a_l_json", None),
        model_id=getattr(args, "model_name_or_path", None)
        or getattr(args, "model", None),
    )


def batch_matches_prefix(
    entry: PrefixEntry,
    input_ids: Union[torch.Tensor, Sequence[Sequence[int]]],
) -> bool:
    """Whether every row starts with the registered prefix (``fp=0`` -> True)."""
    if entry.fp == 0:
        return True
    if torch.is_tensor(input_ids):
        if input_ids.dim() == 1:
            return matches_prefix(entry, input_ids)
        return all(
            matches_prefix(entry, input_ids[row])
            for row in range(int(input_ids.shape[0]))
        )
    rows = list(input_ids)
    if rows and isinstance(rows[0], int):
        return matches_prefix(entry, rows)
    return all(matches_prefix(entry, row) for row in rows)


def _copy_options(base):
    from kivi_sink.prototype import LayerOptions

    if isinstance(base, LayerOptions):
        return LayerOptions(**dict(base.__dict__))
    return LayerOptions(**dict(base))


def validate_entry_against_options(
    options,
    entry: Optional[PrefixEntry],
) -> None:
    """Fail early when the plan was not built for this registry entry's ``fp``."""
    if entry is None:
        return
    values = options.values() if isinstance(options, Mapping) else options
    for index, option in enumerate(values):
        base_fp = int(getattr(option, "force_prefix", 0))
        budget = int(getattr(option, "budget", 0))
        if budget > 0 and base_fp != entry.fp:
            raise ValueError(
                f"layer {index}: plan force_prefix={base_fp} but registry "
                f"entry fp={entry.fp}; rebuild the plan with force_prefix="
                f"{entry.fp} (or clear --prefix_registry)"
            )


def apply_prefix_to_model(
    model,
    entry: Optional[PrefixEntry],
    input_ids: Union[torch.Tensor, Sequence[Sequence[int]]],
) -> Dict[str, object]:
    """Validate the batch prefix and rewrite ``m2_options`` from base options.

    Returns per-call statistics.  A batch is all-or-nothing: if any row does
    not start with the registered ids, the whole batch degrades to ``fp = 0``
    (the selection is batched, so mixed prefix lengths are not representable
    without a per-row mask).  The per-layer FP budget ``budget = fp + P_l`` is
    kept unchanged in both cases: on a match the ``fp`` slots are forced to the
    leading prefix, on a mismatch they are merged uniformly into the online
    scattered budget (``P_l' = P_l + fp``, ``force_prefix = 0``).
    """
    if entry is None:
        return {
            "entry_fp": None,
            "used_fp": None,
            "reallocated_fp": None,
            "batch_size": None,
            "matched_rows": None,
            "degraded": None,
            "updated_layers": 0,
        }

    if torch.is_tensor(input_ids):
        batch_size = 1 if input_ids.dim() == 1 else int(input_ids.shape[0])
    else:
        rows = list(input_ids)
        batch_size = 1 if rows and isinstance(rows[0], int) else len(rows)

    matched = bool(batch_matches_prefix(entry, input_ids))
    used_fp = entry.fp if matched else 0
    # Slots moved from the forced prefix into the scattered online budget.
    reallocated_fp = entry.fp - used_fp

    updated_layers = 0
    for layer in model.model.layers:
        attention = layer.self_attn
        base = getattr(attention, "m2_base_options", None)
        if base is None:
            raise RuntimeError(
                "apply_prefix_to_model requires enable_fake_quant(), which "
                "stores attention.m2_base_options"
            )
        base_budget = int(getattr(base, "budget", 0))
        if base_budget == 0:
            continue
        base_fp = int(getattr(base, "force_prefix", 0))
        if base_fp != entry.fp:
            raise ValueError(
                f"plan force_prefix={base_fp} but registry entry fp={entry.fp}; "
                "rebuild the plan for this entry"
            )
        option = _copy_options(base)
        option.force_prefix = used_fp
        # Keep B_l = fp + P_l fixed: the fp prefix slots become scattered slots
        # on mismatch (P_l' = P_l + fp) instead of shrinking the budget.
        option.budget = base_budget
        option.validate()
        attention.m2_options = option
        updated_layers += 1

    return {
        "entry_fp": int(entry.fp),
        "used_fp": int(used_fp),
        "reallocated_fp": int(reallocated_fp),
        "batch_size": int(batch_size),
        "matched_rows": int(batch_size) if matched else 0,
        "degraded": not matched,
        "updated_layers": updated_layers,
    }


def merge_prefix_stats(total: Optional[Dict[str, object]], update: Dict[str, object]) -> Dict[str, object]:
    """Accumulate per-batch statistics for a run record."""
    if total is None:
        total = {
            "entry_fp": update.get("entry_fp"),
            "sequences": 0,
            "matched_sequences": 0,
            "degraded_sequences": 0,
            "batches": 0,
            "used_fp": {},
        }
    if update.get("entry_fp") is None:
        return total
    batch_size = int(update.get("batch_size") or 0)
    matched_rows = int(update.get("matched_rows") or 0)
    total["batches"] = int(total.get("batches", 0)) + 1
    total["sequences"] = int(total.get("sequences", 0)) + batch_size
    total["matched_sequences"] = int(total.get("matched_sequences", 0)) + matched_rows
    total["degraded_sequences"] = int(total.get("degraded_sequences", 0)) + (
        batch_size - matched_rows
    )
    used_fp = update.get("used_fp")
    if used_fp is not None:
        hist = total.setdefault("used_fp", {})
        hist[str(used_fp)] = int(hist.get(str(used_fp), 0)) + batch_size
    return total
