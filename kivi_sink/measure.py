# coding=utf-8
"""Measure per-layer ``A_l`` and ``E_l`` with the fake-quant prototype (M2).

Both quantities are extracted from one prefill pass per calibration text:

- ``A_l``: top-M attention mass share.  With ``score_mode="residual"`` the
  first ``force_prefix`` positions are excluded from the top-M selection and
  the share is normalised by the residual total (see
  :mod:`kivi_sink.sink_score`);
- ``E_l``: KIVI normalised reconstruction error ``||x_hat - x||^2 / ||x||^2``
  with the same per-channel K / per-token V fake quantiser used by the
  prototype.

The model must already be a KIVI model (``LlamaForCausalLM_KIVI``); the caller
patches it with :func:`kivi_sink.prototype.enable_fake_quant`.  This module sets
``budget=0`` options so calibration never protects anything.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch

from kivi_sink.prototype import (
    LayerOptions,
    collect_last_stats,
    enable_fake_quant,
)
from kivi_sink.sink_score import top_m_share

__all__ = ["measure_layer_statistics"]


def _tokenize(tokenizer, text: str, max_length: int, device: torch.device) -> torch.Tensor:
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
        add_special_tokens=True,
    )
    return encoded.input_ids.to(device)


def measure_layer_statistics(
    model,
    tokenizer,
    texts: Sequence[str],
    *,
    max_length: int = 512,
    top_m: int = 4,
    force_prefix: int = 0,
    score_mode: str = "residual",
    collect_errors: bool = True,
    query_fraction: float = 0.25,
) -> Dict[str, object]:
    """Return ``{"a_l", "e_l", "samples", "num_layers"}``.

    ``texts`` are processed one at a time (batch=1), which matches the M1
    calibration contract and keeps padding out of the scores.  Texts shorter
    than ``force_prefix + top_m`` are skipped with a warning.
    """
    if score_mode not in ("full", "residual"):
        raise ValueError(f"score_mode must be 'full' or 'residual', got {score_mode!r}")
    if top_m < 1:
        raise ValueError(f"top_m must be >= 1, got {top_m}")
    if force_prefix < 0:
        raise ValueError(f"force_prefix must be >= 0, got {force_prefix}")
    if not (0.0 < query_fraction <= 1.0):
        raise ValueError(
            f"query_fraction must be in (0, 1], got {query_fraction}"
        )
    import warnings

    device = next(model.parameters()).device
    num_layers = len(model.model.layers)
    options = LayerOptions(
        budget=0,
        force_prefix=0,
        query_fraction=query_fraction,
        collect_scores=True,
        collect_error=collect_errors,
    )
    enable_fake_quant(model, options)

    a_values: List[List[float]] = [[] for _ in range(num_layers)]
    e_values: List[List[float]] = [[] for _ in range(num_layers)]
    used = 0
    with torch.no_grad():
        for text in texts:
            input_ids = _tokenize(tokenizer, text, max_length, device)
            num_tokens = int(input_ids.shape[1])
            if num_tokens < force_prefix + top_m:
                warnings.warn(
                    f"skipping calibration text with {num_tokens} tokens "
                    f"(< force_prefix+top_m={force_prefix + top_m})",
                    stacklevel=2,
                )
                continue
            model(input_ids=input_ids, use_cache=False)
            stats = collect_last_stats(model)
            if len(stats) != num_layers:
                raise RuntimeError(
                    f"collected stats for {len(stats)} layers, expected {num_layers}"
                )
            exclude = force_prefix if score_mode == "residual" else 0
            for layer in range(num_layers):
                entry = stats[layer]
                if "scores" not in entry or (collect_errors and "error" not in entry):
                    raise RuntimeError(
                        "prototype did not record the requested stats; was the "
                        "model patched by enable_fake_quant?"
                    )
                scores = entry["scores"]
                share = top_m_share(
                    scores,
                    top_m,
                    normalize=True,
                    exclude_prefix=exclude,
                )
                a_values[layer].append(float(share.mean()))
                if collect_errors:
                    e_values[layer].append(
                        float(entry["error"]["e_k"] + entry["error"]["e_v"])
                    )
            used += 1

    if used == 0:
        raise RuntimeError("no calibration text was long enough")
    a_l = [sum(values) / len(values) for values in a_values]
    e_l = (
        [sum(values) / len(values) for values in e_values]
        if collect_errors
        else None
    )
    return {
        "a_l": a_l,
        "e_l": e_l,
        "samples": used,
        "num_layers": num_layers,
        "score_mode": score_mode,
        "force_prefix": force_prefix,
        "top_m": top_m,
        "max_length": max_length,
        "query_fraction": query_fraction,
    }
