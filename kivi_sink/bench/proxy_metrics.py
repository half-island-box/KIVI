# coding=utf-8
"""Proxy-validity metrics for sink token *selection* (M1/M2).

The calibration report's global token Spearman averages over the whole
sequence, so it is dominated by the forced-protection prefix: exact attention
concentrates most of its mass on the first tokens, while the key-norm proxy
spreads almost uniformly across the sequence.  That makes the headline
correlation strongly negative even when the proxy is only being asked to rank
the *residual* (post-prefix) tokens, which is all the runtime selector does.

The metric that actually matches :func:`kivi_sink.selection.select_tokens` is
the overlap between the proxy's top-``m`` and the exact top-``m`` on the
eligible (residual) positions:

- ``recall@m``      = ``|exact_top_m ∩ proxy_top_m| / m`` — fraction of true
  sinks the proxy would have protected;
- ``jaccard@m``     = ``|∩| / |∪|``;
- ``chance_recall`` = ``m / n_eligible`` — expected ``recall@m`` of a random
  ranker, shown so the overlap can be read against a chance floor.

High ``recall@m`` is a necessary (not sufficient) condition for the proxy to be
worth replacing the exact attention score in the flash path.
"""

from __future__ import annotations

from typing import Dict

import torch

from kivi_sink.sink_score import top_m_indices

__all__ = ["top_m_overlap"]


def _flat_cpu(scores) -> torch.Tensor:
    tensor = scores if torch.is_tensor(scores) else torch.as_tensor(scores)
    return tensor.detach().to("cpu").float().reshape(-1)


def top_m_overlap(
    exact_scores,
    proxy_scores,
    m: int,
    exclude_prefix: int = 0,
) -> Dict[str, float]:
    """Top-``m`` overlap between an exact score and a proxy score (one row).

    Args:
        exact_scores: per-token exact attention scores, shape ``[T]``.
        proxy_scores: per-token proxy scores (e.g. key norm), shape ``[T]``.
        m: number of protected slots to compare.
        exclude_prefix: leading positions that are always protected and thus
            not part of the selection problem (matches ``force_prefix``).

    Returns:
        ``{"recall", "jaccard", "chance_recall", "m", "eligible"}``.  When the
        residual has fewer than ``m`` eligible tokens the three ratios are
        ``nan`` (there is no valid top-``m`` to compare).
    """
    if not isinstance(m, int) or isinstance(m, bool) or m < 1:
        raise ValueError(f"m must be a positive int, got {m!r}")
    if not isinstance(exclude_prefix, int) or isinstance(exclude_prefix, bool):
        raise TypeError(
            f"exclude_prefix must be an int, got {type(exclude_prefix).__name__}"
        )
    if exclude_prefix < 0:
        raise ValueError(f"exclude_prefix must be >= 0, got {exclude_prefix}")

    exact = _flat_cpu(exact_scores)
    proxy = _flat_cpu(proxy_scores)
    if exact.shape != proxy.shape:
        raise ValueError(
            f"exact ({tuple(exact.shape)}) and proxy ({tuple(proxy.shape)}) "
            "must have the same shape"
        )

    total = int(exact.numel())
    eligible = total - min(exclude_prefix, total)
    if eligible < m:
        nan = float("nan")
        return {
            "recall": nan,
            "jaccard": nan,
            "chance_recall": nan,
            "m": m,
            "eligible": eligible,
        }

    exact_idx = {
        int(index) for index in top_m_indices(exact, m, exclude_prefix=exclude_prefix)
    }
    proxy_idx = {
        int(index) for index in top_m_indices(proxy, m, exclude_prefix=exclude_prefix)
    }
    intersection = exact_idx & proxy_idx
    union = exact_idx | proxy_idx
    return {
        "recall": len(intersection) / m,
        "jaccard": len(intersection) / len(union) if union else 0.0,
        "chance_recall": m / eligible,
        "m": m,
        "eligible": eligible,
    }
