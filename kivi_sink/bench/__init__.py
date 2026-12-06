# coding=utf-8
"""Evaluation and analysis layer for SinkBudget.

The modules in this sub-package *measure* things; they do not implement the
mechanism.  Everything that actually changes how the KV cache is quantised
stays in the parent :mod:`kivi_sink` package:

``calibration``
    M1 runner: offline attention statistics and layer sink scores.
``report``
    M1 metric report over a calibration artifact.
``measure``
    per-layer ``A_l`` / ``E_l`` measured through the fake-quant prototype.
``proxy_metrics``
    residual top-``m`` overlap between an exact score and a proxy.
``niah``
    <=8k single-needle NIAH case construction and scoring.
``m3`` / ``m4``
    the frozen M3 main matrix and the M4 mode registry, plus result
    aggregation.

Nothing here is imported by ``models/`` or ``quant/``; the KIVI inference path
is untouched.  Importing this package must not change global state.
"""

__all__ = []
