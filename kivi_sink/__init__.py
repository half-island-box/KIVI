# coding=utf-8
"""SinkBudget research package.

M1 scope: read-only attention statistics and token/layer sink scores.
M2 scope: pure-torch fake-quant K/V, layer budget plans, online token
selection, and a monkeypatchable fake-quant attention prototype.
M4 scope: **closed** (2026-12-08).  The decode observation window and dynamic
slots produced no measurable gain; their modules are archived and no main-path
code imports them.
M4.5 scope: the fixed FP budget ``B_l = fp + P_l + R``, automatic prefix
detection/registry, and residual-aware prefill selection.  The M4 runner now
supports only the static family (``kivi_default`` / ``combined_static``).
M5 scope: an opt-in logical dual-pool cache (compact quantised codes + scattered
FP protection + recent window), segmented attention with an online softmax
merge, and logical memory accounting.  It stays off unless
``LayerOptions.dual_pool`` is set; the M4 ``DynamicOverlay`` path is retired.

Everything in this package is opt-in.  The KIVI inference path is not modified
and no module here is imported by ``models/`` or ``quant/``.  Calibration runs
in a separate process against a plain Hugging Face model; the functions in
:mod:`kivi_sink.attention_stats` and :mod:`kivi_sink.sink_score` are pure tensor
operations.  M2's :mod:`kivi_sink.prototype` patches attention instances at
runtime and is only imported by the experiment runner.

Importing this package must not change global state (RNG, default dtype,
``torch.backends.*``); calibration seeds are only used inside local generators.
"""

__all__ = []
