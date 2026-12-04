# coding=utf-8
"""SinkBudget research package.

M1 scope: read-only attention statistics and token/layer sink scores.
M2 scope: pure-torch fake-quant K/V, layer budget plans, online token
selection, and a monkeypatchable fake-quant attention prototype.
M4 scope: an opt-in decode observation window, dynamic FP slots, threshold /
score-rank keep-quantize policies, and decode-side counters.  It stays off
unless ``LayerOptions.decode_policy`` is set, so M3 numerics are unchanged.
M5 scope: an opt-in logical dual-pool cache (compact quantised codes + scattered
FP protection + recent window), segmented attention with an online softmax
merge, and logical memory accounting.  It stays off unless
``LayerOptions.dual_pool`` is set.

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
