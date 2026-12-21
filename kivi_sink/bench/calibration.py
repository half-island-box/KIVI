#!/usr/bin/env python3
# coding=utf-8
"""M1 calibration runner: collect attention statistics and layer sink scores.

This entry point runs in its own process and never touches the KIVI inference
path.  It loads a plain Hugging Face model, runs a single prefill forward per
calibration sample, and writes per-layer token scores / ``A_l`` statistics to
JSON (plus a CSV summary).

Modes
-----
``exact``
    Eager attention with ``output_attentions=True``.  Exact, but materialises
    the full attention matrix per layer, so keep ``--max-length`` small; treat
    it as a diagnostic and as ground truth for proxy validation.
``proxy``
    SDPA attention without attention weights; a read-only forward hook captures
    ``self_attn.k_proj`` outputs and the per-token key norm is used as the sink
    proxy.  Key norms are RoPE-invariant, so this is flash-compatible.
``both``
    Eager pass that computes exact attention and the proxy at the same time,
    plus per-layer Spearman correlations between them.

Calibration data
----------------
The default source is LongBench ``narrativeqa`` (not in the LongBench or
LongBench-E evaluation task lists, so calibration and test data stay
disjoint).  ``--calibration-jsonl`` accepts a held-out JSONL file with a
``text`` field (or ``context``/``input`` fields).  ``--synthetic`` generates
random Q/K tensors and needs no model or dataset, which makes the full pipeline
smoke-testable on a CPU-only machine.

Examples
--------
Synthetic smoke test (no model, no network)::

    python -m kivi_sink.bench.calibration --synthetic \
        --output results/sink/calibration/synthetic.json

Exact attention + proxy correlation on a short diagnostic window::

    python -m kivi_sink.bench.calibration \
        --model LLM-Research/Meta-Llama-3.1-8B-Instruct --mode both \
        --max-length 512 --samples 8 \
        --output results/sink/calibration/llama31_both.json

Long-context proxy pass::

    python -m kivi_sink.bench.calibration \
        --model LLM-Research/Meta-Llama-3.1-8B-Instruct --mode proxy \
        --max-length 4096 --samples 16 \
        --output results/sink/calibration/llama31_proxy.json

The first tokens usually absorb most of the attention mass.  ``--force-prefix K``
treats them as an always-protected prefix, reports the prefix share ``c_l`` and
a *residual* ``A_l`` computed after removing those ``K`` positions::

    python -m kivi_sink.bench.calibration \
        --model LLM-Research/Meta-Llama-3.1-8B-Instruct --mode both \
        --max-length 512 --samples 8 --force-prefix 2 \
        --output results/sink/calibration/llama31_both_prefix2.json
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from kivi_sink.attention_stats import (
    attention_mass_from_weights,
    causal_attention_mass,
    key_norm_scores,
    key_norm_scores_from_projection,
)
from kivi_sink.bench.proxy_metrics import top_m_overlap
from kivi_sink.sampled_query_proxy import (
    apply_rope_qk,
    sampled_query_attention_scores,
)
from kivi_sink.prefix_registry import (
    DEFAULT_PREFIX_K_MAX,
    DEFAULT_PREFIX_TAU,
    DEFAULT_PREFIX_THETA,
    PrefixEntry,
    PrefixRegistry,
    compute_calibration_hash,
    detect_prefix,
    detect_prefix_bootstrap,
    hash_text,
    registry_key,
)
from kivi_sink.sink_score import (
    aggregate_layer_statistics,
    layer_sink_scores,
    mean_pairwise_spearman,
    prefix_mass_share,
    spearman_correlation,
)
from utils.device_utils import resolve_device

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "sink" / "calibration"

# Default calibration task: LongBench English long-context task that is not part
# of either the default 8-task or the LongBench-E 13-task evaluation sets.
DEFAULT_CALIBRATION_TASK = "narrativeqa"

# Tasks used by pred_long_bench.py (default set and --e set).  Calibration must
# stay disjoint from these unless --allow-eval-task is passed explicitly.
EVAL_TASKS = frozenset(
    {
        "qasper",
        "multifieldqa_en",
        "hotpotqa",
        "2wikimqa",
        "gov_report",
        "multi_news",
        "trec",
        "triviaqa",
        "samsum",
        "passage_count",
        "passage_retrieval_en",
        "lcc",
        "repobench-p",
        "qmsum",
    }
)

SCHEMA_VERSION = 1
_K_PROJ_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn\.k_proj$")
_SELF_ATTN_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn$")
_DTYPE_CHOICES = ("auto", "float16", "bfloat16", "float32")


@dataclass
class _SampleResult:
    """Scores collected for one calibration sample."""

    sample_id: str
    num_tokens: int
    exact: Optional[Dict[int, torch.Tensor]] = None
    proxy: Optional[Dict[int, torch.Tensor]] = None
    # Leading token ids, kept for the prefix registry (M4.5).
    prefix_ids: Optional[List[int]] = None


# ---------------------------------------------------------------------------
# read-only k_proj capture (calibration process only)
# ---------------------------------------------------------------------------


class KProjCapture:
    """Capture ``self_attn.k_proj`` outputs without modifying the model.

    Supports Llama/Mistral/Qwen2-style module names
    (``...layers.<i>.self_attn.k_proj``).  Hooks only read the projection
    output and are always removed by :meth:`stop`.
    """

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.captured: Dict[int, torch.Tensor] = {}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._targets: List[Tuple[int, torch.nn.Module]] = self._discover()

    def _discover(self) -> List[Tuple[int, torch.nn.Module]]:
        targets: Dict[int, torch.nn.Module] = {}
        for name, module in self.model.named_modules():
            match = _K_PROJ_PATTERN.search(name)
            if match is not None:
                targets[int(match.group(1))] = module
        if not targets:
            raise RuntimeError(
                "no 'layers.<i>.self_attn.k_proj' modules found; the proxy "
                "mode currently supports Llama/Mistral/Qwen2-style models"
            )
        return sorted(targets.items())

    def _hook(self, layer: int):
        def capture(module, inputs, output):
            self.captured[layer] = output.detach()

        return capture

    def start(self) -> "KProjCapture":
        if self._handles:
            raise RuntimeError("KProjCapture is already started")
        for layer, module in self._targets:
            self._handles.append(module.register_forward_hook(self._hook(layer)))
        return self

    def stop(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def clear(self) -> None:
        self.captured = {}

    def __enter__(self) -> "KProjCapture":
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()

    @property
    def num_layers(self) -> int:
        return len(self._targets)


class SampledQueryCapture:
    """Flash-compatible proxy via sampled query attention rows.

    Hooks only read tensors that already exist inside the attention forward:
    the pre-RoPE ``q_proj`` / ``k_proj`` outputs and the rotation embeddings
    (``position_embeddings`` kwarg in transformers >= 4.43, or the layer's
    ``rotary_emb`` output in older versions).  A forward hook on ``self_attn``
    applies RoPE and computes :func:`sampled_query_attention_scores` right after
    the layer's attention runs, then releases the captured tensors.

    Works for both eager (``--mode both``) and SDPA (``--mode proxy``) models.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        num_queries: int = 16,
        query_fraction: float = 0.25,
        query_mode: str = "stratified",
        seed: int = 0,
        chunk_size: Optional[int] = None,
    ):
        self.model = model
        self.num_queries = int(num_queries)
        self.query_fraction = float(query_fraction)
        self.query_mode = str(query_mode)
        self.seed = int(seed)
        self.chunk_size = int(chunk_size) if chunk_size else None
        self.scores: Dict[int, torch.Tensor] = {}
        self._pending: Dict[int, Dict[str, torch.Tensor]] = {}
        self._valid_mask: Optional[torch.Tensor] = None
        self._query_positions: Optional[torch.Tensor] = None
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._targets = self._discover()

    def _discover(self) -> List[Tuple[int, torch.nn.Module]]:
        targets: Dict[int, torch.nn.Module] = {}
        for name, module in self.model.named_modules():
            match = _SELF_ATTN_PATTERN.search(name)
            if match is not None:
                targets[int(match.group(1))] = module
        if not targets:
            raise RuntimeError(
                "no 'layers.<i>.self_attn' modules found; sampled_query proxy "
                "supports Llama/Mistral/Qwen2-style models"
            )
        for layer, module in targets.items():
            if not hasattr(module, "q_proj") or not hasattr(module, "k_proj"):
                raise RuntimeError(
                    f"layer {layer} self_attn has no q_proj/k_proj; "
                    "sampled_query proxy requires standard HF attention modules"
                )
        return sorted(targets.items())

    def set_context(
        self,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        query_positions: Optional[torch.Tensor] = None,
    ) -> None:
        """Set per-sample mask/positions before running a forward pass."""
        self._valid_mask = None if valid_mask is None else valid_mask.detach().bool().cpu()
        self._query_positions = (
            None if query_positions is None else query_positions.detach().long().cpu()
        )

    def _pending_for(self, layer: int) -> Dict[str, torch.Tensor]:
        return self._pending.setdefault(layer, {})

    def _make_qk_hook(self, layer: int, key: str):
        def capture(module, inputs, output):
            self._pending_for(layer)[key] = output.detach()

        return capture

    def _make_pos_emb_pre_hook(self, layer: int):
        def capture(module, args, kwargs):
            embeddings = kwargs.get("position_embeddings")
            if embeddings is not None:
                cos, sin = embeddings
                pending = self._pending_for(layer)
                pending["cos"] = cos.detach()
                pending["sin"] = sin.detach()

        return capture

    def _make_rotary_hook(self, layer: int):
        def capture(module, inputs, output):
            cos, sin = output
            pending = self._pending_for(layer)
            pending["cos"] = cos.detach()
            pending["sin"] = sin.detach()

        return capture

    def _make_attn_post_hook(self, layer: int, num_heads: int, num_kv_heads: int, head_dim: int):
        def compute(module, inputs, output):
            pending = self._pending.pop(layer, {})
            if "q" not in pending or "k" not in pending:
                return
            if "cos" not in pending or "sin" not in pending:
                raise RuntimeError(
                    f"layer {layer}: sampled_query proxy could not find rotation "
                    "embeddings (position_embeddings or rotary_emb); unsupported "
                    "transformers version/model layout"
                )
            q_raw = pending["q"]
            k_raw = pending["k"]
            batch, seq_len = int(q_raw.shape[0]), int(q_raw.shape[1])
            query = q_raw.view(batch, seq_len, num_heads, head_dim).transpose(1, 2)
            key = k_raw.view(batch, seq_len, num_kv_heads, head_dim).transpose(1, 2)
            cos = pending["cos"]
            sin = pending["sin"]
            # Match the model dtype during RoPE, then let the proxy upcast.
            query, key = apply_rope_qk(query, key, cos, sin)
            if self._query_positions is not None:
                positions = self._query_positions
            else:
                positions = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(batch, -1)
            positions = positions.to(device=query.device)
            valid_mask = None
            if self._valid_mask is not None:
                valid_mask = self._valid_mask.to(device=query.device)
            scores = sampled_query_attention_scores(
                query,
                key,
                positions,
                valid_mask=valid_mask,
                num_queries=self.num_queries,
                query_fraction=self.query_fraction,
                mode=self.query_mode,
                seed=self.seed,
                chunk_size=self.chunk_size,
            )
            self.scores[layer] = scores[0].float().cpu()
            self._pending.pop(layer, None)

        return compute

    def start(self) -> "SampledQueryCapture":
        if self._handles:
            raise RuntimeError("SampledQueryCapture is already started")
        config = getattr(self.model, "config", None)
        if config is None:
            raise RuntimeError("model has no config; cannot infer head layout")
        num_heads = int(config.num_attention_heads)
        num_kv_heads = int(getattr(config, "num_key_value_heads", None) or num_heads)
        head_dim = getattr(config, "head_dim", None)
        if not head_dim:
            head_dim = int(config.hidden_size) // num_heads
        head_dim = int(head_dim)
        for layer, module in self._targets:
            self._handles.append(
                module.q_proj.register_forward_hook(self._make_qk_hook(layer, "q"))
            )
            self._handles.append(
                module.k_proj.register_forward_hook(self._make_qk_hook(layer, "k"))
            )
            self._handles.append(
                module.register_forward_pre_hook(
                    self._make_pos_emb_pre_hook(layer), with_kwargs=True
                )
            )
            rotary = getattr(module, "rotary_emb", None)
            if rotary is not None:
                self._handles.append(
                    rotary.register_forward_hook(self._make_rotary_hook(layer))
                )
            self._handles.append(
                module.register_forward_hook(
                    self._make_attn_post_hook(
                        layer, num_heads, num_kv_heads, head_dim
                    )
                )
            )
        return self

    def stop(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._pending.clear()

    def clear(self) -> None:
        self.scores = {}
        self._pending.clear()

    def __enter__(self) -> "SampledQueryCapture":
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()

    @property
    def num_layers(self) -> int:
        return len(self._targets)


# ---------------------------------------------------------------------------
# calibration data
# ---------------------------------------------------------------------------


def _text_from_record(record: Dict[str, object], text_field: Optional[str]) -> str:
    if text_field:
        value = record.get(text_field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"record has no non-empty string field {text_field!r}; keys: "
                f"{sorted(record)}"
            )
        return value

    text = record.get("text")
    if isinstance(text, str) and text.strip():
        return text

    parts = []
    for field in ("context", "input"):
        value = record.get(field)
        if isinstance(value, str) and value.strip():
            parts.append(value)
    if not parts:
        raise ValueError(
            "record has no 'text' field and no non-empty 'context'/'input' "
            f"fields; keys: {sorted(record)}. Pass --text-field to select one."
        )
    return "\n\n".join(parts)


def load_calibration_records(args: argparse.Namespace) -> List[Dict[str, str]]:
    """Load calibration texts from JSONL or LongBench.

    Returns a deterministic list of ``{"id": str, "text": str}`` dictionaries.
    LongBench records are taken in dataset order (first ``--samples`` rows), so
    repeated runs see the same samples.
    """
    if args.calibration_jsonl and args.longbench_task:
        raise ValueError("pass either --calibration-jsonl or --longbench-task, not both")

    if args.calibration_jsonl:
        path = Path(os.path.expanduser(args.calibration_jsonl))
        records: List[Dict[str, str]] = []
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{path}:{line_number}: invalid JSON ({exc})"
                    ) from exc
                text = _text_from_record(record, args.text_field)
                sample_id = str(
                    record.get("_id")
                    or record.get("id")
                    or f"{path.stem}-{len(records)}"
                )
                records.append({"id": sample_id, "text": text})
                if len(records) >= args.samples:
                    break
        if not records:
            raise ValueError(f"{path} contains no calibration records")
        return records

    task = args.longbench_task or DEFAULT_CALIBRATION_TASK
    if task in EVAL_TASKS and not args.allow_eval_task:
        raise ValueError(
            f"LongBench task {task!r} is part of the evaluation set; choose a "
            "task outside EVAL_TASKS or pass --allow-eval-task deliberately "
            f"(evaluation tasks: {sorted(EVAL_TASKS)})"
        )

    from utils.modelscope_hub import load_long_bench_task

    dataset = load_long_bench_task(
        task,
        data_source=args.data_source,
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
    )
    records = []
    for index in range(min(args.samples, len(dataset))):
        record = dict(dataset[index])
        text = _text_from_record(record, args.text_field)
        sample_id = str(record.get("_id") or f"{task}-{index}")
        records.append({"id": sample_id, "text": text})
    if not records:
        raise ValueError(f"LongBench task {task!r} returned no samples")
    return records


def _maybe_chat_template(
    text: str,
    tokenizer,
    model_name: Optional[str],
    mode: str,
    system_prompt: Optional[str] = None,
) -> str:
    """Mirror the LongBench entry point's Llama-3-Instruct chat template."""
    if mode == "none":
        if system_prompt:
            raise ValueError(
                "--system-prompt requires a chat template (--chat-template "
                "auto/always), not 'none'"
            )
        return text
    should_apply = mode == "always"
    if mode == "auto":
        lowered = (model_name or "").lower()
        should_apply = "llama-3" in lowered and "instruct" in lowered
    if not should_apply:
        if system_prompt:
            raise ValueError(
                "--system-prompt requires the chat template to be applied; "
                "use --chat-template always"
            )
        return text
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": text})
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def _tokenize_text(text: str, tokenizer, args: argparse.Namespace):
    """Tokenize one calibration text, optionally without special tokens (E1)."""
    return tokenizer(
        text,
        truncation=True,
        max_length=args.max_length,
        return_tensors="pt",
        add_special_tokens=not bool(getattr(args, "no_special_tokens", False)),
    )


# ---------------------------------------------------------------------------
# model execution
# ---------------------------------------------------------------------------


def _resolve_dtype(spec: str, device: torch.device) -> torch.dtype:
    if spec == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[spec]


def _resolve_model_path(args: argparse.Namespace) -> str:
    from utils.modelscope_hub import resolve_model_path

    return resolve_model_path(
        args.model,
        model_source=args.model_source,
        cache_dir=args.cache_dir,
    )


def _load_model(path: str, dtype: torch.dtype, device: torch.device, eager: bool):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=dtype,
        attn_implementation="eager" if eager else "sdpa",
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def _proxy_scores(
    capture: KProjCapture, config
) -> Dict[int, torch.Tensor]:
    num_kv_heads = getattr(config, "num_key_value_heads", None)
    if not num_kv_heads:
        num_kv_heads = config.num_attention_heads
    head_dim = getattr(config, "head_dim", None)
    if not head_dim:
        head_dim = config.hidden_size // config.num_attention_heads
    return {
        layer: key_norm_scores_from_projection(projection, num_kv_heads, head_dim)[0]
        .float()
        .cpu()
        for layer, projection in capture.captured.items()
    }


def _sampled_proxy_scores(
    capture: SampledQueryCapture,
) -> Dict[int, torch.Tensor]:
    return {layer: score.float().cpu() for layer, score in capture.scores.items()}

# 模型跑前向并收集sink数据
def _collect_model_scores(
    args: argparse.Namespace,
) -> Tuple[List[_SampleResult], List[str], Dict[str, object]]:
    device = resolve_device(args.device)
    dtype = _resolve_dtype(args.dtype, device)
    path = _resolve_model_path(args)
    eager = args.mode in ("exact", "both")
    model, tokenizer = _load_model(path, dtype, device, eager=eager)

    capture = None
    proxy_method = str(getattr(args, "proxy_method", "key_norm"))
    if args.mode in ("proxy", "both"):
        if proxy_method == "sampled_query":
            capture = SampledQueryCapture(
                model,
                num_queries=int(getattr(args, "num_proxy_queries", 16)),
                query_fraction=float(args.query_fraction),
                query_mode=str(getattr(args, "proxy_query_mode", "stratified")),
                seed=int(getattr(args, "proxy_query_seed", 0) or 0),
                chunk_size=int(getattr(args, "proxy_chunk_size", 0) or 0) or None,
            )
        else:
            capture = KProjCapture(model)

    texts = load_calibration_records(args) # 记载校准数据
    results: List[_SampleResult] = []
    skipped: List[str] = []

    try:
        for record in texts:
            text = _maybe_chat_template(
                record["text"],
                tokenizer,
                args.model,
                args.chat_template,
                getattr(args, "system_prompt", None),
            )
            encoded = _tokenize_text(text, tokenizer, args)
            input_ids = encoded.input_ids.to(device)
            attention_mask = encoded.attention_mask.to(device)
            num_tokens = int(input_ids.shape[1])

            required = args.top_m + args.force_prefix # required = 固定前缀的精度保留 + top_m
            if num_tokens < required: # 该seq长度不足以容纳前缀排除 + top_m 则跳过
                skipped.append(record["id"])
                print(
                    f"[calibration] skipping {record['id']}: {num_tokens} tokens "
                    f"< top_m+force_prefix={required}",
                    file=sys.stderr,
                )
                continue

            if capture is not None:
                capture.clear()
                if isinstance(capture, SampledQueryCapture):
                    capture.set_context(valid_mask=attention_mask)
                capture.start()
            try:
                with torch.no_grad():
                    # 模型前向
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                        output_attentions=eager,
                    )
            finally:
                if capture is not None:
                    capture.stop()

            exact = None
            if eager:
                # outputs.attentions: 每层一个[batch, heads, T, T]
                weights = getattr(outputs, "attentions", None)
                if not weights:
                    raise RuntimeError(
                        "model did not return attention weights; exact mode needs "
                        "a Hugging Face model with eager attention"
                    )
                # exact模式下，取每一层的attention权重
                exact = {
                    layer: attention_mass_from_weights(
                        weight, args.query_fraction
                    )[0]
                    .float()
                    .cpu()
                    for layer, weight in enumerate(weights)
                }

            proxy = None
            if capture is not None:
                if isinstance(capture, SampledQueryCapture):
                    proxy = _sampled_proxy_scores(capture)
                else:
                    proxy = _proxy_scores(capture, model.config) # capture.captured 算 key norm
                if exact is not None and set(proxy) != set(exact):
                    raise RuntimeError(
                        "captured k_proj layers do not match attention layers: "
                        f"proxy={sorted(proxy)} exact={sorted(exact)}"
                    )

            keep_ids = max(
                int(getattr(args, "prefix_k_max", DEFAULT_PREFIX_K_MAX) or 0),
                int(args.force_prefix),
                1,
            )
            results.append(
                # 同时装exact 和 proxy
                _SampleResult(
                    sample_id=record["id"],
                    num_tokens=num_tokens,
                    exact=exact,
                    proxy=proxy,
                    prefix_ids=(
                        input_ids[0, :keep_ids].tolist()
                        if input_ids.shape[1] >= keep_ids
                        else input_ids[0].tolist()
                    ),
                )
            )

            del outputs
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        if capture is not None:
            capture.stop()

    if not results:
        raise RuntimeError(
            "no calibration sample was long enough for top_m; lower --top-m or "
            "use longer calibration texts"
        )

    template_marker = (
        f"mode={getattr(args, 'chat_template', 'auto')};"
        f"bos={'off' if getattr(args, 'no_special_tokens', False) else 'on'};"
        f"system={getattr(args, 'system_prompt', None) or ''};"
        f"template={getattr(tokenizer, 'chat_template', '') or 'none'}"
    )
    metadata: Dict[str, object] = {
        "model_path": path,
        "num_decoder_layers": int(model.config.num_hidden_layers),
        "dtype": str(dtype),
        # Registry key component: changing the template, BOS handling or
        # system prompt must invalidate fp.
        "template_hash": hash_text(template_marker),
        "template_marker": template_marker,
        "chat_template_mode": str(getattr(args, "chat_template", "auto")),
        "no_special_tokens": bool(getattr(args, "no_special_tokens", False)),
        "system_prompt": getattr(args, "system_prompt", None),
        "proxy_method": proxy_method,
        "proxy_num_queries": (
            int(getattr(args, "num_proxy_queries", 16))
            if proxy_method == "sampled_query"
            else None
        ),
        "proxy_query_mode": (
            str(getattr(args, "proxy_query_mode", "stratified"))
            if proxy_method == "sampled_query"
            else None
        ),
        "proxy_chunk_size": (
            int(getattr(args, "proxy_chunk_size", 0) or 0) or None
            if proxy_method == "sampled_query"
            else None
        ),
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results, skipped, metadata


def _collect_synthetic_scores(
    args: argparse.Namespace,
) -> Tuple[List[_SampleResult], List[str], Dict[str, object]]:
    """Random Q/K pass; exercises the full pipeline without transformers."""
    if args.max_length < args.top_m + args.force_prefix:
        raise ValueError(
            "--max-length must be >= --top-m + --force-prefix"
        )
    query_heads, kv_heads, head_dim = 4, 2, 16
    want_exact = args.mode in ("exact", "both")
    want_proxy = args.mode in ("proxy", "both")
    proxy_method = str(getattr(args, "proxy_method", "key_norm"))
    generator = torch.Generator()
    results: List[_SampleResult] = []
    positions = (
        torch.arange(args.max_length, dtype=torch.long).unsqueeze(0)
    )
    for sample_index in range(args.samples):
        generator.manual_seed(args.seed + sample_index)
        exact: Optional[Dict[int, torch.Tensor]] = {} if want_exact else None
        proxy: Optional[Dict[int, torch.Tensor]] = {} if want_proxy else None
        for layer in range(args.synthetic_layers):
            query = torch.randn(
                1, query_heads, args.max_length, head_dim, generator=generator
            )
            key = torch.randn(
                1, kv_heads, args.max_length, head_dim, generator=generator
            )
            # Make layers mildly heterogeneous so A_l is not trivially flat.
            key = key * (0.5 + 0.5 * layer)
            if exact is not None:
                exact[layer] = causal_attention_mass(
                    query, key, args.query_fraction
                )[0]
            if proxy is not None:
                if proxy_method == "sampled_query":
                    proxy[layer] = sampled_query_attention_scores(
                        query,
                        key,
                        positions,
                        num_queries=int(getattr(args, "num_proxy_queries", 16)),
                        query_fraction=args.query_fraction,
                        mode=str(getattr(args, "proxy_query_mode", "stratified")),
                        seed=int(getattr(args, "proxy_query_seed", 0) or 0),
                        chunk_size=(
                            int(getattr(args, "proxy_chunk_size", 0) or 0) or None
                        ),
                    )[0]
                else:
                    proxy[layer] = key_norm_scores(key)[0]
        results.append(
            _SampleResult(
                sample_id=f"synthetic-{sample_index}",
                num_tokens=args.max_length,
                exact=exact,
                proxy=proxy,
            )
        )
    metadata: Dict[str, object] = {
        "model_path": None,
        "num_decoder_layers": args.synthetic_layers,
        "dtype": "float32",
        "template_hash": hash_text("synthetic"),
        "synthetic_query_heads": query_heads,
        "synthetic_kv_heads": kv_heads,
        "synthetic_head_dim": head_dim,
        "proxy_method": proxy_method,
    }
    return results, [], metadata


# ---------------------------------------------------------------------------
# summary and output
# ---------------------------------------------------------------------------


def _version_or_none(package: str) -> Optional[str]:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git(*args: str) -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _metadata(args: argparse.Namespace, extra: Dict[str, object]) -> Dict[str, object]:
    dirty = _git("status", "--porcelain")
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(dirty),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": _version_or_none("transformers"),
        "flash_attn": _version_or_none("flash-attn"),
        "device": str(resolve_device(args.device)),
    }
    metadata.update(extra)
    return metadata


def _layer_ids(results: Sequence[_SampleResult], mode: str) -> List[int]:
    layers = None
    for result in results:
        scores = getattr(result, mode)
        if scores is None:
            continue
        keys = tuple(sorted(scores))
        if layers is None:
            layers = keys
        elif keys != layers:
            raise ValueError(f"inconsistent {mode} layer sets: {layers} vs {keys}")
    if layers is None:
        raise ValueError(f"no {mode} scores were collected")
    return list(layers)

# sink分数矩阵：[样本， [层， 分数]]
def _layer_matrix(
    results: Sequence[_SampleResult],
    mode: str,
    layer_ids: Sequence[int],
    top_m: int,
    exclude_prefix: int = 0,
) -> torch.Tensor:
    rows = []
    for result in results:
        scores = getattr(result, mode)
        if scores is None:
            raise ValueError(f"sample {result.sample_id} has no {mode} scores")
        rows.append(
            layer_sink_scores(
                {layer: scores[layer] for layer in layer_ids},
                top_m,
                normalize=True,
                exclude_prefix=exclude_prefix,
            )
        )
    return torch.stack(rows)


def _prefix_matrix(
    results: Sequence[_SampleResult],
    mode: str,
    layer_ids: Sequence[int],
    prefix: int,
) -> torch.Tensor:
    rows = []
    for result in results:
        scores = getattr(result, mode)
        if scores is None:
            raise ValueError(f"sample {result.sample_id} has no {mode} scores")
        rows.append(
            torch.as_tensor(
                [
                    prefix_mass_share(scores[layer], prefix)
                    for layer in layer_ids
                ],
                dtype=torch.float32,
            )
        )
    return torch.stack(rows)


def _nanmean(values: Sequence[float]) -> float:
    finite = [value for value in values if not math.isnan(value)]
    if not finite:
        return float("nan")
    return sum(finite) / len(finite)

# 对sink数据的汇总统计
# 返回结构化的payload：token 级分数已被聚合成层级统计和相关性指标
def _summarize(
    args: argparse.Namespace,
    results: Sequence[_SampleResult],
    skipped: Sequence[str],
    extra_metadata: Dict[str, object],
) -> Dict[str, object]:
    has_exact = any(result.exact is not None for result in results)
    has_proxy = any(result.proxy is not None for result in results)
    exact_layers = _layer_ids(results, "exact") if has_exact else []
    proxy_layers = _layer_ids(results, "proxy") if has_proxy else []

    force_prefix = int(getattr(args, "force_prefix", 0) or 0)

    # 拿到每一层的top_m，并且算出sink分数A_layer
    exact_matrix = (
        _layer_matrix(results, "exact", exact_layers, args.top_m) if has_exact else None
    )
    proxy_matrix = (
        _layer_matrix(results, "proxy", proxy_layers, args.top_m) if has_proxy else None
    )

    # 除去固定高精度前缀的A_layer
    exact_residual_matrix = (
        _layer_matrix(
            results,
            "exact",
            exact_layers,
            args.top_m,
            exclude_prefix=force_prefix,
        )
        if has_exact and force_prefix > 0
        else None
    )
    proxy_residual_matrix = (
        _layer_matrix(
            results,
            "proxy",
            proxy_layers,
            args.top_m,
            exclude_prefix=force_prefix,
        )
        if has_proxy and force_prefix > 0
        else None
    )

    # 固定前缀窗口里吸引的sink分数
    exact_prefix_matrix = (
        _prefix_matrix(results, "exact", exact_layers, force_prefix)
        if has_exact and force_prefix > 0
        else None
    )
    proxy_prefix_matrix = (
        _prefix_matrix(results, "proxy", proxy_layers, force_prefix)
        if has_proxy and force_prefix > 0
        else None
    )

    # 对每个矩阵做统计汇总，计算均值，中位数，标准差，置信区间
    exact_stats = (
        aggregate_layer_statistics(
            exact_matrix, n_boot=args.n_boot, ci=args.ci, seed=args.seed
        )
        if exact_matrix is not None
        else None
    )
    proxy_stats = (
        aggregate_layer_statistics(
            proxy_matrix, n_boot=args.n_boot, ci=args.ci, seed=args.seed
        )
        if proxy_matrix is not None
        else None
    )
    exact_residual_stats = (
        aggregate_layer_statistics(
            exact_residual_matrix, n_boot=args.n_boot, ci=args.ci, seed=args.seed
        )
        if exact_residual_matrix is not None
        else None
    )
    proxy_residual_stats = (
        aggregate_layer_statistics(
            proxy_residual_matrix, n_boot=args.n_boot, ci=args.ci, seed=args.seed
        )
        if proxy_residual_matrix is not None
        else None
    )
    exact_prefix_stats = (
        aggregate_layer_statistics(
            exact_prefix_matrix, n_boot=args.n_boot, ci=args.ci, seed=args.seed
        )
        if exact_prefix_matrix is not None
        else None
    )
    proxy_prefix_stats = (
        aggregate_layer_statistics(
            proxy_prefix_matrix, n_boot=args.n_boot, ci=args.ci, seed=args.seed
        )
        if proxy_prefix_matrix is not None
        else None
    )

    # 计算每一层的exact和proxy的spearman相关系数，探究proxy的近似是否准确
    token_spearman: List[float] = []
    if has_exact and has_proxy:
        if exact_layers != proxy_layers:
            raise ValueError(
                f"exact and proxy layers differ: {exact_layers} vs {proxy_layers}"
            )
        for layer in exact_layers:
            per_sample = []
            for result in results:
                per_sample.append(
                    spearman_correlation(
                        result.exact[layer], result.proxy[layer]
                    )
                )
            token_spearman.append(_nanmean(per_sample))

    # 残差区 top-m 命中率：只在前缀之后比较，与运行时选择口径一致
    top_m = int(args.top_m)
    residual_recall: List[float] = []
    residual_jaccard: List[float] = []
    residual_chance: List[float] = []
    if has_exact and has_proxy:
        for layer in exact_layers:
            per_sample_recall: List[float] = []
            per_sample_jaccard: List[float] = []
            per_sample_chance: List[float] = []
            for result in results:
                overlap = top_m_overlap(
                    result.exact[layer],
                    result.proxy[layer],
                    top_m,
                    exclude_prefix=force_prefix,
                )
                per_sample_recall.append(overlap["recall"])
                per_sample_jaccard.append(overlap["jaccard"])
                per_sample_chance.append(overlap["chance_recall"])
            residual_recall.append(_nanmean(per_sample_recall))
            residual_jaccard.append(_nanmean(per_sample_jaccard))
            residual_chance.append(_nanmean(per_sample_chance))

    layer_correlation: Dict[str, object] = {}
    if has_exact and has_proxy:
        per_sample_layer_corr = [
            spearman_correlation(exact_matrix[i], proxy_matrix[i])
            for i in range(len(results))
        ]
        layer_correlation.update(
            {
                "proxy": str(getattr(args, "proxy_method", "key_norm")),
                "token_spearman_per_layer": token_spearman,
                "token_spearman_mean": _nanmean(token_spearman),
                "layer_A_spearman_per_sample": per_sample_layer_corr,
                "layer_A_spearman_mean": _nanmean(per_sample_layer_corr),
                "residual_top_m": top_m,
                "residual_top_m_recall_per_layer": residual_recall,
                "residual_top_m_recall_mean": _nanmean(residual_recall),
                "residual_top_m_jaccard_mean": _nanmean(residual_jaccard),
                "residual_top_m_chance_recall_mean": _nanmean(residual_chance),
            }
        )
    if exact_matrix is not None:
        layer_correlation["exact_layer_A_stability_spearman"] = (
            mean_pairwise_spearman(exact_matrix)
        )
    if proxy_matrix is not None:
        layer_correlation["proxy_layer_A_stability_spearman"] = (
            mean_pairwise_spearman(proxy_matrix)
        )
    if force_prefix > 0:
        layer_correlation["residual_exclude_prefix"] = force_prefix
    if exact_residual_matrix is not None:
        layer_correlation["exact_layer_A_resid_stability_spearman"] = (
            mean_pairwise_spearman(exact_residual_matrix)
        )
    if proxy_residual_matrix is not None:
        layer_correlation["proxy_layer_A_resid_stability_spearman"] = (
            mean_pairwise_spearman(proxy_residual_matrix)
        )
    if (
        exact_residual_matrix is not None
        and proxy_residual_matrix is not None
    ):
        per_sample_residual_layer_corr = [
            spearman_correlation(
                exact_residual_matrix[i], proxy_residual_matrix[i]
            )
            for i in range(len(results))
        ]
        layer_correlation.update(
            {
                "layer_A_resid_spearman_per_sample": per_sample_residual_layer_corr,
                "layer_A_resid_spearman_mean": _nanmean(
                    per_sample_residual_layer_corr
                ),
            }
        )
    if exact_prefix_matrix is not None:
        layer_correlation["exact_prefix_mass_stability_spearman"] = (
            mean_pairwise_spearman(exact_prefix_matrix)
        )
    if proxy_prefix_matrix is not None:
        layer_correlation["proxy_prefix_mass_stability_spearman"] = (
            mean_pairwise_spearman(proxy_prefix_matrix)
        )

    # 组装layers列表
    layer_entries: List[Dict[str, object]] = []
    layer_count = max(len(exact_layers), len(proxy_layers))
    for index in range(layer_count):
        entry: Dict[str, object] = {"layer": None}
        if index < len(exact_layers):
            entry["layer"] = exact_layers[index]
        elif index < len(proxy_layers):
            entry["layer"] = proxy_layers[index]
        for prefix, stats in (("exact", exact_stats), ("proxy", proxy_stats)):
            if stats is None:
                continue
            entry[f"{prefix}_A_mean"] = stats["mean"][index]
            entry[f"{prefix}_A_median"] = stats["median"][index]
            entry[f"{prefix}_A_std"] = stats["std"][index]
            entry[f"{prefix}_A_ci_low"] = stats["ci_low"][index]
            entry[f"{prefix}_A_ci_high"] = stats["ci_high"][index]
        for prefix, stats in (
            ("exact", exact_residual_stats),
            ("proxy", proxy_residual_stats),
        ):
            if stats is None:
                continue
            entry[f"{prefix}_A_resid_mean"] = stats["mean"][index]
            entry[f"{prefix}_A_resid_median"] = stats["median"][index]
            entry[f"{prefix}_A_resid_std"] = stats["std"][index]
            entry[f"{prefix}_A_resid_ci_low"] = stats["ci_low"][index]
            entry[f"{prefix}_A_resid_ci_high"] = stats["ci_high"][index]
        for prefix, stats in (
            ("exact", exact_prefix_stats),
            ("proxy", proxy_prefix_stats),
        ):
            if stats is None:
                continue
            entry[f"{prefix}_prefix_mass_mean"] = stats["mean"][index]
            entry[f"{prefix}_prefix_mass_median"] = stats["median"][index]
            entry[f"{prefix}_prefix_mass_std"] = stats["std"][index]
            entry[f"{prefix}_prefix_mass_ci_low"] = stats["ci_low"][index]
            entry[f"{prefix}_prefix_mass_ci_high"] = stats["ci_high"][index]
        if index < len(token_spearman):
            entry["exact_token_spearman_mean"] = token_spearman[index]
        if index < len(residual_recall):
            entry["residual_top_m_recall"] = residual_recall[index]
        layer_entries.append(entry)

    # 组装samples列表
    sample_entries = []
    for sample_index, result in enumerate(results):
        entry: Dict[str, object] = {
            "id": result.sample_id,
            "num_tokens": result.num_tokens,
        }
        if exact_matrix is not None:
            entry["exact_A"] = [float(value) for value in exact_matrix[sample_index]]
        if proxy_matrix is not None:
            entry["proxy_A"] = [float(value) for value in proxy_matrix[sample_index]]
        if exact_residual_matrix is not None:
            entry["exact_A_resid"] = [
                float(value) for value in exact_residual_matrix[sample_index]
            ]
        if proxy_residual_matrix is not None:
            entry["proxy_A_resid"] = [
                float(value) for value in proxy_residual_matrix[sample_index]
            ]
        if exact_prefix_matrix is not None:
            entry["exact_prefix_mass"] = [
                float(value) for value in exact_prefix_matrix[sample_index]
            ]
        if proxy_prefix_matrix is not None:
            entry["proxy_prefix_mass"] = [
                float(value) for value in proxy_prefix_matrix[sample_index]
            ]
        sample_entries.append(entry)

    prefix_detection = None
    if getattr(args, "detect_prefix", False) and has_exact:
        sample_scores = [
            {layer: result.exact[layer] for layer in exact_layers}
            for result in results
            if result.exact is not None
        ]
        detection_kwargs = dict(
            k_max=int(getattr(args, "prefix_k_max", DEFAULT_PREFIX_K_MAX)),
            tau=float(getattr(args, "prefix_tau", DEFAULT_PREFIX_TAU)),
            theta=float(getattr(args, "prefix_theta", DEFAULT_PREFIX_THETA)),
            aggregate=str(getattr(args, "prefix_aggregate", "mean")),
        )
        prefix_detection = detect_prefix(sample_scores, **detection_kwargs)
        prefix_detection["prefix_token_ids"] = _prefix_ids_for_detection(
            results, int(prefix_detection["fp"])
        )
        model_id = "synthetic" if args.synthetic else str(args.model)
        template_hash = str(
            extra_metadata.get("template_hash") or hash_text("unknown")
        )
        calibration_hash = compute_calibration_hash(
            [result.sample_id for result in results],
            extra=(
                f"len={args.max_length};chat={args.chat_template};"
                f"bos={'off' if getattr(args, 'no_special_tokens', False) else 'on'};"
                f"system={getattr(args, 'system_prompt', None) or ''}"
            ),
        )
        prefix_detection["registry_identity"] = {
            "model_id": model_id,
            "template_hash": template_hash,
            "calibration_hash": calibration_hash,
            "key": registry_key(model_id, template_hash, calibration_hash),
        }
        if int(getattr(args, "prefix_bootstrap", 0) or 0) > 0:
            prefix_detection["bootstrap"] = detect_prefix_bootstrap(
                sample_scores,
                n_boot=int(args.prefix_bootstrap),
                seed=int(getattr(args, "prefix_bootstrap_seed", 0) or 0),
                ci=float(args.ci),
                **detection_kwargs,
            )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "metadata": _metadata(args, extra_metadata),
        "config": {
            key: value
            for key, value in vars(args).items()
            if key not in {"func"}
        },
        "samples": sample_entries,
        "samples_skipped": list(skipped),
        "layers": layer_entries,
        "correlation": layer_correlation,
    }
    if prefix_detection is not None:
        payload["prefix_detection"] = prefix_detection
    return payload


def _prefix_ids_for_detection(
    results: Sequence["_SampleResult"], fp: int
) -> List[int]:
    """First ``fp`` ids of the first sample that carries them."""
    if fp <= 0:
        return []
    for result in results:
        if result.prefix_ids is not None and len(result.prefix_ids) >= fp:
            return [int(value) for value in result.prefix_ids[:fp]]
    return []


_CSV_FIELDS = [
    "layer",
    "exact_A_mean",
    "exact_A_median",
    "exact_A_std",
    "exact_A_ci_low",
    "exact_A_ci_high",
    "proxy_A_mean",
    "proxy_A_median",
    "proxy_A_std",
    "proxy_A_ci_low",
    "proxy_A_ci_high",
    "exact_A_resid_mean",
    "exact_A_resid_median",
    "exact_A_resid_std",
    "exact_A_resid_ci_low",
    "exact_A_resid_ci_high",
    "proxy_A_resid_mean",
    "proxy_A_resid_median",
    "proxy_A_resid_std",
    "proxy_A_resid_ci_low",
    "proxy_A_resid_ci_high",
    "exact_prefix_mass_mean",
    "exact_prefix_mass_median",
    "exact_prefix_mass_std",
    "exact_prefix_mass_ci_low",
    "exact_prefix_mass_ci_high",
    "proxy_prefix_mass_mean",
    "proxy_prefix_mass_median",
    "proxy_prefix_mass_std",
    "proxy_prefix_mass_ci_low",
    "proxy_prefix_mass_ci_high",
    "exact_token_spearman_mean",
    "residual_top_m_recall",
]


def _write_outputs(payload: Dict[str, object], output_path: Path) -> Tuple[Path, Path]:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    csv_path = output_path.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for entry in payload["layers"]:
            writer.writerow({key: entry.get(key) for key in _CSV_FIELDS})
    return output_path, csv_path


def _save_token_scores(
    path: str, results: Sequence[_SampleResult], exact_layers, proxy_layers
) -> Path:
    import numpy as np

    arrays: Dict[str, "np.ndarray"] = {}
    for sample_index, result in enumerate(results):
        if result.exact is not None:
            for layer in exact_layers:
                arrays[f"exact_sample{sample_index}_layer{layer}"] = (
                    result.exact[layer].cpu().numpy()
                )
        if result.proxy is not None:
            for layer in proxy_layers:
                arrays[f"proxy_sample{sample_index}_layer{layer}"] = (
                    result.proxy[layer].cpu().numpy()
                )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)
    return destination


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="M1 calibration: exact/proxy attention statistics and "
        "layer sink scores.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", default=None, help="Model id or local path.")
    parser.add_argument(
        "--model-source",
        default="modelscope",
        choices=("modelscope", "hf"),
        help="Where to resolve --model from.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Explicit cache root; see utils/modelscope_hub.py.",
    )
    parser.add_argument(
        "--mode",
        default="exact",
        choices=("exact", "proxy", "both"),
        help="Attention statistics mode.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use random Q/K tensors instead of loading a model/dataset.",
    )
    parser.add_argument(
        "--synthetic-layers",
        type=int,
        default=4,
        help="Number of synthetic layers (--synthetic only).",
    )
    parser.add_argument(
        "--calibration-jsonl",
        default=None,
        help="Held-out JSONL file with a 'text' field (or context/input).",
    )
    parser.add_argument(
        "--longbench-task",
        default=None,
        help=f"LongBench task used as calibration data (default: "
        f"{DEFAULT_CALIBRATION_TASK}).",
    )
    parser.add_argument(
        "--text-field",
        default=None,
        help="Explicit JSONL field holding the text (default: auto-detect "
        "'text' or 'context'/'input').",
    )
    parser.add_argument(
        "--allow-eval-task",
        action="store_true",
        help="Allow a LongBench task from the evaluation set (leakage risk).",
    )
    parser.add_argument(
        "--data-source",
        default="modelscope",
        choices=("modelscope", "hf"),
        help="Where to resolve the LongBench task from.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Local LongBench data directory (reused instead of downloading).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=8,
        help="Number of calibration samples.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Token truncation length of each calibration sample.",
    )
    parser.add_argument(
        "--query-fraction",
        type=float,
        default=1.0,
        help="Fraction of the last prefill queries used for token scores.",
    )
    parser.add_argument(
        "--proxy-method",
        default="key_norm",
        choices=("key_norm", "sampled_query"),
        help="Proxy token-score source when --mode is proxy/both.",
    )
    parser.add_argument(
        "--num-proxy-queries",
        type=int,
        default=16,
        help="Number of sampled query rows (--proxy-method sampled_query).",
    )
    parser.add_argument(
        "--proxy-query-mode",
        default="stratified",
        choices=("stratified", "last", "random"),
        help="Query sampling rule (--proxy-method sampled_query).",
    )
    parser.add_argument(
        "--proxy-query-seed",
        type=int,
        default=0,
        help="Local seed for --proxy-query-mode random.",
    )
    parser.add_argument(
        "--proxy-chunk-size",
        type=int,
        default=0,
        help="Key-axis chunk size for sampled_query (0 disables chunking).",
    )
    parser.add_argument(
        "--top-m",
        type=int,
        default=4,
        help="Top-M tokens per layer used for the layer score A_l.",
    )
    parser.add_argument(
        "--force-prefix",
        type=int,
        default=0,
        help="Leading tokens that are assumed always protected (e.g. 2 for "
        "Llama-3-Instruct: BOS + start-header). When > 0, the residual A_l "
        "excludes these positions and normalises by the residual total, and "
        "the prefix mass c_l is reported separately. Verify the value per "
        "model/template.",
    )
    parser.add_argument(
        "--detect-prefix",
        action="store_true",
        help="Detect the model-level prefix fp from the c_l(k) curve (M4.5).",
    )
    parser.add_argument(
        "--prefix-k-max",
        type=int,
        default=DEFAULT_PREFIX_K_MAX,
        help="Largest prefix length tested by --detect-prefix.",
    )
    parser.add_argument(
        "--prefix-tau",
        type=float,
        default=DEFAULT_PREFIX_TAU,
        help="Per-layer c_l(k) threshold for --detect-prefix.",
    )
    parser.add_argument(
        "--prefix-theta",
        type=float,
        default=DEFAULT_PREFIX_THETA,
        help="Fraction of layers that must support k for --detect-prefix.",
    )
    parser.add_argument(
        "--prefix-aggregate",
        default="mean",
        choices=("mean", "median"),
        help="Across-sample aggregation of c_l(k).",
    )
    parser.add_argument(
        "--prefix-registry",
        default=None,
        help="Optional prefix-registry JSON written by --detect-prefix.",
    )
    parser.add_argument(
        "--prefix-bootstrap",
        type=int,
        default=0,
        help="Bootstrap resamples of the calibration set for prefix stability "
        "(0 disables; E1 uses 1000).",
    )
    parser.add_argument(
        "--prefix-bootstrap-seed",
        type=int,
        default=0,
        help="Local RNG seed for --prefix-bootstrap.",
    )
    parser.add_argument(
        "--no-special-tokens",
        action="store_true",
        help="Tokenize without BOS/EOS (E1 no-BOS regression).",
    )
    parser.add_argument(
        "--system-prompt",
        default=None,
        help="System message prepended before the chat template (E1 template "
        "regression). Requires --chat-template auto/always.",
    )
    parser.add_argument(
        "--chat-template",
        default="auto",
        choices=("auto", "none", "always"),
        help="Apply a chat template before tokenising (auto: Llama-3 Instruct).",
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=_DTYPE_CHOICES,
        help="Model dtype (auto: float16 on CUDA, float32 on CPU).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Inference device, e.g. 'cuda:1', '1', or 'cpu'.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for bootstrap sampling and synthetic tensors (local RNG only).",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=1000,
        help="Bootstrap resamples for the A_l confidence interval.",
    )
    parser.add_argument(
        "--ci",
        type=float,
        default=0.95,
        help="Confidence level for the bootstrap interval.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="JSON output path (a sibling .csv is written next to it).",
    )
    parser.add_argument(
        "--save-token-scores",
        default=None,
        help="Optional .npz path for per-sample, per-layer token scores.",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.synthetic:
        if args.model:
            raise ValueError("--synthetic does not accept --model")
    else:
        if not args.model:
            raise ValueError("--model is required unless --synthetic is used")
    if args.calibration_jsonl and args.longbench_task:
        raise ValueError("pass either --calibration-jsonl or --longbench-task, not both")
    if args.samples < 1:
        raise ValueError("--samples must be >= 1")
    if args.max_length < 2:
        raise ValueError("--max-length must be >= 2")
    if args.top_m < 1:
        raise ValueError("--top-m must be >= 1")
    if args.force_prefix < 0:
        raise ValueError("--force-prefix must be >= 0")
    if args.force_prefix + args.top_m > args.max_length:
        raise ValueError(
            "--force-prefix + --top-m must not exceed --max-length "
            f"({args.force_prefix} + {args.top_m} > {args.max_length})"
        )
    if not (0.0 < args.query_fraction <= 1.0):
        raise ValueError("--query-fraction must be in (0, 1]")
    if args.n_boot < 1:
        raise ValueError("--n-boot must be >= 1")
    if not (0.0 < args.ci < 1.0):
        raise ValueError("--ci must be in (0, 1)")
    if args.synthetic_layers < 1:
        raise ValueError("--synthetic-layers must be >= 1")
    if args.prefix_k_max < 1:
        raise ValueError("--prefix-k-max must be >= 1")
    if args.prefix_k_max > args.max_length:
        raise ValueError("--prefix-k-max must not exceed --max-length")
    if not (0.0 < args.prefix_tau <= 1.0):
        raise ValueError("--prefix-tau must be in (0, 1]")
    if not (0.0 < args.prefix_theta <= 1.0):
        raise ValueError("--prefix-theta must be in (0, 1]")
    if getattr(args, "prefix_registry", None) and not args.detect_prefix:
        raise ValueError("--prefix-registry requires --detect-prefix")
    if getattr(args, "prefix_bootstrap", 0) < 0:
        raise ValueError("--prefix-bootstrap must be >= 0")
    if getattr(args, "system_prompt", None) and args.chat_template == "none":
        raise ValueError("--system-prompt cannot be used with --chat-template none")


def _default_output_path(args: argparse.Namespace) -> Path:
    if args.synthetic:
        stem = "synthetic"
    else:
        name = re.sub(r"[^A-Za-z0-9._-]+", "-", (args.model or "model").rstrip("/").split("/")[-1])
        stem = f"{name}_{args.mode}_{args.samples}samples_len{args.max_length}"
    if getattr(args, "force_prefix", 0):
        stem = f"{stem}_prefix{args.force_prefix}"
    return DEFAULT_OUTPUT_DIR / f"{stem}.json"


def _print_summary(payload: Dict[str, object], paths: Sequence[Path]) -> None:
    layers = payload["layers"]
    print(
        f"[calibration] samples={len(payload['samples'])} "
        f"layers={len(layers)} "
        f"skipped={len(payload['samples_skipped'])}"
    )
    for prefix in ("exact", "proxy"):
        values = [
            entry[f"{prefix}_A_mean"]
            for entry in layers
            if f"{prefix}_A_mean" in entry
        ]
        if values:
            print(
                f"[calibration] {prefix} A_l mean={sum(values) / len(values):.4f} "
                f"min={min(values):.4f} max={max(values):.4f}"
            )
    for prefix in ("exact", "proxy"):
        values = [
            entry[f"{prefix}_A_resid_mean"]
            for entry in layers
            if f"{prefix}_A_resid_mean" in entry
        ]
        if values:
            print(
                f"[calibration] {prefix} residual A_l mean="
                f"{sum(values) / len(values):.4f} "
                f"min={min(values):.4f} max={max(values):.4f}"
            )
        mass = [
            entry[f"{prefix}_prefix_mass_mean"]
            for entry in layers
            if f"{prefix}_prefix_mass_mean" in entry
        ]
        if mass:
            print(
                f"[calibration] {prefix} prefix mass c_l mean="
                f"{sum(mass) / len(mass):.4f} "
                f"min={min(mass):.4f} max={max(mass):.4f}"
            )
    correlation = payload["correlation"]
    if "token_spearman_mean" in correlation:
        print(
            "[calibration] exact-vs-proxy token Spearman mean="
            f"{correlation['token_spearman_mean']:.4f}"
        )
    detection = payload.get("prefix_detection")
    if isinstance(detection, dict):
        print(
            f"[calibration] detected prefix fp={detection['fp']} "
            f"(k_max={detection['k_max']}, tau={detection['tau']}, "
            f"theta={detection['theta']}, support={detection['support']})"
        )
        bootstrap = detection.get("bootstrap")
        if isinstance(bootstrap, dict):
            print(
                "[calibration] prefix bootstrap "
                f"n={bootstrap['n_boot']} stable_fp={bootstrap['stable_fp']} "
                f"stability={bootstrap['stability']:.3f} "
                f"matches_full={bootstrap['matches_full']:.3f} "
                f"ci=[{bootstrap['ci_low']}, {bootstrap['ci_high']}]"
            )
    for path in paths:
        print(f"[calibration] wrote {path}")

# sink统计流水线入口：收集分数 -> _summarize统计汇总 -> 写json/csv
def run_calibration(args: argparse.Namespace) -> Dict[str, object]:
    _validate_args(args)

    # 收集分数
    if args.synthetic:
        results, skipped, extra_metadata = _collect_synthetic_scores(args) # 不加载真实模型
    else:
        results, skipped, extra_metadata = _collect_model_scores(args) # 加载真实模型

    # 分数统计
    payload = _summarize(args, results, skipped, extra_metadata)
    # 罗盘输出
    output_path = Path(args.output) if args.output else _default_output_path(args)
    json_path, csv_path = _write_outputs(payload, output_path)

    written = [json_path, csv_path]
    if args.save_token_scores:
        written.append(
            _save_token_scores(
                args.save_token_scores,
                results,
                [entry["layer"] for entry in payload["layers"] if "exact_A_mean" in entry],
                [entry["layer"] for entry in payload["layers"] if "proxy_A_mean" in entry],
            )
        )
    if args.detect_prefix and args.prefix_registry:
        registry_path = _write_prefix_registry(args, payload, results)
        if registry_path is not None:
            written.append(registry_path)
    _print_summary(payload, written)
    return payload


def _write_prefix_registry(
    args: argparse.Namespace,
    payload: Dict[str, object],
    results: Sequence["_SampleResult"],
) -> Optional[Path]:
    """Persist the detected fp under the (model, template, calibration) key."""
    detection = payload.get("prefix_detection")
    if not isinstance(detection, dict):
        print(
            "[calibration] --prefix-registry skipped: no exact prefix detection",
            file=sys.stderr,
        )
        return None
    fp = int(detection.get("fp", 0))
    prefix_token_ids = [
        int(value) for value in detection.get("prefix_token_ids", [])
    ]
    if fp > 0 and len(prefix_token_ids) < fp:
        print(
            "[calibration] --prefix-registry skipped: detected tokens are not "
            "available (synthetic mode?); re-run on a real tokenizer",
            file=sys.stderr,
        )
        return None
    identity = detection.get("registry_identity")
    if not isinstance(identity, dict):
        identity = {}
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    template_hash = str(
        identity.get("template_hash")
        or metadata.get("template_hash")
        or hash_text("unknown")
    )
    calibration_hash = str(
        identity.get("calibration_hash")
        or compute_calibration_hash(
            [result.sample_id for result in results],
            extra=(
                f"len={args.max_length};chat={args.chat_template};"
                f"bos={'off' if getattr(args, 'no_special_tokens', False) else 'on'};"
                f"system={getattr(args, 'system_prompt', None) or ''}"
            ),
        )
    )
    model_id = str(
        identity.get("model_id")
        or ("synthetic" if args.synthetic else args.model)
    )
    evidence = {
        key: value
        for key, value in detection.items()
        if key not in ("prefix_token_ids",)
    }
    entry = PrefixEntry(
        model_id=model_id,
        template_hash=template_hash,
        calibration_hash=calibration_hash,
        fp=fp,
        prefix_token_ids=prefix_token_ids,
        evidence=evidence,
        notes={
            "output": str(args.output) if args.output else None,
            "samples": len(results),
        },
    )
    registry = PrefixRegistry.load(args.prefix_registry)
    registry.put(entry)
    path = registry.save(args.prefix_registry)
    print(
        f"[calibration] prefix registry updated: fp={fp} key={entry.key} "
        f"-> {path}",
        flush=True,
    )
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_calibration(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
