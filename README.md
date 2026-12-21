# SinkBudget

**Fixed FP-budget KV cache protection: model-level prefix detection, layer-wise sink budgeting, and the near/far split between the residual window and scattered token protection.**

English | [简体中文](README.zh-CN.md)

> **Project status (2026-12-17):** SinkBudget is a research fork of [KIVI](https://github.com/jy-yuan/KIVI). M0–M3 are complete on Llama-3.1-8B (baselines, calibration, fake-quant protection, main matrix). M4 (decode-time delayed quantization) is **closed with an interpretable negative result**: PPL, GSM8K and the 200-sample `multi_news` sweep all show no measurable gain, including an explicit 16/32/64 observation-window sweep; the per-sample paired test is 6/6 negative at −0.23 ROUGE-L (p=0.43, CI [−0.47, +0.01]). The project focus has therefore shifted to a **fixed FP-budget split**: `B_l = fp + P_l + R`, with an automatically detected model-level prefix `fp`, a layer-heterogeneous sink budget `P_l`, and the near/far trade-off against KIVI's residual window `R` (stage **M4.5**, E0–E5 complete). M5's logical dual-pool cache passes the standard GPU validation: same-plan PPL is 7.0557 vs dense fake-quant 7.0542 (+0.02%), and 200-sample LongBench is within −0.09 of the aligned fake-quant slice. All accuracy runs use fake-quant prototypes; no memory or latency claims yet. M6 adds the efficiency layer: a two-pass section profiler (attention / score update / index maintenance / quantize-dequantize / Python overhead) and a fused segmented decode kernel prototype with a CPU/GPU torch reference plus an optional Triton GPU kernel. GPU validation is in place: on the formal 8×2048 PPL protocol the Triton kernel scores 7.0513 vs M5 dense 7.0542 / dual 7.0557 (−0.04% ~ −0.06%), and on LongBench (8 tasks × 200) it averages 50.91 vs M5 dual 50.85 / M3 50.94. Profiling shows the Triton kernel attention section is ~5.5× faster than M5 dual (15.9 vs 87.0 ms/step) and batch=1 decode is 1.16× faster end-to-end (157.6 vs 182.9 ms/step), but `index_maintenance` (Python view/index construction) is now the hotspot at 49.4% and batch=8 PPL is still 1.70× slower than M5 dual; no deployment memory gain is claimed (see the [M6 notes](docs/m6_kernel_profiling.md)). See the [pivot note](docs/project_pivot.md), the [roadmap](docs/kv_cache_sink_protection_roadmap.md), the [M0 baseline record](docs/m0_llama_baseline.md), the [M2 notes](docs/m2_fake_quant_protection.md), the [M3 notes](docs/m3_main_matrix.md), the [M4 notes](docs/m4_decode_policy.md), the [M5 notes](docs/m5_dual_pool_cache.md) and the [M6 notes](docs/m6_kernel_profiling.md).

## Overview

KIVI quantizes the key cache per channel and the value cache per token to 2/4 bits, while keeping the most recent `residual_length` tokens in full precision. SinkBudget keeps that quantizer fixed and asks a different question:

> Given a fixed FP-slot budget per layer, **how should it be split** between the near end (KIVI's residual window), the far end (scattered sink tokens), and the model's own input prefix?

The per-layer budget is

```text
B_l = fp  +  P_l  +  R
      │       │       └── near end: last R tokens, uniform across layers
      │       └────────── far end: attention-selected scattered tokens, layer-heterogeneous
      └────────────────── structure: model-level input prefix, auto-detected
```

Three mechanisms:

1. **Model-level prefix detection.** The shared prefix length `fp` is detected once per (model, template, calibration set) from the calibration attention and cached in a registry, instead of being hard-coded per model.
2. **Layer-wise heterogeneous sink protection.** A light offline calibration estimates how much attention mass each layer concentrates on a few sink tokens; the budget `P_l` is then allocated across layers instead of protecting the same number everywhere.
3. **Near/far budget split.** KIVI's residual window `R` is treated as a per-layer FP budget in its own right, and the equal-byte trade-off between `R` and `P_l` is the main experiment.

The intended cache layout is a token-level hybrid: **FP protected pool + KIVI quantized pool + recent FP window**, with segmented attention combined through online softmax.

## Research questions

1. Under the same effective FP-byte budget, does layer-wise sink-dependency allocation outperform uniform, random, reverse, attention-only, and quant-error-only allocation?
2. At a fixed per-layer budget `B_l = fp + P_l + R`, where is the best split between the near end (`R`) and the far end (`P_l`)?
3. Can the prefix length `fp` be detected automatically and remain portable across models and templates?

The earlier question — whether decode-time delayed quantization is necessary beyond KIVI's residual window — has been **answered negatively** (see the [M4 notes](docs/m4_decode_policy.md) and the [pivot note](docs/project_pivot.md)).

## Method at a glance

| Stage | What happens | Output |
|---|---|---|
| Offline calibration | Estimate per-layer sink mass `A_l` (average top-`M` attention mass), optionally combine with normalized KIVI reconstruction error `E_l`; detect the model-level prefix `fp` and cache it in a registry | Per-layer sink score `A_l`, `fp`, per-position scores |
| Layer budget | `P_l ∝ A_l` with `ΣP_l = B_total − L·(fp + R)`; `B_l = fp + P_l + R` | Budget plan `(fp, R, P_l)` |
| Online prefill | Recompute token scores on the current sequence; protect `[0, fp)` plus the top `P_l` tokens in `[fp, T−R)` | FP protected token set per layer |
| Decode | New tokens enter KIVI's residual window `R` and are quantized on expiry by the original rule — **no observation window, no keep/quantize decision** | Native KIVI decode path |
| Cache | FP protected pool + KIVI quantized pool + recent FP window | Segmented attention with online softmax merge |

Design constraints:

- Protected tokens keep **both K and V** in FP; all other tokens follow the original KIVI path.
- Scale-preserving protection is the main setting: protected rows do not change the quantization grid of unprotected tokens. Recalibrated protection is an engineering ablation.
- KIVI's K per-channel / V per-token asymmetry is kept as-is. K-only or V-only protection is diagnostic, not part of the main matrix.

### Claim boundaries

| Implemented stage | Claims allowed |
|---|---|
| Fake-quant prototype | Accuracy change and theoretical FP-byte accounting only; no real memory savings or speedup claims |
| Logical dual-pool cache | Logical memory footprint, prototype overhead, and correctness |
| Segmented kernel | End-to-end latency, peak memory, and tokens/s |

## Roadmap and status

| Stage | Scope | Status |
|---|---|---|
| M0 | Run the original KIVI project end to end; agree on the new test model; freeze baselines | `baseline_v1` frozen (FP16 51.32 / KIVI-2bit 50.73 / KIVI-4bit 51.18); repeats pending |
| M1 | Attention statistics and sink-score prototype | Done — exact `A_l`, proxy diagnostics, calibration artifacts |
| M2 | Fake-quant protection and layer-wise budget allocation | Done — 8×2048 PPL: baseline 7.4027 → method 7.0577; control 7.3477 |
| M3 | Main baseline matrix and long-context accuracy experiments | Done — PPL matrix + LongBench main rows + ≤4k NIAH closed (see M3 notes) |
| M4 | Decode-time delayed quantization and dynamic-slot simulation | **Closed with an interpretable negative result** — no measurable gain in PPL / GSM8K / multi_news across obs windows 16/32/64 |
| M4.5 | FP-budget split and automatic prefix detection | Done — `B_l = fp + P_l + R`; E0 overlap (V 46.56% at `R=128`), E1 prefix regression (4/4), E2 equal-byte grid, E4 `R=1024` control (tie), E5 `R` scan, registry/stage-3 online validation |
| M5 | Logical dual-pool cache and segmented attention | Done — CPU correctness/partition/accounting and E5 `R=32/128/256` scan pass; standard GPU validation: same-plan PPL 7.0557 vs dense 7.0542 (+0.02%), LongBench 200/task mean 50.85 vs aligned fake-quant 50.94 (−0.09); no memory/latency claim (prototype) |
| M6 | Efficiency systematization and kernel prototype | Implemented & GPU-validated — section profiler, compact fused decode kernel (torch reference + Triton), 4-control profiling; Triton PPL 7.0513 vs M5 dense 7.0542 / dual 7.0557, LongBench 8×200 mean 50.91 vs M5 dual 50.85 / M3 50.94; batch=1 Triton 1.16× faster than M5 dual (kernel attention ~5.5×), but `index_maintenance` 49.4% and batch=8 PPL 1.70× slower; optimisation pending |
| M7 | Ablations, paper, and reproducibility package | Not started |

M0.2 is settled: **L1** was confirmed with the user — M1–M5 run on `Llama-3.1-8B-Instruct` as the only model, Qwen2.5 is deferred to M5.5, and the `Llama-2-7b` MHA regression was paused on 2026-11-26. M0.1/M0.3 are partially done: the static check passes, the Llama configs and `scripts/m0_baseline.py` are in place, and the Llama-3.1-8B LongBench baselines (FP16 51.32 / KIVI-2bit 50.73 / KIVI-4bit 51.18) have been predicted and scored and frozen as **`baseline_v1`** — see the [M0 Llama baseline record](docs/m0_llama_baseline.md) for the per-task numbers and caveats. Still open: the example scripts, peak-memory measurement, and a re-run with three repeats (`baseline_v2`).

## Baseline: what runs today

This repository currently contains the upstream KIVI implementation:

- Models: Llama-2 / Llama-3 family (including GQA) and Mistral / LongChat.
- Quantization: `k_bits` / `v_bits` in {2, 4}, configurable `group_size`, and a recent FP window of `residual_length` tokens.
- Paths: a PyTorch eager attention path and a FlashAttention path. KIVI requires `config.use_flash = True`; the eager Llama path only supports MHA, so GQA models must use the flash path.
- Tokenizers: Llama-3.x uses the fast BPE tokenizer (`tokenizer.json`); Llama-2 / LongChat keep the slow tokenizer. `utils/tokenizer_utils.py` selects the implementation, because Llama-3.x only ships `original/tokenizer.model`, so forcing `use_fast=False` fails with `TypeError: not a string`.
- Kernels: Triton quantization/packing in `quant/new_pack.py` and the fused dequant + GEMV CUDA extension `kivi_gemv` in `quant/`.

For an in-depth walkthrough of the cache state machine, kernel layout, and extension points, see [KIVI 项目结构与代码链路分析](docs/KIVI_项目结构与代码链路分析.md) (Chinese).

## Installation

Requirements: Python ≥ 3.10, an NVIDIA GPU, CUDA toolkit, and the dependencies pinned in `pyproject.toml` (`torch==2.4.1`, `transformers==4.43.1`, `flash-attn`, `modelscope`). `requirements.txt` is a legacy lock file and is not the source of truth.

```bash
# Requires uv: https://docs.astral.sh/uv/getting-started/installation/

# Create and activate a Python 3.10 virtual environment
uv venv --python 3.10
source .venv/bin/activate

# Main package
uv pip install -e .

# Build the KIVI CUDA extension `kivi_gemv` (required by the quantized cache path).
# Needs an NVIDIA GPU, a CUDA toolkit matching the installed torch, and nvcc on PATH.
# `--no-build-isolation` is required: quant/setup.py imports torch, but an
# isolated build env only contains setuptools, so without this flag the build
# fails with `ModuleNotFoundError: No module named 'torch'`.
# Re-run this after changing anything under quant/csrc/.
cd quant
uv pip install -e . --no-build-isolation
cd ..
```

Models are fetched from **ModelScope by default**. Pass `--model_source hf` (or `model_source="hf"` when calling `utils.modelscope_hub.resolve_model_path`) to load from Hugging Face Hub instead; model ids must be valid on the selected source.

**Downloads default to `~/data`** for both sources (override with the `KIVI_DATA_DIR` environment variable; an explicit `--cache_dir` still takes precedence):

```text
~/data/
├── modelscope/   # ModelScope model snapshots
├── hf/
│   ├── hub/      # Hugging Face model snapshots
│   └── datasets/ # Hugging Face datasets cache
└── datasets/
    ├── longbench/
    └── gsm8k/
```

Benchmark data follows the same rule (`--data_source hf` opts into Hugging Face; leaving it unset means "follow `--model_source`"). **Every loader checks the machine before downloading**, in this order:

1. an explicit directory: `--data_dir`, or `LONGBENCH_DATA_DIR` / `GSM8K_DATA_DIR`, holding `data/*.jsonl` or `data.zip`;
2. an already-extracted copy under the cache dir (`--cache_dir`, default `~/data/datasets`): `<cache_dir>/longbench/data/`, `<cache_dir>/gsm8k/`;
3. an existing ModelScope or Hugging Face snapshot on the machine (for example `~/data/modelscope/hub/datasets/ZhipuAI/LongBench` or `~/.cache/modelscope/hub/datasets/ZhipuAI/LongBench`).

Only when none of these exist does it download: LongBench's `data.zip` (~114 MB) from the ModelScope dataset `ZhipuAI/LongBench`, and the GSM8K split jsonl files declared by `modelscope/gsm8k`. `scripts/long_test.sh` passes `--cache_dir ./cached_models`, so extracted data lands there. Nothing is fetched from `huggingface.co` on the default path; the same local-first check applies to model weights (`--cache_dir`, `cached_models/`, the ModelScope/HF caches, `~/data`), so a second run never re-downloads.

## Quick start

### Load a KIVI baseline model

```python
import torch
from models.llama_kivi import LlamaForCausalLM_KIVI
from transformers import LlamaConfig, AutoTokenizer
from utils.modelscope_hub import resolve_model_path

# ModelScope id by default; use model_source="hf" for a Hugging Face id.
model_path = resolve_model_path(
    "LLM-Research/Meta-Llama-3.1-8B-Instruct",
    model_source="modelscope",
)

config = LlamaConfig.from_pretrained(model_path)
config.k_bits = 2              # 2 or 4
config.v_bits = 2              # 2 or 4
config.group_size = 32
config.residual_length = 128   # number of recent FP tokens
config.use_flash = True        # required by KIVI

model = LlamaForCausalLM_KIVI.from_pretrained(
    model_path,
    config=config,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
    device_map="auto",  # or {"": "cuda:1"} to pin the model to one GPU
)
tokenizer = AutoTokenizer.from_pretrained(model_path)

output = model.generate(**tokenizer("Hello", return_tensors="pt").to(model.device),
                        max_new_tokens=32)
```

For Mistral, import `MistralForCausalLM_KIVI` from `models.mistral_kivi` and use `MistralConfig`. Quantization parameters must be set on the config **before** loading the model.

| Parameter | Meaning | Typical values |
|---|---|---|
| `k_bits` / `v_bits` | K/V cache bit width | 2, 4 |
| `group_size` | Quantization group size | 32, 64, 128 |
| `residual_length` | Number of recent FP tokens | 32, 128 |
| `use_flash` | Use the FlashAttention path | `True` (required) |

### Examples

```bash
python example.py              # GSM8K 5-shot with Llama-3.1-8B-Instruct
python long_context_example.py # passkey retrieval
python mem_spd_test.py         # latency and peak memory

# All three accept --model_name_or_path / --cache_dir / --model_source (default: modelscope)
# and --device to pick a GPU (PyTorch-visible index: --device cuda:1 or --device 1)
python example.py --model_source hf --model_name_or_path meta-llama/Llama-3.1-8B-Instruct --device cuda:1
```

### LongBench

```bash
bash scripts/long_test.sh 0 2 2 32 128 modelscope/Llama-2-7b-ms
python eval_long_bench.py --model Llama-2-7b-ms_4096_2bits_group32_residual128
```

`scripts/long_test.sh` takes `{GPU_ID} {K_BITS} {V_BITS} {GROUP_SIZE} {RESIDUAL_LENGTH} {MODEL} [MODEL_SOURCE] [DATA_DIR]`. `MODEL_SOURCE` defaults to `modelscope` (the Llama-2 base model is published as `modelscope/Llama-2-7b-ms`); pass `hf` to use a Hugging Face id such as `meta-llama/Llama-2-7b-hf`. The optional `DATA_DIR` is forwarded as `--data_dir`. Predictions are written under `pred/`, and `eval_long_bench.py` scores them. Dataset and prompt settings live in `config/`.

`pred_long_bench.py` also accepts `--device` (same visible-index semantics as the example scripts), e.g. `--device 1`; `scripts/long_test.sh` keeps using its first `GPU_ID` argument.

Interrupted runs can be resumed: pass `--resume` to `pred_long_bench.py`, or set `RESUME=1` for `scripts/long_test.sh`. Completed tasks and samples are skipped, and an incomplete trailing JSONL line is truncated to the last complete record. Each prediction directory gets a `run_meta.json`; `--resume` refuses to continue if the model, quantization, max length, prompt or generation-length config changed. Do not combine `--resume` with `m0_baseline.py --repeat > 1` — later repeats would see the completed predictions and skip them.

`config/model2maxlen.json` caps Llama-3.1-8B / Meta-Llama-3.1-8B prompts at **4096** tokens so the 8B LongBench runs fit on a 24GB RTX 3090; raise the entry only when the GPU can hold the prefill logits.

LongBench data is downloaded once from ModelScope and extracted under `./cached_models/longbench/`. To reuse data that is already on the machine (for example a copy synced from another host), point the loader at it instead:

```bash
python pred_long_bench.py --model_name_or_path modelscope/Llama-2-7b-ms \
    --cache_dir ./cached_models --data_dir /path/to/longbench \
    --k_bits 2 --v_bits 2 --group_size 32 --residual_length 128 --device 1
```

`--data_dir` may hold `data/*.jsonl`, `data.zip`, or `{task}.jsonl` directly; nothing is downloaded when the requested task file is found. Add `--data_source hf` only if you deliberately want the Hugging Face `THUDM/LongBench` copy (this needs HF network access).

### M0 baseline records

The M0 scaffolding is in place. GPU-dependent runs still need to be executed on a machine with an NVIDIA GPU:

```bash
# Validate the frozen KIVI config without a GPU
python scripts/m0_baseline.py check \
    --k-bits 2 --v-bits 2 --group-size 32 --residual-length 128

# Record GPU/CUDA/PyTorch/Transformers/git metadata
python scripts/m0_baseline.py env --out results/m0_baselines/env.json

# Repeat a baseline three times; successes and failures are both persisted
python scripts/m0_baseline.py run --name llama2_kivi2_longbench --repeat 3 -- \
    bash scripts/long_test.sh 0 2 2 32 128 modelscope/Llama-2-7b-ms
```

Raw records land in `results/m0_baselines/` (git-ignored). The curated status, fixed KIVI configuration, L1 model-selection record, and the GPU TODO list live in the [M0 Llama baseline record](docs/m0_llama_baseline.md) (Chinese).

### M1 sink calibration (prototype)

M1 adds `kivi_sink/` (read-only attention statistics / sink scores) and `tests/`. It does not touch the KIVI inference path: calibration loads a separate Hugging Face model in its own process, and the `.npz` / JSON artifacts stay outside the model checkpoint.

```mermaid
flowchart LR
    subgraph CAL["Separate calibration process (kivi_sink/)"]
        DATA["LongBench narrativeqa<br/>or --calibration-jsonl"] --> MODEL["HF model<br/>eager (exact / both) or SDPA (proxy)"]
        MODEL --> EXACT["exact: output_attentions<br/>attention mass"]
        MODEL --> PROXY["proxy: read-only k_proj hook<br/>key norm (RoPE-invariant)"]
        EXACT --> SCORE["token score [T]<br/>heads × query range"]
        PROXY --> SCORE
        SCORE --> AL["top-M per layer -> A_l"]
        SCORE --> RESID["--force-prefix K<br/>residual A_l + prefix mass c_l"]
        AL --> OUT["JSON + CSV<br/>optional token-score NPZ"]
        RESID --> OUT
        EXACT -. "both: same forward, Spearman" .-> PROXY
    end

    subgraph KIVI["KIVI / M0 path (unchanged)"]
        ENTRY["example.py / long_context_example.py<br/>pred_long_bench.py / mem_spd_test.py"] --> CACHE["*_KIVI + flash attention<br/>+ 9-tuple quantized cache"]
    end

    CAL -. "no hooks / no imports / no calls" .-> KIVI
```

```bash
# Pure-function smoke test, no model or dataset needed (random Q/K tensors)
python -m kivi_sink.bench.calibration --synthetic --mode both \
    --samples 3 --synthetic-layers 4 --max-length 64 --top-m 2 \
    --output results/sink/calibration/synthetic.json

# Exact attention on a short diagnostic window (eager attention; memory is O(heads * T^2))
python -m kivi_sink.bench.calibration \
    --model LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --mode exact --max-length 512 --samples 8 \
    --output results/sink/calibration/llama31_exact.json

# Exact + key-norm proxy in one eager pass, with a Spearman correlation report
python -m kivi_sink.bench.calibration \
    --model LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --mode both --max-length 512 --samples 8 \
    --output results/sink/calibration/llama31_both.json

# Long-context proxy pass (no attention matrix; read-only k_proj hooks)
python -m kivi_sink.bench.calibration \
    --model LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --mode proxy --max-length 4096 --samples 16 \
    --output results/sink/calibration/llama31_proxy.json \
    --save-token-scores results/sink/calibration/llama31_proxy.npz

# Sampled-query attention proxy (flash-compatible: uses post-RoPE Q/K only, no T x T matrix)
# Exact vs sampled-query proxy correlation on a short diagnostic window
mkdir -p logs
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python -m kivi_sink.bench.calibration \
    --model LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --mode both --proxy-method sampled_query \
    --num-proxy-queries 16 --query-fraction 0.25 \
    --max-length 512 --samples 8 \
    --output results/sink/calibration/llama31_both_sampledq.json \
    > logs/sampledq_calibration.log 2>&1 &

# Long-context sampled-query proxy calibration (SDPA, no attention matrix)
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python -m kivi_sink.bench.calibration \
    --model LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --mode proxy --proxy-method sampled_query \
    --num-proxy-queries 16 --query-fraction 0.25 \
    --max-length 4096 --samples 16 \
    --output results/sink/calibration/llama31_proxy_sampledq.json \
    > logs/sampledq_proxy.log 2>&1 &

# Prefix-aware pass: treat the first K tokens as always-protected, report the
# prefix mass c_l and the residual A_l (top-M computed after excluding 0..K-1).
# nohup keeps the GPU run alive after the ssh session ends.
mkdir -p logs
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python -m kivi_sink.bench.calibration \
    --model LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --mode both --max-length 512 --samples 8 --force-prefix 2 \
    --output results/sink/calibration/llama31_both_prefix2.json \
    > logs/llama31_both_prefix2.log 2>&1 &

# M4.5 prefix detection (E1): build the c_l(k) curve, pick the smallest k
# supported by >= theta*L layers, and register it under
# (model_id, template_hash, calibration_hash).
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python -m kivi_sink.bench.calibration \
    --model LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --mode exact --max-length 512 --samples 8 \
    --detect-prefix --prefix-k-max 8 --prefix-tau 0.5 --prefix-theta 0.5 \
    --prefix-registry results/sink/prefix_registry.json \
    --output results/sink/calibration/llama31_detect.json \
    > logs/llama31_detect.log 2>&1 &

# Evaluate M1 metrics (A_l heterogeneity, stability, proxy correlation, CI width)
# and print pass/warn checks; works on any calibration JSON
python -m kivi_sink.bench.report \
    --input results/sink/calibration/llama31_both.json \
    --min-samples 8 \
    --json-out results/sink/calibration/llama31_both.report.json

# Unit tests (CPU only)
python -m unittest tests.test_sampled_query_proxy -v
python -m unittest discover -s tests -v
```

Calibration defaults to LongBench `narrativeqa`, which is outside both evaluation task lists; `--calibration-jsonl` accepts a separate held-out set, and evaluation tasks are rejected unless `--allow-eval-task` is passed deliberately. Each run writes a JSON summary plus a sibling CSV (per-layer `A_l` statistics and exact-vs-proxy Spearman). `--force-prefix K` treats the leading `K` tokens as an always-protected prefix (use `K=2` for Llama-3-Instruct: BOS + start-header; verify per model/template): the artifact then also carries the prefix mass `c_l` and a *residual* `A_l` whose top-M selection excludes those `K` positions and normalises by the residual total. `python -m kivi_sink.bench.report` turns that JSON into M1 metrics — `A_l` heterogeneity vs the uniform `top_m/T` reference, cross-sample stability, proxy validity, bootstrap CI width — and prints provisional pass/warn checks. Proxy validity now also reports a **residual top-m recall / Jaccard** (`proxy_residual_recall`): the overlap between the proxy's top-`m` and the exact attention top-`m` on post-prefix tokens, which is the metric that matches how `select_tokens` ranks tokens. The current key-norm proxy scores recall@4/8 = 0.000 against a chance floor of ~0.008/0.016, so it is not yet usable in the flash path. key-norm is a **proxy-mode** method: it will be optimised further, the numbers above belong to the old proxy, and it is **never used as a control group** (the layer-uniform control is the score-free `fixed_window`). See the [M1 calibration notes](docs/m1_sink_calibration.md) (Chinese) for the schema, query-fraction semantics, and current GPU TODO list.

### M2 fake-quant protection (prototype)

M2 asks whether token-level sink protection is worth building, before any kernel work. It patches each attention instance with a plain-PyTorch fake-quant forward (`kivi_sink/prototype.py`): K is quantised per channel, V per token, protected tokens stay FP, and the prefill/decode schedule mirrors KIVI. The cache is still full FP plus dequantised values, so M2 measures **accuracy only** — no memory or latency benefit. `models/`, `quant/` and the `use_flash=True` assertion are untouched.

```mermaid
flowchart LR
    CAL["M1 residual A_l<br/>+ calibration E_l"] --> PLAN["allocation.py<br/>P_l = S_l + D_l<br/>force_prefix outside P_l"]
    PLAN --> OPT["LayerOptions per layer"]
    OPT --> SEL["selection.py<br/>prefix + top-S residual"]
    SEL --> CACHE["fake-quant K/V cache<br/>protected tokens FP"]
    CACHE --> PPL["scripts/m2_oracle.py<br/>decode-based PPL"]
```

```bash
# CPU: unit tests + build plans without loading a model
python -m compileall kivi_sink scripts tests
python -m unittest discover -s tests -v

python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --plans_only --num_layers 32 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --e_l_json results/sink/m2/llama31_e_l.json \
    --total_budget 256 --force_prefix 2 \
    --json_out results/sink/m2/plans.json

# GPU: oracle PPL sweep (nohup keeps it alive after ssh disconnects)
mkdir -p logs
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 0 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 256 --force_prefix 2 --selection attention \
    --configs baseline,uniform,random,reverse,attention,quant_error,combined \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --json_out results/sink/m2/llama31_oracle.json \
    > logs/m2_oracle.log 2>&1 &

# GPU: PPL with sampled-query proxy token selection (nohup keeps it alive)
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 0 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 320 --force_prefix 0 --selection sampled_query \
    --proxy_num_queries 16 --query_fraction 0.25 \
    --configs attention \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --json_out results/sink/m2/llama31_oracle_sampledq.json \
    > logs/m2_oracle_sampledq.log 2>&1 &
```

The baseline is un-protected KIVI-2bit; `all_prefill` is the protection ceiling. `--configs` only takes layer-allocation strategies — `oracle`, `key_norm`, `random`, `first` and `fixed_window` are **token-selection modes** passed via `--selection` (e.g. `--selection oracle` ranks by attention × per-token quantisation error; `--selection key_norm` is a **proxy-mode** diagnostic — it will be improved, its current numbers belong to the old proxy, and it is **never a control**; `--selection fixed_window` protects the same contiguous positions in every layer), so compare them by rerunning with a different `--selection`. LongBench wiring is M3; the FP16 reference still comes from `ppl_eval.py`. See the [M2 notes](docs/m2_fake_quant_protection.md) (Chinese) for the quantisation contract, budget semantics, and acceptance criteria.

**Layer-uniform fixed-window control.** To test whether the gain comes from *sink-attention* token selection rather than from spending the same 320 FP slots on arbitrary tokens, every layer protects the same contiguous window `[2, 12)` — 10 positions per layer, 320 slots total, and no forced prefix. `--selection fixed_window` takes the absolute start position from `--selection_offset`:

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m2_oracle.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 0 --k_bits 2 --v_bits 2 \
    --prefill_length 512 --decode_length 2048 --windows 8 \
    --total_budget 320 --force_prefix 0 \
    --configs baseline,uniform --selection fixed_window --selection_offset 2 \
    --json_out results/sink/m2/llama31_uniform_fixed_window.json \
    > logs/m2_uniform_fixed_window.log 2>&1 &
```

**force_prefix ablation.** Every formal run keeps `--force_prefix 2`, so 64 of the 320 protected slots (20%) are always the first two tokens per layer — and BOS is usually each layer's strongest sink, which may be masking the layer-allocation effect. `scripts/m2_force_prefix_ablation.sh` runs the four-point decomposition **sequentially** under a single `nohup` (one model at a time, so a ~20GB run fits a 24GB card), all at the same 320-slot FP budget:

| run | force_prefix | total_budget | isolates |
| --- | --- | --- | --- |
| baseline | 0 | 0 | plain KIVI-2bit |
| prefix-only | 2 | 0 | forced prefix only (`P_l=0`) |
| budget-only | 0 | 320 | layer allocation only |
| full | 2 | 256 | current setting (=320 slots) |

```bash
bash scripts/m2_force_prefix_ablation.sh <GPU_ID> LLM-Research/Meta-Llama-3.1-8B-Instruct
# -> results/sink/m2/llama31_{prefix_only,budget_only,full_320}.json
```

Each job re-measures `A_l` at `query_fraction=0.25` with its own `force_prefix` basis, so the calibration basis matches the run (no reuse of the qf=1.0 `llama31_both_prefix2.json`). If prefix-only ≈ full, the gain is mostly the fixed sink; if `attention` beats `uniform`/`random` only under budget-only, the fixed prefix had been hiding the layer signal.

### M3 main matrix and long-context evaluation

M3 freezes the comparison the rest of the project refers to. The matrix lives in `kivi_sink/bench/m3.py` and is shared by three runners, so PPL, LongBench and NIAH cannot drift apart:

- **`method`** — the main method: layer-wise `A_l` allocation + online attention token selection, **no fixed prefix** (`force_prefix=0`, 320 slots);
- **`fixed_window`** — the layer-uniform control: every layer protects positions `[2,12)`, 320 slots, no prefix, no scores;
- **`prefix_attention`** — the old forced-prefix setting (`force_prefix=2`, 256 attention-selected slots = 320 total). It is kept as the prefix observation: with the same 320 slots, if it matches `method`, the forced prefix adds nothing;
- **`prefix_only`**, **`all_prefill`** (PPL ceiling), **`full_random`** (3 seeds), **`uniform_attention`** (layer-heterogeneity ablation), **`static_attention`** (static top-k vs online selection).

**Fixed prefix is a finding, not a design component.** The main method does not reserve positions 0/1; when layer-heterogeneous selection runs, layers naturally pick those sink tokens. The `prefix_attention` row quantifies this against `method`, `prefix_only` measures the prefix alone, and the static-freeze artifact reports `prefix_hits` (how many layers select position 0/1) as per-layer evidence.

`random` / `reverse` / `quant_error` / `combined` layer allocations are **not re-run**: M3 cites the M2 PPL diagnostic (allocation-strategy spread 0.0018). `key_norm` remains a proxy-mode diagnostic and is never a control.

```mermaid
flowchart LR
    REG["kivi_sink/bench/m3.py<br/>M3_MATRIX"] --> PLAN["allocation.py<br/>P_l per layer"]
    A_L["M1 A_l"] --> PLAN
    PLAN --> OPT["LayerOptions<br/>fp + P_l<br/>main: fp=0"]
    OPT --> SEL["selection.py<br/>attention / fixed_window /<br/>random / static"]
    SEL --> PROTO["prototype.py<br/>chunked eager prefill<br/>fake-quant cache"]
    PROTO --> PPL["m3_matrix.py<br/>512 + 2048 PPL, seeds"]
    PROTO --> LB["m3_longbench.py<br/>pred/&lt;run&gt; → eval_long_bench.py"]
    PROTO --> NIAH["niah_eval.py<br/>≤8k single needle"]
    PPL --> SUM["m3_summary.py"]
    LB --> SUM
    NIAH --> SUM
```

CPU checks (no GPU):

```bash
python -m compileall kivi_sink scripts tests
python -m unittest discover -s tests -v

# Build every plan and its FP-byte / index metadata without loading a model.
python scripts/m3_matrix.py \
    --plans_only --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --num_layers 32 --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --out_dir results/sink/m3/plans_only

# Build and inspect the NIAH cases (tokenizer only).
python scripts/niah_eval.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --cases_only --lengths 1024,2048 --depths 0,0.5,1 --case_seeds 0 \
    --json_out results/sink/m3/niah/cases.json
```

GPU runs on one 24GB card, sequential and detached from ssh (`nohup`):

```bash
mkdir -p logs
nohup bash scripts/m3_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct all \
    > logs/m3_all.log 2>&1 &
tail -f logs/m3_all.log
```

The stages can be run separately:

```bash
# PPL main matrix (full_random included; 3 seeds, deterministic rows 1 seed)
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m3_matrix.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --fp16_json results/sink/ppl/llama31_fp16.json \
    --freeze_static_out results/sink/m3/plans/static_selection.json \
    --out_dir results/sink/m3 --resume > logs/m3_ppl.log 2>&1 &

# LongBench protected row (predictions then the unchanged M0 scorer)
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m3_longbench.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 --method method \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --max_length 4096 --prefill_chunk 512 --resume \
    > logs/m3_longbench_method.log 2>&1 &
python eval_long_bench.py --model Meta-Llama-3.1-8B-Instruct_m3-method_4096_2bits_group32_residual128

# NIAH subset
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/niah_eval.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 --method method \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --lengths 1024,2048,4096 --depths 0,0.25,0.5,0.75,1 \
    --case_seeds 0,1,2 --prefill_chunk 512 --generation low_memory --resume \
    --json_out results/sink/m3/niah/method.json > logs/m3_niah_method.log 2>&1 &
# M3 scope: <=4k single needle, main method only; conclusion is "retrieval not
# damaged".  --generation low_memory can still be raised to 8192 if needed.

# Join the three stages into the M3 table
python scripts/m3_summary.py \
    --ppl_json results/sink/m3/matrix.json \
    --longbench_root pred --niah_dir results/sink/m3/niah \
    --out_md results/sink/m3/summaries/combined.md
```

LongBench keeps the `baseline_v1` contract: `max_length=4096` and the eight English tasks, scored by `eval_long_bench.py`; FP16 51.32 and KIVI-default 50.73 come from `baseline_v1`, so method rows are reported as deltas against both. The NIAH runner is a controlled ≤8k single-needle subset, not the full RULER suite. MultiAlloc is **not reproduced** in this phase because its budget granularity differs; the table does not mix its numbers. See the [M3 notes](docs/m3_main_matrix.md) (Chinese) for the matrix, metadata accounting, static-selection semantics and the pending GPU checklist.

### M4 decode-time delayed quantization (prototype)

M4 adds an **opt-in** decode policy. With `LayerOptions.decode_policy=None` (the default) the prototype's decode path is numerically identical to M3; `tests/test_m4_prototype.py::test_zero_capacity_matches_policy_off` checks that token by token. The 9-tuple cache contract is unchanged — the observation window and dynamic slots live on the attention module and are reset by each prefill. This is still a fake-quant simulation, so the counters describe the mechanism, not a deployment memory saving.

The budget split is strict: `P_l = S_l + D_l`. `combined_static` protects `force_prefix + P_l` tokens at prefill and has no decode policy (the M3 method). Every `dynamic_*` row protects `force_prefix + S_l` at prefill and spends `D_l` slots on decode keep/quantize decisions, so the total slot count is identical.

```mermaid
flowchart LR
    PLAN["kivi_sink/bench/m4.py<br/>P_l = S_l + D_l"] --> OPT["LayerOptions<br/>prefill fp+S_l<br/>decode D_l"]
    OPT --> PROTO["prototype.py decode<br/>FP observation window<br/>+ dynamic slots"]
    POL["decode_policy.py<br/>threshold / score_rank<br/>attention / key_norm"] --> PROTO
    PROTO --> MET["metrics.py<br/>keep/quantize/evict<br/>ms/step + M4-only bytes"]
    PROTO --> PPL["m4_matrix.py<br/>512 + 2048 PPL"]
    PROTO --> GSM["benchmarks/gsm8k.py"]
    PROTO --> LB["m4_longbench.py<br/>pred/ -> eval_long_bench.py"]
    SIM["m4_simulate.py<br/>CPU state transitions"] --> PROTO
```

Modes after the M4.5 cleanup: only the static family `kivi_default` and `combined_static` remains. The `dynamic_*` modes are retired, and any non-default `--decode_threshold` / `--decode_obs_window` / `--decode_score_decay` / `--decode_reorder_every` now fails loudly instead of silently running static. The historical dynamic results below are kept as the archived negative result.

**Latest GPU results (2026-12-07).** Two batches, both on Llama-3.1-8B-Instruct with KIVI 2-bit (group 32, residual 128).

*Batch 1 (2026-12-04/05, old M3 plan fp=2 / total 256).* GSM8K 5-shot, 200 samples: KIVI 70.5% → combined_static 76.0% (+5.5, paired p=0.071); dynamic rows 76.5–77.0%, only +0.5–1.0 over static and not significant (p=0.69–1.0). On the 5-task LongBench subset (50/task), static averages 41.02 vs KIVI 39.67, dynamic 41.31–41.39. The observation window rarely fired: GSM8K answers average ~84 tokens, below the default `obs_window=128`, and 4/5 LongBench tasks are even shorter.

*Batch 2 (2026-12-07, aligned M3 main method fp=0 / total 320).* PPL matrix (8 windows × 512 prefill + 2048 decode, FP16 6.9165): KIVI 7.4027 → combined_static 7.0635 (Δ −0.3392, FP16 gap 0.4863 → 0.1470); every `dynamic_*` row lands within 0.007 PPL of static, and the ranking flips between the two budget conventions — i.e. the difference is noise. GSM8K observation-window sweep (16/32/64, 200 samples each): `combined_static` is 76.5% in all three runs (it is prefill-only), `dynamic_threshold` 77.0/76.0/76.0%, `dynamic_score_rank` 76.0/77.5/76.5%; every paired McNemar test inside a window and across windows has p ≥ 0.25, while all protected rows beat `kivi_default` (70.5%) by 5.5–7.0 points (p = 0.024–0.080). The `multi_news` LongBench sweep (200 samples/window) has predictions but is not scored yet.

**The delayed-quantization mechanism is not demonstrated, and the window sweep makes that harder to explain away**: shrinking the window from 64 to 16 quadruples the keep/quantize decisions (174k → 445k quantized) and raises the simulated cost (2.14 → 2.92 ms/step) without moving accuracy, so "the window never fired" is no longer the explanation. Prefill protection is the only effect that replicates across every metric. See the [M4 notes](docs/m4_decode_policy.md) for the counters, the `D_l = 1` capacity limit and the pending items.

**M4 is closed (2026-12-08).** The mechanism-level reason is that KIVI's residual window *is already* a 128-step delayed quantization: a decode token is read at FP for `residual_length` steps regardless of any keep/quantize decision, so on GSM8K (~84 generated tokens) those decisions cannot change a single value, and on long outputs they only ever buy the single dynamic slot per layer. The question is therefore re-framed as a **budget split**: for a fixed per-layer FP budget `B_l = fp + P_l + R`, how much belongs to the near end (residual window `R`) versus the far end (scattered sink protection `P_l`, plus an auto-detected model prefix `fp`)? The existing data already points one way — 5.4% FP (`R=128` plus 320 protected slots, PPL 7.0635) beats a 40% FP residual window (`R=1024`, PPL 7.2044). See the [pivot note](docs/project_pivot.md) and the new **M4.5** stage.

CPU checks (no GPU or model weights):

```bash
python -m compileall kivi_sink scripts benchmarks tests
python -m unittest discover -s tests -v

# State-transition simulation: counts + invariant checks (bounds, duplicates,
# one-way conversion, causal-mask safety).
python scripts/m4_simulate.py \
    --steps 256 --slots 4 --obs_window 32 --policy score_rank \
    --json_out results/sink/m4/sim_rank.json
python scripts/m4_simulate.py \
    --steps 256 --slots 2 --obs_window 8 --policy threshold \
    --threshold 0.5 --score_mode key_norm \
    --json_out results/sink/m4/sim_threshold.json

# Build plans, S/D split and metadata without loading a model.
python scripts/m4_matrix.py \
    --plans_only --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --num_layers 32 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --out_dir results/sink/m4/plans_only
python benchmarks/gsm8k.py --build_only \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --out_dir results/sink/m4
python scripts/m4_longbench.py --build_only \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --out_dir results/sink/m4
```

GPU runs on one 24GB card, sequential and detached from ssh (`nohup`):

```bash
mkdir -p logs
nohup bash scripts/m4_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct all \
    > logs/m4_all.log 2>&1 &
tail -f logs/m4_all.log
```

The stages can also run separately:

```bash
# PPL: every mode uses the same 512 prefill + 2048 decode contract.
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m4_matrix.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --fp16_json results/sink/ppl/llama31_fp16.json \
    --modes kivi_default,combined_static \
    --out_dir results/sink/m4 --resume > logs/m4_ppl.log 2>&1 &

# GSM8K long output (start with a 200-sample subset).
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python benchmarks/gsm8k.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --modes kivi_default,combined_static \
    --limit 200 --max_new_tokens 256 --prefill_chunk 512 --stop_at_question \
    --out_dir results/sink/m4 --resume > logs/m4_gsm8k.log 2>&1 &
# --stop_at_question is on by default.  The 5-shot stream otherwise continues
# into the next question and the last-number extraction scores ~0% for every
# mode; old GSM8K artifacts without this field are invalid and must be re-run.

# LongBench long-output subset; score with the unchanged M0 evaluator.
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m4_longbench.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --modes kivi_default,combined_static \
    --tasks samsum,multi_news,qmsum,lcc,repobench-p \
    --max_samples 50 --max_length 4096 --prefill_chunk 512 \
    --out_dir results/sink/m4 --resume > logs/m4_longbench.log 2>&1 &
python eval_long_bench.py --model <run_name>   # run_name is printed by the runner
```

Outputs: `results/sink/m4/{matrix.json,gsm8k.json,longbench.json,plans/,runs/,summaries/}` and `pred/<run_name>/`. See the [M4 notes](docs/m4_decode_policy.md) (Chinese) for the state machine, one-way rules, policy definitions, counters and limitations.

### M4.5 FP-budget split: prefix registry, residual-aware selection, E0

The pivot rewrites the budget as `B_l = fp + P_l + R`; the plan schema (`schema_version=2`) now stores `(force_prefix, R, P_l)` and exports `B_l`/`B_total`. The retired `S_l/D_l` split is still readable (v1 plans migrate by taking `P_l = S_l + D_l`). New modules:

- `kivi_sink/prefix_registry.py`: `detect_prefix()` (`c_l(k)` curve + threshold rule), registry read/write, token-id validation and template/calibration hashes;
- residual-aware selection: `LayerOptions.residual_side` (default `"v"`, also covers K's smaller tail) removes `[T - r_side, T)` from the eligible interval; `--residual_side none` restores the pre-M4.5 `[fp, T)` behaviour;
- M4 code is off the main path: `bench/m4.py` only exposes `kivi_default` / `combined_static`, and non-default decode flags are rejected.

E0 measures how many of the protected prefill slots already sit inside KIVI's FP residual window and are therefore wasted. `scripts/prefix_overlap.py` is CPU-only: run records do not persist per-token indices, so it reads either the frozen static selection (`query_fraction=0.25`, the only persisted real indices) or reconstructs online selections from per-position calibration scores + the plan.

```bash
# Primary: frozen static indices, T=512, R sweep.
python scripts/prefix_overlap.py \
    --positions_json results/sink/m3/plans/static_selection.json \
    --lengths 512 --residual_length 32 64 128 256 \
    --json_out results/sink/m45/e0/overlap_static.json \
    --md_out results/sink/m45/e0/overlap_static.md

# Online-selection emulation (saved scores use query_fraction=1.0: lower bound only).
python scripts/prefix_overlap.py \
    --scores_npz results/sink/calibration/llama31_both_prefix2.npz \
    --plan_json results/sink/m3/plans/method.json \
    --lengths 512 --residual_length 128 \
    --json_out results/sink/m45/e0/overlap_method.json

# K-side prefill residual window depends on T % R; sweep T.
python scripts/prefix_overlap.py \
    --positions_json results/sink/m3/plans/static_selection.json \
    --lengths 320 384 448 480 512 --residual_length 128 \
    --json_out results/sink/m45/e0/overlap_static_k_t_sweep.json

python -m unittest tests.test_prefix_overlap tests.test_prefix_registry -v

# E2 equal-byte grid: B_l = R + P_l, one cell per (R, P_l).
# `uniform` is the exact per-layer equal-byte control; add `attention` to
# also run the method allocation (its per-layer B_l varies; the summary
# reports the min/max). R must be a multiple of 32; the R=0 proxy uses R=32
# and therefore overshoots B_l by one step (flagged and excluded from the
# trend). The runner is serial and writes summary.json/.csv/.md.
mkdir -p logs results/sink/m45/e2
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/e2_equal_byte.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 7 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --allocations uniform --budgets 32,64,128 \
    --out_dir results/sink/m45/e2 \
    > logs/e2_grid.log 2>&1 &

# Re-aggregate existing cell JSONs without re-running (CPU):
python scripts/e2_equal_byte.py --summarize_only \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --allocations uniform --out_dir results/sink/m45/e2
```

Result (2026-12-09, `uniform`, 16384 decode tokens): the equal-byte optimum moves almost all bytes to protection — `B_l=64` best is `(R=32, P_l=32)` at **7.1115** (−0.307 vs `R=64`), `B_l=128` best is `(R=96, P_l=32)` at **7.0611** (−0.342 vs `R=128`). Both beat the 8× larger pure residual window `R=1024` (**7.2044**); 32 FP tokens/layer are not enough (7.4636), 64 are. The interior optimum is flat (`(64,64)` is 7.0656) and `R=32, P_l=96` degrades to 7.1136, so keep `R ≥ 64`. fp16 reference is 6.9165. See [results/sink/m45/e2/summary.md](results/sink/m45/e2/summary.md) and the [pivot](docs/project_pivot.md) §5.

Result (2026-12-08): at `T=512`, `R=128`, the static indices put **46.56%** of the 320 V-side protected slots inside `[T-R, T)` (32/32 layers affected, median 50%, max 83%); at `R=256` it is 68.75%. When `T % R != 0` the K residual window is equally wasteful (43–46% at `T=448/480`). Decision: stage 3 selects from `[fp, T - r_side)`, with `r_v = min(T, R)` and `r_k = T % R`. See the [pivot note](docs/project_pivot.md) §5 for the full table.

### E4 large residual window control

`R=1024` with no protection versus the existing `R=128 + 320 protection` row (multi_news 27.28). This is **not** equal-byte: the residual window gets 8× the near-end budget (1024 vs 128). The runner predicts, scores with `eval_long_bench.py`, and builds a per-sample Rouge-L comparison (bootstrap CI, wins/losses, sign test).

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/e4_residual_window.py --run \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 2 --k_bits 2 --v_bits 2 --residual_length 1024 \
    --out_dir results/sink/m45/lb_r1024 \
    > logs/e4_r1024.log 2>&1 &

# Re-summarize existing predictions (CPU); register a non-inferiority margin
# explicitly if the gate is judged at margin > 0 (e.g. --margin 1.0).
python scripts/e4_residual_window.py \
    --protected_pred pred/Meta-Llama-3.1-8B-Instruct_m3-method_4096_2bits_group32_residual128/multi_news.jsonl \
    --residual_pred pred/Meta-Llama-3.1-8B-Instruct_m45-r1024-kivi_default_4096_2bits_group32_residual1024/multi_news.jsonl \
    --margin 1.0
```

Outputs: `results/sink/m45/e4/summary.{json,md}`. Verdict: protection is non-inferior when `mean Δ >= -margin` and the CI lower bound stays above `-margin` (default margin 0).

Result (2026-12-10, multi_news 200, max_length 4096): protected **27.28** (`R=128 + 320`, m3 row) / **27.01** (registry `combined_static`, fp=2 + 256) vs `R=1024` **27.06**. Paired mean Δ is **+0.21** [−0.25, +0.67] and **−0.05** [−0.55, +0.46] — a statistical tie at ~1/7.4 the per-layer FP bytes. Against plain `R=128` (26.63) protection is **+0.64** [+0.24, +1.04], p=0.001. The strict `margin=0` non-inferiority test fails because the CI lower bounds are negative; register `--margin 1.0` or add tasks/samples. See the [pivot](docs/project_pivot.md) §5.

### E1 prefix-detection regression

Four calibration runs (GPU, detached with `nohup`) write one registry per case; keys differ because `template_hash` includes the chat-template mode, BOS handling and system prompt. Each run also computes a 1000-draw bootstrap of the detected `fp`. The four cases run **sequentially inside one background wrapper**, so a single GPU is enough; per-case registry files are still used and the summarizer merges them. Change `GPU` to pick the card.

```bash
mkdir -p logs results/sink/m45/e1
GPU=7        # physical GPU index (follows CUDA_VISIBLE_DEVICES)

# One detached wrapper runs the four cases one after another on the same GPU.
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID GPU="$GPU" bash -c '
set -e
MODEL=LLM-Research/Meta-Llama-3.1-8B-Instruct
COMMON="--device $GPU --model $MODEL --mode exact --max-length 512 --samples 8 \
    --detect-prefix --prefix-k-max 8 --prefix-tau 0.5 --prefix-theta 0.5 \
    --prefix-bootstrap 1000"

echo "[e1] $(date -Is) default template"
python -m kivi_sink.bench.calibration $COMMON --chat-template auto \
    --prefix-registry results/sink/m45/e1/registry_default.json \
    --output results/sink/m45/e1/default.json > logs/e1_default.log 2>&1

echo "[e1] $(date -Is) no chat template"
python -m kivi_sink.bench.calibration $COMMON --chat-template none \
    --prefix-registry results/sink/m45/e1/registry_no_template.json \
    --output results/sink/m45/e1/no_template.json > logs/e1_no_template.log 2>&1

echo "[e1] $(date -Is) no BOS"
python -m kivi_sink.bench.calibration $COMMON --chat-template none --no-special-tokens \
    --prefix-registry results/sink/m45/e1/registry_no_bos.json \
    --output results/sink/m45/e1/no_bos.json > logs/e1_no_bos.log 2>&1

echo "[e1] $(date -Is) system prompt"
python -m kivi_sink.bench.calibration $COMMON --chat-template always \
    --system-prompt "You are a helpful assistant." \
    --prefix-registry results/sink/m45/e1/registry_system.json \
    --output results/sink/m45/e1/system.json > logs/e1_system.log 2>&1

echo "[e1] $(date -Is) all done"
' > logs/e1_all.log 2>&1 &

echo "E1 started; progress: tail -f logs/e1_all.log"

# After all four finish (CPU): check expectations, bootstrap stability and keys.
python scripts/e1_prefix_regression.py \
    --case default=results/sink/m45/e1/default.json \
    --case no_template=results/sink/m45/e1/no_template.json \
    --case no_bos=results/sink/m45/e1/no_bos.json \
    --case system=results/sink/m45/e1/system.json \
    --expect default=2 --expect no_template=0,1 --expect no_bos=0,1 \
    --expect system=any \
    --registry results/sink/m45/e1/registry_default.json \
    --registry results/sink/m45/e1/registry_no_template.json \
    --registry results/sink/m45/e1/registry_no_bos.json \
    --registry results/sink/m45/e1/registry_system.json \
    --json_out results/sink/m45/e1/summary.json \
    --md_out results/sink/m45/e1/summary.md
python -m unittest tests.test_e1_prefix_regression -v
```

Result (2026-12-08, GPU): **4/4 pass** — default `fp=2` (29/32 layers support `k=2`), no_template `fp=1`, no_bos `fp=1`, system prompt `fp=2`; every case is 1000/1000 stable under bootstrap, and the four registry keys are distinct. Two findings worth keeping: `fp` drops from 2 to 1 when the chat header is removed (the second slot is the template header, not a model-level sink), and removing BOS still leaves `fp=1` (the first content token is a sink), so a bare-text fallback of 0 is not what the detector reports. See `results/sink/m45/e1/summary.md` and the [pivot note](docs/project_pivot.md) §5.

### Stage 3: registry validation in the online prefill

`kivi_sink/prefix_runtime.py` wires the registry into the fake-quant prefill. The runner resolves the entry once (from `--prefix_registry` plus the identity stored in `--a_l_json`, or an explicit `--prefix_key`), then before every prefill batch:

1. checks the leading `fp` token ids of **every** row;
2. if all rows match, keeps `fp`; otherwise degrades that batch to `fp = 0`;
3. rewrites each layer from `attention.m2_base_options` with `budget = fp_actual + P_l`, so `P_l` is invariant and unchanged slots go back to the online selector.

`m2_oracle.py`, `m3_matrix.py`, `m4_matrix.py` (PPL), `benchmarks/gsm8k.py`, `m3_longbench.py` and `m4_longbench.py` are wired. Add `--prefix_registry <json>` (and optionally `--prefix_key`) to those commands. The plan's `force_prefix` must equal the entry's `fp`, otherwise the runner fails early (a mismatch is never silently expanded). Batch results land in the record's `prefix` field (`entry_fp`, `matched_sequences`, `degraded_sequences`, `used_fp`); LongBench passes a `pre_forward` hook into `pred_long_bench.get_pred` so each sample is validated right before `generate`.

```bash
# LongBench with prefix validation (chat-template tasks use the default entry;
# the no-build_chat tasks only have BOS, so pair them with the no_template entry).
# The historical A_l file has no prefix_detection.registry_identity, so pass the
# E1 key explicitly (see results/sink/m45/e1/summary.md); omit --prefix_key only
# when --a_l_json itself was produced with --detect-prefix.
# nohup keeps the GPU job alive after ssh disconnects.
mkdir -p logs
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m4_longbench.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --prefix_key a6abe0f443bb99fe \
    --device 7 --k_bits 2 --v_bits 2 --residual_length 128 \
    --modes kivi_default,combined_static --tasks multi_news --max_samples 200 \
    --prefix_registry results/sink/m45/e1/registry_default.json \
    --out_dir results/sink/m45/lb_prefix --resume \
    > logs/m45_lb_prefix.log 2>&1 &
```

Important protocol consequence: PPL corpora are tokenized without BOS (`ppl_eval.tokenize_corpus`), and a token-id-validated entry only matches when the prefix ids are actually shared. A chat-template entry (`fp=2`, BOS+header) therefore **degrades to 0 on WikiText PPL** and on raw/few-shot GSM8K prompts; the `no_template` entry (`fp=1`, BOS) matches GSM8K but not BOS-free PPL. Degrading is safe: position 0 is eligible again and the online selector usually rediscovers it. Use `--prefix_key`/the matching calibration entry for the data format you actually feed, and compare against manual `--force_prefix` runs explicitly rather than assuming they are identical.

GSM8K equivalence check (GPU): the `no_template` entry is BOS-only, so every 5-shot prompt should match. Run the manual and registry variants with the same plan; accuracy must be identical when `matched_sequences == 200`, and the record's `prefix.degraded_sequences` should be 0.

```bash
mkdir -p logs
GPU=7
# Serial: both jobs load the full 8B model, so one card runs them one by one.
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID GPU="$GPU" bash -c '
set -e
COMMON="--model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device $GPU --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/m45/e1/no_template.json \
    --force_prefix 1 --total_budget 320 --modes kivi_default,combined_static \
    --limit 200 --max_new_tokens 256 --prefill_chunk 512 --stop_at_question --resume"
echo "[gsm8k-e1] manual fp=1 $(date -Is)"
python benchmarks/gsm8k.py $COMMON \
    --out_dir results/sink/m45/e1/gsm8k_manual > logs/m45_e1_gsm8k_manual.log 2>&1
echo "[gsm8k-e1] registry $(date -Is)"
python benchmarks/gsm8k.py $COMMON \
    --prefix_registry results/sink/m45/e1/registry_no_template.json \
    --out_dir results/sink/m45/e1/gsm8k_registry > logs/m45_e1_gsm8k_registry.log 2>&1
echo "[gsm8k-e1] done $(date -Is)"
' > logs/m45_e1_gsm8k_all.log 2>&1 &
echo "GSM8K equivalence started; progress: tail -f logs/m45_e1_gsm8k_all.log"
```

### M5 logical dual-pool cache and segmented attention (prototype)

M5 turns the fake-quant protection into an explicit three-segment cache:

```text
FP protected pool    scattered sink-selected tokens (FP K/V)
KIVI quantized pool  compact uint8 codes + per-group scale/min
recent FP window     contiguous latest residual_length tokens
```

It is **opt-in** (`LayerOptions.dual_pool=True`, or `--dual_pool` on the runners) and off by default, so M3/M4 numerics are untouched. `models/`, `quant/`, the CUDA kernel and the `use_flash=True` assertion are not modified; the 9-tuple cache is still maintained for the outer contract. The cache keeps compact low-bit codes, but this is a logical PyTorch prototype, not a deployment memory or latency claim.

```mermaid
flowchart LR
    KV["prefill K/V"] --> DPC["dual_pool_cache.py<br/>quant codes + FP pool<br/>+ recent window"]
    TRK["M4 dynamic slots<br/>(optional overlay)"] --> DPC
    DPC --> LAY["cache_state.py<br/>three-segment partition"]
    LAY --> SEG["segmented_attention.py<br/>FP + quant segments<br/>online softmax merge"]
    SEG --> OUT["attention output<br/>+ dense probs for M4"]
    DPC --> MEM["memory_accounting.py<br/>FP/quant/scale/metadata<br/>effective bits/token"]
    SEG --> PPL["m4_matrix.py --dual_pool"]
    SEG --> LB["m3_longbench.py --dual_pool<br/>pred/ -> eval_long_bench.py"]
    VAL["m5_validate.py<br/>dense vs dual"] --> SEG
```

K and V quantise on different schedules (K in `residual_length` blocks, V one token at a time), so each side gets its own three-segment layout. Segmented attention uses the joint partition “FP on either side” so K/V tokens stay paired by absolute position. The decode order matches the dense prototype: `append → read → finalize_step`.

CPU checks (no GPU or model weights):

```bash
python -m compileall kivi_sink scripts benchmarks tests
python -m unittest discover -s tests -v

# Synthetic dense-vs-dual correctness, partition validation, memory report.
python scripts/m5_validate.py \
    --seq-len 32 --steps 16 --budget 5 --selection fixed_window \
    --json-out results/sink/m5/validate.json
# passed=true; float32 decode max abs error is typically ~3e-8.

python scripts/m5_validate.py --seq-len 64 --steps 32 --budget 8 \
    --selection attention --tolerance 1e-3

# 4k synthetic prefill + 128 decode steps (CPU; passes with ~1e-7 error)
python scripts/m5_validate.py --seq-len 4096 --steps 128 --budget 16 \
    --selection attention --tolerance 1e-3 \
    --json-out results/sink/m5/validate_4k.json

# E5 (CPU): scan R=32/128/256 over the same dense-vs-dual harness; each case
# re-checks the three-segment partition, the FP/quant/metadata ledger and that
# an empty (disabled) dynamic overlay is a no-op. 300 decode steps make every
# R cross at least one full K block.
python scripts/m5_validate.py --residual-lengths 32,128,256 \
    --seq-len 512 --steps 300 --budget 32 \
    --json-out results/sink/m5/e5_residual_scan.json
```

Result (2026-12-10): all three `R` values pass — prefill error `0`, decode max abs error `7.5e-8`, partition/ledger/no-op checks all true. The K recent window follows `length % R` (12/44/44 tokens at length 812) while V keeps `min(length, R)` (32/128/256); the ledger's effective-bits number is synthetic-config dependent, so use it only as a consistency check.

GPU runs on one 24GB card, sequential and detached from ssh (`nohup`):

```bash
mkdir -p logs
nohup bash scripts/m5_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct all \
    > logs/m5_all.log 2>&1 &
tail -f logs/m5_all.log

# Separate stages: validate | ppl | longbench
bash scripts/m5_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct ppl
bash scripts/m5_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct longbench
```

The same runners work directly. PPL reuses the M4 decode contract and adds `--dual_pool`:

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m4_matrix.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --fp16_json results/sink/ppl/llama31_fp16.json \
    --prefill_length 512 --decode_length 512 --windows 2 \
    --total_budget 320 --force_prefix 0 \
    --modes combined_static --dual_pool \
    --out_dir results/sink/m5/ppl --resume > logs/m5_ppl.log 2>&1 &
```

LongBench predictions with the dual-pool cache (then score with the unchanged M0 evaluator):

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m3_longbench.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 --method method --dual_pool \
    --run_suffix m5-dual-method --max_samples 5 --max_length 4096 \
    --prefill_chunk 512 > logs/m5_longbench.log 2>&1 &
run=$(ls -td pred/*_m5-dual-method_* | head -1)
python eval_long_bench.py --model "$(basename "$run")"
```

Outputs: `results/sink/m5/validate.json`, `results/sink/m5/ppl/{matrix.json,plans/,runs/}` (the PPL record also stores `dual_pool_memory`), `pred/<run_name>/` and `results/sink/m5/longbench_*.json`. The standard GPU validation outputs live under `results/sink/m5/standard/` (`validate.json`, `ppl_dual/`, `ppl_dense/`, `longbench_dual_method.json`) with 200-sample predictions in `pred/..._m5-dual-method-200_.../`. See the [M5 notes](docs/m5_dual_pool_cache.md) (Chinese) for the partition contract, schedule, joint layout, memory fields and limitations.

Standard GPU result (2026-12-10, Llama-3.1-8B, 2-bit, `R=128`, `fp=0`, `B=320`, plan `de3a3ab60a7b89ac`): the same-plan dense / dual PPL at 8×2048 is **7.05423 / 7.05570** (Δ **+0.00147**, +0.02%; fp16 6.9165); the dual run is 2.48× slower (939 s vs 379 s, pure-PyTorch prototype). On LongBench (200 samples/task) the dual-pool mean is **50.85** vs **50.94** for the aligned first-200 `m3-method` slice (Δ **−0.09**; paired 1600 samples: mean −0.090, 95% CI [−0.221, +0.023], sign test p=0.116; only `multi_news` is nominally p=0.040). The current-code dense PPL baseline is 7.0542 rather than the M3-era 7.0635 (−0.0093), attributed to the residual-aware selection interval fix. See [results/sink/m5/standard/](results/sink/m5/standard/) and the [results note](docs/sink_protection_results.md).

### M6 efficiency profiling and fused segmented decode kernel (prototype)

M6 profiles the decode/prefill path and prototypes a fused decode kernel that reads the M5 compact cache storage directly instead of rebuilding dense `[length]` segments:

```mermaid
flowchart LR
    CACHE["DualPoolCache<br/>quant codes + FP pool<br/>+ recent window"] --> VIEW["kernel_attention.py<br/>KernelRowView<br/>FP segment + compact quant segment"]
    VIEW --> TORCH["torch reference<br/>chunked dequant +<br/>online softmax"]
    VIEW --> TRITON["triton_segmented.py<br/>fused dequant +<br/>online softmax (GPU)"]
    PROT["prototype.py<br/>LayerOptions.decode_kernel<br/>(requires dual_pool=True)"] --> VIEW
    PROT --> PROF["profiling.py<br/>SectionProfiler<br/>attention / score_update /<br/>index_maintenance /<br/>quantize_dequantize /<br/>python_overhead"]
    PROF --> PROF_RUN["scripts/m6_profile.py<br/>timing pass + profiling pass"]
    TORCH --> PROF_RUN
    TRITON --> PROF_RUN
    PROF_RUN --> REPORT["bench/m6.py<br/>latency / tokens/s / peak mem<br/>profile.json/.csv/.md"]
    REPORT --> PPL["m4_matrix.py --dual_pool<br/>--decode_kernel triton (PPL)"]
    REPORT --> LB["m3_longbench.py --dual_pool<br/>--decode_kernel triton (LongBench)"]
```

Control groups (same output length, timed token count and KV state): `kivi_default` (native KIVI path, end-to-end metrics only), `dense_dequant` (M2 dense fake-quant), `logical_dual_pool` (M5 `segments()` + `segmented_attention`), `segmented_kernel` (M6 compact read; `--kernel_backend torch|triton`). The torch reference is **not** a CUDA kernel: with no Triton measurement the report records the roadmap's degraded mode (profiling hotspot + logical dual-pool correctness + theoretical accounting) and never claims a speedup.

CPU checks (no GPU or model weights):

```bash
python -m compileall kivi_sink scripts tests
python -m unittest discover -s tests -v
python -m unittest tests.test_m6 -v

# Synthetic 4-control-equivalent smoke: timing, tokens/s, section profile,
# output equivalence and KV-state digest (~1 s on CPU).
python scripts/m6_profile.py --synthetic \
    --prefill_length 512 --decode_steps 64 --profile_steps 32 \
    --warmup_steps 2 --residual_length 128 --group_size 32 \
    --slots_per_layer 10 --force_prefix 0 \
    --json_out results/sink/m6/profile_cpu.json \
    --md_out results/sink/m6/profile_cpu.md \
    --csv_out results/sink/m6/profile_cpu.csv
```

The CPU synthetic report (`results/sink/m6/profile_cpu.md`, float32 stub, 512 prefill + 64 decode) shows: dense 0.298 ms/step, logical dual-pool 0.795 ms/step, segmented kernel (torch reference) 1.129 ms/step; max output diff 2.2e-8 and identical final `DualPoolCache` digests for both dual-pool rows. Decode hotspots differ by implementation: `quantize_dequantize` 53.8%/63.6% for dense/dual-pool vs `attention` 71.8% for the torch reference (its chunked Python loop), which is why the torch backend is never used for a speedup claim.

GPU results (`results/sink/m6/profile_gpu_torch.*`, `profile_gpu_triton.*`, `ppl_triton_formal/`, `pred/..._m6-triton-method_.../`), Llama-3.1-8B, 2-bit, `R=128`, `slots_per_layer=10`, fp16:

- **Profiling (batch 1, 512 prefill + 128 decode, `profile_gpu_triton`, warmup=16)**: kivi_default 79.4, dense 92.0, logical dual-pool 182.9, segmented kernel (Triton) **157.6 ms/step** (6.35 tok/s, 1.16× vs dual, 0.58× vs dense; peak 15.47 GB; max logit diff 0.078). Decode sections: dense/dual hotspot `quantize_dequantize` 45.7%/45.6%; Triton hotspot **`index_maintenance` 49.4% (110.7 ms/step)**, while its `attention` section is only **7.1% (15.9 ms/step)** vs dual's 87.0 ms/step (~5.5× faster kernel core); `quantize_dequantize` 22.3%, `python_overhead` 21.2%. Torch reference (`profile_gpu_torch`) is 457.1 ms/step with `attention` 66.0%.
- **Formal PPL (8×2048)**: Triton **7.05134** vs M5 dense 7.05423 / dual 7.05570 (Δ −0.041% / −0.062% vs M5; fp16 gap 0.13487); logical ledger identical byte-for-byte (1,587,705,856 B). Wall time 1591.9 s vs 939.1 s (dual) / 378.6 s (dense) because the runner loops per batch row in Python at batch=8.
- **LongBench (Triton, 8 tasks × 200)**: mean **50.911** vs M5 dual 50.851 / M3 200-slice 50.941 (Δ −0.03 vs M3, +0.06 vs M5; per-task |Δ| ≤ 0.18 except qasper +0.45 vs M5 low point).
- **Gate note**: `kv_state_equivalence=true` (structural state); `output_equivalence=false` only because `logical_dual_pool` max logit diff 0.125 exceeds the default 0.1 tolerance (kernel row 0.078 passes, `kivi_default` excluded). The KV-state gate compares structural layout (positions/lengths/shapes) strictly while keeping the tensor-value digest informational; metric/tolerance fix is on the follow-up list.

The Triton kernel is therefore numerically validated and shows real kernel-core gains, but is not a deployment speedup yet: `index_maintenance` Python view construction (49.4%), per-row batch loops (batch=8 PPL 1.70× slower than dual), PyTorch `finalize_step` quantisation (22.3%), no bit packing and the still-maintained 9-tuple dense cache remain open optimisation items (see the [M6 notes](docs/m6_kernel_profiling.md)).

GPU model benchmark, detached from ssh with `nohup` (single 24GB card, serial stages):

```bash
mkdir -p logs
# validate (unit tests incl. Triton equivalence on GPU) -> torch -> triton
nohup bash scripts/m6_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct all \
    > logs/m6_all.log 2>&1 &
tail -f logs/m6_all.log

# Individual stages: validate | torch | triton
bash scripts/m6_gpu_runs.sh 4 LLM-Research/Meta-Llama-3.1-8B-Instruct triton
```

Direct runner invocation (same as the script for the Triton backend):

```bash
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m6_profile.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 --group_size 32 --residual_length 128 \
    --prefill_length 512 --decode_steps 128 --profile_steps 32 \
    --slots_per_layer 10 --force_prefix 0 \
    --kernel_backend triton \
    --json_out results/sink/m6/profile_gpu.json \
    --md_out results/sink/m6/profile_gpu.md \
    --csv_out results/sink/m6/profile_gpu.csv \
    > logs/m6_profile.log 2>&1 &
```

Accuracy regression with the fused kernel path (existing PPL and LongBench runners accept `--decode_kernel torch|triton`, which requires `--dual_pool`; default `None` keeps prior behaviour identical):

```bash
# PPL (512 prefill + 512 decode smoke; then score/LongBench)
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m4_matrix.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 \
    --a_l_json results/sink/calibration/llama31_both_prefix2.json \
    --fp16_json results/sink/ppl/llama31_fp16.json \
    --prefill_length 512 --decode_length 512 --windows 2 \
    --total_budget 320 --force_prefix 0 \
    --modes combined_static --dual_pool --decode_kernel triton \
    --out_dir results/sink/m6/ppl_triton --resume \
    > logs/m6_ppl_triton.log 2>&1 &

# LongBench (200 samples/task, then the unchanged M0 scorer)
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python scripts/m3_longbench.py \
    --model_name_or_path LLM-Research/Meta-Llama-3.1-8B-Instruct \
    --device 4 --k_bits 2 --v_bits 2 --method method \
    --dual_pool --decode_kernel triton \
    --run_suffix m6-triton-method --max_samples 200 \
    --max_length 4096 --prefill_chunk 512 > logs/m6_lb_triton.log 2>&1 &
run=$(ls -td pred/*_m6-triton-method_* | head -1)
python eval_long_bench.py --model "$(basename "$run")"
```

Outputs: `results/sink/m6/profile_cpu.*`, `profile_gpu_torch.*`, `profile_gpu_triton.*`, `ppl_triton_formal/`; GPU jobs land in `logs/m6_*.log`. See the [M6 notes](docs/m6_kernel_profiling.md) (Chinese) for the section definitions, `KernelRowView` contract, Triton limitations and follow-up optimisation list.

## Repository layout

```text
models/        KIVI implementations for Llama and Mistral (*_kivi.py)
quant/         Triton quantization/packing + CUDA extension (kivi_gemv)
utils/         argument parsing and data helpers
config/        model paths, max lengths, and LongBench prompts
scripts/       M0-M6 runners: m0_baseline.py, m2_oracle.py, m3_matrix.py,
               m3_longbench.py, niah_eval.py, m3_summary.py,
               m4_matrix.py, m4_longbench.py, m4_simulate.py,
               m5_validate.py, m6_profile.py, m3_gpu_runs.sh,
               m4_gpu_runs.sh, m5_gpu_runs.sh, m6_gpu_runs.sh;
               M4.5: prefix_overlap.py (E0), e1_prefix_regression.py (E1),
               e2_equal_byte.py (E2)
benchmarks/    M4 long-output GSM8K benchmark
kivi_sink/     M1 calibration + M2 prototype + M3 matrix/NIAH + M4.5 prefix
               registry/runtime + M5 dual-pool cache/segmented attention/
               memory accounting + M6 profiling/kernel_attention/triton_segmented
tests/         unit tests for kivi_sink and the M2-M6 / M4.5 runners (CPU only)
docs/          research plan, roadmap, M0-M6 notes, code walkthrough
example.py, long_context_example.py, mem_spd_test.py
pred_long_bench.py, eval_long_bench.py, metrics.py
```

## Evaluation plan

Accuracy and efficiency will be compared under identical model, tokenization, generation parameters, KIVI bit configuration, recent FP window `R`, effective FP-byte budget, and context/generation length distributions:

- Layer-score validity: small-scale protection sweeps on representative layers (diagnostic only).
- Prefill sink protection: WikiText / PG19 perplexity, RULER / NIAH, LongBench long-input short-output tasks.
- Decode delayed quantization: GSM8K, MATH, MBPP / HumanEval, and LongBench long-output tasks.
- Proxy validity: rank correlation between exact cumulative attention scores and key-similarity / activation proxies.
- Overhead: calibration cost, per-step score updates, slot decisions, metadata, logical FP/quantized pool memory, effective bits per token, and tokens/s.

## Documentation

- [Research proposal (Chinese)](docs/KV%20Cache量化优化.md) — problem, method, baselines, ablations, risks.
- [Engineering roadmap (Chinese)](docs/kv_cache_sink_protection_roadmap.md) — M0–M7 tasks, deliverables, acceptance criteria, and verification commands.
- [M0 Llama baseline record (Chinese)](docs/m0_llama_baseline.md) — L1 selection, fixed KIVI config, environment template, GPU TODO list.
- [M1 calibration notes (Chinese)](docs/m1_sink_calibration.md) — attention stats, sink scores, calibration commands, output schema, GPU TODO list.
- [M2 fake-quant protection notes (Chinese)](docs/m2_fake_quant_protection.md) — fake-quant contract, budget plan, online selection, oracle PPL runner, acceptance status.
- [M3 main-matrix notes (Chinese)](docs/m3_main_matrix.md) — frozen matrix, multi-seed rules, static top-k ablation, LongBench/NIAH runners, GPU checklist.
- [M4 decode-policy notes (Chinese)](docs/m4_decode_policy.md) — observation window, dynamic slots, one-way rules, threshold/rank policies, counters, CPU/GPU commands and limitations. **Closed as a negative result on 2026-12-08.**
- [M5 dual-pool notes (Chinese)](docs/m5_dual_pool_cache.md) — three-segment cache, segmented attention, logical memory ledger and validation commands.
- [M6 profiling and kernel notes (Chinese)](docs/m6_kernel_profiling.md) — section profiler, fused segmented decode kernel (torch reference + Triton), control groups, equivalence gates, CPU results and GPU commands.
- [Project pivot note (Chinese)](docs/project_pivot.md) — why the focus moved from decode-time delayed quantization to the fixed FP-budget split, the updated four-stage pipeline, the staged migration plan and the benchmarks still to run.
- [Code walkthrough (Chinese)](docs/KIVI_项目结构与代码链路分析.md) — cache state machine, kernel layout, and extension points.
- [LongBench results](docs/long_bench.md) — upstream KIVI results for LongChat and Mistral.

## Citation

SinkBudget builds on KIVI. If you use the baseline implementation, please cite:

```bibtex
@article{liu2024kivi,
  title={KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache},
  author={Liu, Zirui and Yuan, Jiayi and Jin, Hongye and Zhong, Shaochen and Xu, Zhaozhuo and Braverman, Vladimir and Chen, Beidi and Hu, Xia},
  journal={arXiv preprint arXiv:2402.02750},
  year={2024}
}
```

## License

MIT. See [LICENSE](LICENSE). Upstream KIVI is also released under the MIT License.
