#!/usr/bin/env bash
# M2 force_prefix ablation: split the protection gain into
#   (a) the always-protected prefix (BOS + template header) and
#   (b) the layer-wise budget allocation on the remaining tokens.
#
# All jobs run under nohup so they survive an ssh disconnect.
#
# Usage:
#   bash scripts/m2_force_prefix_ablation.sh [GPU_ID] [MODEL]
#     GPU_ID  default 0
#     MODEL   default LLM-Research/Meta-Llama-3.1-8B-Instruct
#
# Outputs: results/sink/m2/llama31_{prefix_only,budget_only,full_320}.json
# Logs:    logs/m2_{prefix_only,budget_only,full_320}.log
#
# Each job self-calibrates A_l at query_fraction=0.25 with its own
# force_prefix basis (prefix-only/full use residual A_l, budget-only uses the
# full A_l), so the calibration口径 matches the run instead of reusing the
# qf=1.0 llama31_both_prefix2.json artifact.
set -euo pipefail

gpuid=${1:-0}
model=${2:-LLM-Research/Meta-Llama-3.1-8B-Instruct}
out_dir=results/sink/m2
mkdir -p "$out_dir" logs

common=(
    python scripts/m2_oracle.py
    --model_name_or_path "$model"
    --device "$gpuid" --k_bits 2 --v_bits 2
    --prefill_length 512 --decode_length 2048 --windows 8
    --calibration_samples 8 --selection attention
)

# (1) prefix-only: keep the 2 forced prefix tokens, no extra layer budget.
#     total_budget=0 -> P_l=0, so budget per layer = force_prefix = 2.
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    "${common[@]}" \
    --force_prefix 2 --total_budget 0 \
    --configs baseline,uniform \
    --json_out "$out_dir/llama31_prefix_only.json" \
    > logs/m2_prefix_only.log 2>&1 &
echo "[ablation] prefix-only  -> logs/m2_prefix_only.log  (pid $!)"

# (2) budget-only: no forced prefix; keep the same 320 protected slots.
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    "${common[@]}" \
    --force_prefix 0 --total_budget 320 \
    --configs baseline,uniform,random,reverse,attention,quant_error,combined \
    --json_out "$out_dir/llama31_budget_only.json" \
    > logs/m2_budget_only.log 2>&1 &
echo "[ablation] budget-only  -> logs/m2_budget_only.log  (pid $!)"

# (3) full: forced prefix + 256 layer budget = 2*32 + 256 = 320 slots.
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID \
    "${common[@]}" \
    --force_prefix 2 --total_budget 256 \
    --configs baseline,uniform,attention \
    --json_out "$out_dir/llama31_full_320.json" \
    > logs/m2_full_320.log 2>&1 &
echo "[ablation] full         -> logs/m2_full_320.log     (pid $!)"

echo "[ablation] launched 3 jobs on GPU ${gpuid}; tail the logs in logs/."
