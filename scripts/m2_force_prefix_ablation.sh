#!/usr/bin/env bash
# M2 force_prefix ablation: split the protection gain into
#   (a) the always-protected prefix (BOS + template header) and
#   (b) the layer-wise budget allocation on the remaining tokens.
#
# The three jobs run **sequentially** on a single GPU: each job is its own
# python process, so peak VRAM is one model, not three (~20GB each would OOM a
# 24GB card if run concurrently). The whole sequence is detached under nohup so
# it survives an ssh disconnect.
#
# Usage (from the repo root):
#   bash scripts/m2_force_prefix_ablation.sh [GPU_ID] [MODEL]
#     GPU_ID  default 0 (bare index: 7 == cuda:7, or pass cuda:7)
#     MODEL   default LLM-Research/Meta-Llama-3.1-8B-Instruct
#
# Outputs: results/sink/m2/llama31_{prefix_only,budget_only,full_320}.json
# Logs:    logs/m2_ablation.log (sequence) + logs/<run>.log (per job)
#
# Each job self-calibrates A_l at query_fraction=0.25 with its own
# force_prefix basis (prefix-only/full use residual A_l, budget-only uses the
# full A_l), so the calibration matches the run instead of reusing the qf=1.0
# llama31_both_prefix2.json artifact.
set -euo pipefail

# Always operate relative to the repo root, regardless of the caller's cwd.
cd "$(dirname "$0")/.."

# Re-launch under nohup unless we are already the detached child. This keeps a
# single nohup wrapper alive across ssh disconnects while jobs run in order.
if [[ "${M2_ABLATION_CHILD:-0}" != "1" ]]; then
    mkdir -p logs
    M2_ABLATION_CHILD=1 nohup bash "$0" "$@" > logs/m2_ablation.log 2>&1 &
    echo "[ablation] detached sequential run -> logs/m2_ablation.log (pid $!)"
    echo "[ablation] follow with: tail -f logs/m2_ablation.log"
    exit 0
fi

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

# Run one job in the foreground; its process exits (freeing VRAM) before the
# next starts. Per-job output goes to logs/<run>.log so the sequence log stays
# short.
run_one() {
    local name="$1"
    shift
    echo "[ablation] $(date '+%Y-%m-%dT%H:%M:%S%z') start ${name}"
    "${common[@]}" "$@" \
        --json_out "$out_dir/${name}.json" \
        > "logs/${name}.log" 2>&1
    echo "[ablation] $(date '+%Y-%m-%dT%H:%M:%S%z') done  ${name}  (-> ${out_dir}/${name}.json)"
}

# (1) prefix-only: keep the 2 forced prefix tokens, no extra layer budget.
#     total_budget=0 -> P_l=0, so budget per layer = force_prefix = 2.
run_one llama31_prefix_only \
    --force_prefix 2 --total_budget 0 \
    --configs baseline,uniform

# (2) budget-only: no forced prefix; keep the same 320 protected slots.
run_one llama31_budget_only \
    --force_prefix 0 --total_budget 320 \
    --configs baseline,uniform,random,reverse,attention,quant_error,combined

# (3) full: forced prefix + 256 layer budget = 2*32 + 256 = 320 slots.
run_one llama31_full_320 \
    --force_prefix 2 --total_budget 256 \
    --configs baseline,uniform,attention

echo "[ablation] all three sequential runs finished on GPU ${gpuid}."
