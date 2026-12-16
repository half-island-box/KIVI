#!/usr/bin/env bash
# M6 GPU profiling + kernel prototype benchmark (detached from ssh via nohup).
#
# Stages run sequentially on one 24GB card.  The wrapper re-executes itself
# under nohup when M6_CHILD is unset, so the job survives an ssh disconnect.
#
# Usage (from the repo root):
#   bash scripts/m6_gpu_runs.sh [GPU_ID] [MODEL] [STAGE]
#     GPU_ID  default 0 (bare index or cuda:N)
#     MODEL   default LLM-Research/Meta-Llama-3.1-8B-Instruct
#     STAGE   validate | torch | triton | all   (default all)
#
# Environment overrides:
#   K_BITS=2 V_BITS=2 GROUP_SIZE=32 RESIDUAL_LENGTH=128
#   PREFILL_LENGTH=512 DECODE_STEPS=128 PROFILE_STEPS=32 WARMUP_STEPS=2
#   BATCH_SIZE=1 SLOTS_PER_LAYER=10 FORCE_PREFIX=0 SELECTION=attention
#   BLOCK_SIZE=64 TRITON_BLOCK_N=32 TOLERANCE (empty = runner default)
#   M6_OUT=results/sink/m6
#
# Outputs:
#   results/sink/m6/profile_gpu_torch.{json,md,csv}
#   results/sink/m6/profile_gpu_triton.{json,md,csv}
#   logs/m6_<stage>.log
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ "${M6_CHILD:-0}" != "1" ]]; then
    stage=${3:-all}
    mkdir -p logs
    M6_CHILD=1 nohup bash "$0" "$@" > "logs/m6_${stage}.log" 2>&1 &
    echo "[m6] detached stage=${stage} -> logs/m6_${stage}.log (pid $!)"
    echo "[m6] follow with: tail -f logs/m6_${stage}.log"
    exit 0
fi

gpu=${1:-0}
model=${2:-LLM-Research/Meta-Llama-3.1-8B-Instruct}
stage=${3:-all}

k_bits=${K_BITS:-2}
v_bits=${V_BITS:-2}
group_size=${GROUP_SIZE:-32}
residual_length=${RESIDUAL_LENGTH:-128}
prefill_length=${PREFILL_LENGTH:-512}
decode_steps=${DECODE_STEPS:-128}
profile_steps=${PROFILE_STEPS:-32}
warmup_steps=${WARMUP_STEPS:-2}
batch_size=${BATCH_SIZE:-1}
slots_per_layer=${SLOTS_PER_LAYER:-10}
force_prefix=${FORCE_PREFIX:-0}
selection=${SELECTION:-attention}
block_size=${BLOCK_SIZE:-64}
triton_block_n=${TRITON_BLOCK_N:-32}
out=${M6_OUT:-results/sink/m6}
tolerance=${TOLERANCE:-}

mkdir -p "$out" logs

common=(
    --model_name_or_path "$model"
    --device "$gpu"
    --k_bits "$k_bits" --v_bits "$v_bits"
    --group_size "$group_size" --residual_length "$residual_length"
    --prefill_length "$prefill_length" --decode_steps "$decode_steps"
    --profile_steps "$profile_steps" --warmup_steps "$warmup_steps"
    --batch_size "$batch_size" --slots_per_layer "$slots_per_layer"
    --force_prefix "$force_prefix" --selection "$selection"
    --block_size "$block_size" --triton_block_n "$triton_block_n"
)
if [[ -n "$tolerance" ]]; then
    common+=(--tolerance "$tolerance")
fi

run_validate() {
    echo "[m6] unit tests (CPU/CUDA correctness, Triton test included when available)"
    python -m unittest tests.test_m6 -v
}

run_backend() {
    local backend=$1
    echo "[m6] model profile backend=${backend} $(date -Is)"
    python scripts/m6_profile.py \
        "${common[@]}" \
        --kernel_backend "$backend" \
        --json_out "$out/profile_gpu_${backend}.json" \
        --md_out "$out/profile_gpu_${backend}.md" \
        --csv_out "$out/profile_gpu_${backend}.csv"
}

case "$stage" in
    validate) run_validate ;;
    torch) run_backend torch ;;
    triton) run_backend triton ;;
    all)
        run_validate
        run_backend torch
        run_backend triton
        ;;
    *)
        echo "unknown stage: $stage (choose validate|torch|triton|all)" >&2
        exit 2
        ;;
esac

echo "[m6] stage=${stage} done $(date -Is)"
