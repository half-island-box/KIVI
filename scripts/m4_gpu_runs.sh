#!/usr/bin/env bash
# M4 GPU orchestration: PPL matrix, GSM8K long-output, LongBench long-output.
#
# Every stage runs sequentially on one 24GB card.  The wrapper detaches itself
# under nohup so the run survives an ssh disconnect.
#
# Usage (from the repo root):
#   bash scripts/m4_gpu_runs.sh [GPU_ID] [MODEL] [STAGE]
#     GPU_ID  default 0 (bare index or cuda:N)
#     MODEL   default LLM-Research/Meta-Llama-3.1-8B-Instruct
#     STAGE   ppl | gsm8k | longbench | all        (default all)
#
# Environment overrides:
#   K_BITS=2 V_BITS=2 GROUP_SIZE=32 RESIDUAL_LENGTH=128
#   PREFILL_CHUNK=512
#   A_L_JSON=results/sink/calibration/llama31_both_prefix2.json
#   FP16_PPL=results/sink/ppl/llama31_fp16.json
#   M4_OUT=results/sink/m4
#   PPL_MODES=kivi_default,combined_static,dynamic_immediate,dynamic_threshold,dynamic_score_rank,dynamic_key_norm
#   GSM8K_MODES=kivi_default,combined_static,dynamic_immediate,dynamic_threshold,dynamic_score_rank
#   GSM8K_LIMIT=200 GSM8K_MAX_NEW_TOKENS=256
#   LB_MODES=combined_static,dynamic_immediate,dynamic_threshold,dynamic_score_rank
#   LB_TASKS=samsum,multi_news,qmsum,lcc,repobench-p
#   LB_MAX_SAMPLES=50 MAX_LENGTH=4096
#
# Outputs:
#   results/sink/m4/matrix.json + plans/ + runs/ + summaries/m4_ppl.{csv,md}
#   results/sink/m4/gsm8k.json + gsm8k/<mode>.jsonl + summaries/m4_gsm8k.{csv,md}
#   pred/<run_name>/{task}.jsonl + results/sink/m4/longbench.json
#   logs/m4_<stage>.log
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ "${M4_CHILD:-0}" != "1" ]]; then
    stage=${3:-all}
    mkdir -p logs
    M4_CHILD=1 nohup bash "$0" "$@" > "logs/m4_${stage}.log" 2>&1 &
    echo "[m4] detached stage=${stage} -> logs/m4_${stage}.log (pid $!)"
    echo "[m4] follow with: tail -f logs/m4_${stage}.log"
    exit 0
fi

gpu=${1:-0}
model=${2:-LLM-Research/Meta-Llama-3.1-8B-Instruct}
stage=${3:-all}

k_bits=${K_BITS:-2}
v_bits=${V_BITS:-2}
group_size=${GROUP_SIZE:-32}
residual_length=${RESIDUAL_LENGTH:-128}
prefill_chunk=${PREFILL_CHUNK:-512}
a_l_json=${A_L_JSON:-results/sink/calibration/llama31_both_prefix2.json}
fp16_ppl=${FP16_PPL:-results/sink/ppl/llama31_fp16.json}
out=${M4_OUT:-results/sink/m4}

ppl_modes=${PPL_MODES:-kivi_default,combined_static,dynamic_immediate,dynamic_threshold,dynamic_score_rank,dynamic_key_norm}
gsm8k_modes=${GSM8K_MODES:-kivi_default,combined_static,dynamic_immediate,dynamic_threshold,dynamic_score_rank}
gsm8k_limit=${GSM8K_LIMIT:-200}
gsm8k_new=${GSM8K_MAX_NEW_TOKENS:-256}
lb_modes=${LB_MODES:-combined_static,dynamic_immediate,dynamic_threshold,dynamic_score_rank}
lb_tasks=${LB_TASKS:-samsum,multi_news,qmsum,lcc,repobench-p}
lb_samples=${LB_MAX_SAMPLES:-50}
max_length=${MAX_LENGTH:-4096}

mkdir -p "$out/plans" "$out/runs" "$out/summaries" "$out/gsm8k" logs

common=(
    --model_name_or_path "$model"
    --device "$gpu"
    --k_bits "$k_bits" --v_bits "$v_bits"
    --group_size "$group_size" --residual_length "$residual_length"
    --a_l_json "$a_l_json"
)

run_ppl() {
    echo "[m4] PPL matrix: $ppl_modes"
    python scripts/m4_matrix.py \
        "${common[@]}" \
        --prefill_length 512 --decode_length 2048 --windows 8 \
        --fp16_json "$fp16_ppl" \
        --modes "$ppl_modes" --out_dir "$out" --resume
}

run_gsm8k() {
    echo "[m4] GSM8K long-output: $gsm8k_modes (limit=$gsm8k_limit)"
    python benchmarks/gsm8k.py \
        "${common[@]}" \
        --modes "$gsm8k_modes" \
        --limit "$gsm8k_limit" --max_new_tokens "$gsm8k_new" \
        --prefill_chunk "$prefill_chunk" \
        --out_dir "$out" --resume
}

run_longbench() {
    echo "[m4] LongBench long-output: $lb_modes on $lb_tasks"
    python scripts/m4_longbench.py \
        "${common[@]}" \
        --modes "$lb_modes" --tasks "$lb_tasks" \
        --max_samples "$lb_samples" --max_length "$max_length" \
        --prefill_chunk "$prefill_chunk" \
        --out_dir "$out" --resume
    # Score every run directory the runner printed / created.
    local suffix run
    IFS=',' read -ra mode_array <<< "$lb_modes"
    for suffix in "${mode_array[@]}"; do
        run=$(ls -td "pred/${model##*/}_m4-${suffix}_"* 2>/dev/null | head -1 || true)
        if [[ -n "$run" ]]; then
            echo "[m4] scoring $(basename "$run")"
            python eval_long_bench.py --model "$(basename "$run")"
        fi
    done
}

case "$stage" in
    ppl) run_ppl ;;
    gsm8k) run_gsm8k ;;
    longbench) run_longbench ;;
    all)
        run_ppl
        run_gsm8k
        run_longbench
        ;;
    *)
        echo "[m4] unknown stage '$stage' (ppl|gsm8k|longbench|all)" >&2
        exit 2
        ;;
esac

echo "[m4] stage '$stage' finished"
