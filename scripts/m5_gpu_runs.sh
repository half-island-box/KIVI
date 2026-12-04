#!/usr/bin/env bash
# M5 GPU validation: dual-pool correctness + PPL + LongBench long-context smoke.
#
# Every stage runs sequentially on one 24GB card.  The wrapper detaches itself
# under nohup so the run survives an ssh disconnect.
#
# Usage (from the repo root):
#   bash scripts/m5_gpu_runs.sh [GPU_ID] [MODEL] [STAGE]
#     GPU_ID  default 0 (bare index or cuda:N)
#     MODEL   default LLM-Research/Meta-Llama-3.1-8B-Instruct
#     STAGE   validate | ppl | longbench | all   (default all)
#
# Environment overrides:
#   K_BITS=2 V_BITS=2 GROUP_SIZE=32 RESIDUAL_LENGTH=128
#   A_L_JSON=results/sink/calibration/llama31_both_prefix2.json
#   FP16_PPL=results/sink/ppl/llama31_fp16.json
#   TOTAL_BUDGET=320 FORCE_PREFIX=0
#   PPL_DECODE_LENGTH=512 PPL_WINDOWS=2
#   LB_TASKS=triviaqa,qasper,trec,samsum,lcc,repobench-p,qmsum,multi_news
#   LB_MAX_SAMPLES=5 MAX_LENGTH=4096 PREFILL_CHUNK=512
#   M5_OUT=results/sink/m5
#
# Outputs:
#   results/sink/m5/validate.json
#   results/sink/m5/ppl/{matrix.json,plans/,runs/,summaries/}
#   pred/<run_name>/ + results/sink/m5/longbench_<run>.json
#   logs/m5_<stage>.log
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ "${M5_CHILD:-0}" != "1" ]]; then
    stage=${3:-all}
    mkdir -p logs
    M5_CHILD=1 nohup bash "$0" "$@" > "logs/m5_${stage}.log" 2>&1 &
    echo "[m5] detached stage=${stage} -> logs/m5_${stage}.log (pid $!)"
    echo "[m5] follow with: tail -f logs/m5_${stage}.log"
    exit 0
fi

gpu=${1:-0}
model=${2:-LLM-Research/Meta-Llama-3.1-8B-Instruct}
stage=${3:-all}

k_bits=${K_BITS:-2}
v_bits=${V_BITS:-2}
group_size=${GROUP_SIZE:-32}
residual_length=${RESIDUAL_LENGTH:-128}
a_l_json=${A_L_JSON:-results/sink/calibration/llama31_both_prefix2.json}
fp16_ppl=${FP16_PPL:-results/sink/ppl/llama31_fp16.json}
total_budget=${TOTAL_BUDGET:-320}
force_prefix=${FORCE_PREFIX:-0}
out=${M5_OUT:-results/sink/m5}
ppl_decode=${PPL_DECODE_LENGTH:-512}
ppl_windows=${PPL_WINDOWS:-2}
lb_tasks=${LB_TASKS:-triviaqa,qasper,trec,samsum,lcc,repobench-p,qmsum,multi_news}
lb_samples=${LB_MAX_SAMPLES:-5}
max_length=${MAX_LENGTH:-4096}
prefill_chunk=${PREFILL_CHUNK:-512}

mkdir -p "$out/ppl" logs

common=(
    --model_name_or_path "$model"
    --device "$gpu"
    --k_bits "$k_bits" --v_bits "$v_bits"
    --group_size "$group_size" --residual_length "$residual_length"
    --a_l_json "$a_l_json"
)

run_validate() {
    echo "[m5] synthetic correctness harness"
    python scripts/m5_validate.py \
        --device "cuda:${gpu}" \
        --json_out "$out/validate.json"
}

run_ppl() {
    echo "[m5] PPL with the dual-pool cache (combined_static row)"
    python scripts/m4_matrix.py \
        "${common[@]}" \
        --fp16_json "$fp16_ppl" \
        --prefill_length 512 --decode_length "$ppl_decode" --windows "$ppl_windows" \
        --total_budget "$total_budget" --force_prefix "$force_prefix" \
        --modes combined_static --dual_pool \
        --out_dir "$out/ppl" --resume
}

run_longbench() {
    echo "[m5] LongBench predictions with the dual-pool cache"
    python scripts/m3_longbench.py \
        "${common[@]}" \
        --method method --dual_pool \
        --run_suffix m5-dual-method \
        --tasks "$lb_tasks" --max_samples "$lb_samples" \
        --max_length "$max_length" --prefill_chunk "$prefill_chunk" \
        --resume
    run=$(ls -td "pred/"*"_m5-dual-method_"* 2>/dev/null | head -1 || true)
    if [[ -z "$run" ]]; then
        echo "[m5] no LongBench run directory found" >&2
        return 1
    fi
    python eval_long_bench.py --model "$(basename "$run")"
    if [[ -f "$run/result.json" ]]; then
        cp "$run/result.json" "$out/longbench_$(basename "$run").json"
    fi
}

case "$stage" in
    validate) run_validate ;;
    ppl) run_ppl ;;
    longbench) run_longbench ;;
    all)
        run_validate
        run_ppl
        run_longbench
        ;;
    *)
        echo "unknown stage: $stage (choose validate|ppl|longbench|all)" >&2
        exit 2
        ;;
esac

echo "[m5] stage=${stage} done"
