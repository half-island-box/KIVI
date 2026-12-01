#!/usr/bin/env bash
# M3 GPU orchestration: PPL main matrix, LongBench protected rows, NIAH subset.
#
# Every stage runs sequentially on one 24GB card (~20GB per model process); the
# whole sequence is detached under nohup so it survives an ssh disconnect.
#
# Usage (from the repo root):
#   bash scripts/m3_gpu_runs.sh [GPU_ID] [MODEL] [STAGE]
#     GPU_ID  default 0 (bare index or cuda:N)
#     MODEL   default LLM-Research/Meta-Llama-3.1-8B-Instruct
#     STAGE   ppl | longbench | niah | all        (default all)
#
# Environment overrides:
#   K_BITS=2 V_BITS=2 GROUP_SIZE=32 RESIDUAL_LENGTH=128
#   MAX_LENGTH=4096            LongBench prompt cap (baseline_v1 uses 4096)
#   PREFILL_CHUNK=512          chunked eager prefill for protected rows
#   A_L_JSON=results/sink/calibration/llama31_both_prefix2.json
#   FP16_PPL=results/sink/ppl/llama31_fp16.json
#   M3_OUT=results/sink/m3
#
# Outputs:
#   results/sink/m3/matrix.json + plans/ + runs/ + summaries/ppl_summary.{csv,md}
#   pred/<run_name>/{task}.jsonl + result.json
#   results/sink/m3/niah/<method>.json
#   logs/m3_<stage>.log
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ "${M3_CHILD:-0}" != "1" ]]; then
    stage=${3:-all}
    mkdir -p logs
    M3_CHILD=1 nohup bash "$0" "$@" > "logs/m3_${stage}.log" 2>&1 &
    echo "[m3] detached stage=${stage} -> logs/m3_${stage}.log (pid $!)"
    echo "[m3] follow with: tail -f logs/m3_${stage}.log"
    exit 0
fi

gpu=${1:-0}
model=${2:-LLM-Research/Meta-Llama-3.1-8B-Instruct}
stage=${3:-all}

k_bits=${K_BITS:-2}
v_bits=${V_BITS:-2}
group_size=${GROUP_SIZE:-32}
residual_length=${RESIDUAL_LENGTH:-128}
max_length=${MAX_LENGTH:-4096}
prefill_chunk=${PREFILL_CHUNK:-512}
a_l_json=${A_L_JSON:-results/sink/calibration/llama31_both_prefix2.json}
fp16_ppl=${FP16_PPL:-results/sink/ppl/llama31_fp16.json}
out=${M3_OUT:-results/sink/m3}
static_json="$out/plans/static_selection.json"

mkdir -p "$out/plans" "$out/runs" "$out/summaries" "$out/niah" logs

run_ppl() {
    echo "[m3] PPL main matrix"
    local static_args
    if [[ -f "$static_json" ]]; then
        static_args=(--static_selection_json "$static_json")
    else
        static_args=(--freeze_static_out "$static_json")
    fi
    python scripts/m3_matrix.py \
        --model_name_or_path "$model" \
        --device "$gpu" --k_bits "$k_bits" --v_bits "$v_bits" \
        --group_size "$group_size" --residual_length "$residual_length" \
        --a_l_json "$a_l_json" --fp16_json "$fp16_ppl" \
        --methods all --out_dir "$out" --resume "${static_args[@]}"
}

run_longbench_row() {
    local method=$1
    local suffix=${2:-m3-$1}
    local extra=()
    case "$method" in
        static_attention)
            if [[ ! -f "$static_json" ]]; then
                echo "[m3] static selection missing; run the PPL stage first" >&2
                return 1
            fi
            extra=(--static_selection_json "$static_json")
            ;;
        fp16|kivi_default) ;;
        *) extra=(--a_l_json "$a_l_json") ;;
    esac
    echo "[m3] LongBench $method ($suffix)"
    python scripts/m3_longbench.py \
        --model_name_or_path "$model" \
        --device "$gpu" --k_bits "$k_bits" --v_bits "$v_bits" \
        --group_size "$group_size" --residual_length "$residual_length" \
        --method "$method" --run_suffix "$suffix" \
        --max_length "$max_length" --prefill_chunk "$prefill_chunk" \
        --resume "${extra[@]}"
    local run
    run=$(ls -td "pred/${model##*/}_${suffix}_"* 2>/dev/null | head -1)
    if [[ -n "$run" ]]; then
        python eval_long_bench.py --model "$(basename "$run")"
    fi
}

run_longbench() {
    echo "[m3] LongBench protected rows"
    for method in method fixed_window budget_only_attention prefix_only uniform_attention static_attention; do
        run_longbench_row "$method"
    done
    # Chance baseline: three selection seeds, as required by the roadmap.
    for seed in 0 1 2; do
        python scripts/m3_longbench.py \
            --model_name_or_path "$model" \
            --device "$gpu" --k_bits "$k_bits" --v_bits "$v_bits" \
            --group_size "$group_size" --residual_length "$residual_length" \
            --method full_random --run_suffix "m3-full_random-s${seed}" \
            --seed "$seed" --max_length "$max_length" \
            --prefill_chunk "$prefill_chunk" --resume --a_l_json "$a_l_json"
        local run
        run=$(ls -td "pred/${model##*/}_m3-full_random-s${seed}_"* 2>/dev/null | head -1)
        if [[ -n "$run" ]]; then
            python eval_long_bench.py --model "$(basename "$run")"
        fi
    done
}

run_niah_row() {
    local method=$1
    local seed=${2:-0}
    local extra=()
    case "$method" in
        static_attention)
            extra=(--static_selection_json "$static_json")
            ;;
        fp16|kivi_default) ;;
        *) extra=(--a_l_json "$a_l_json") ;;
    esac
    local tag="$method"
    [[ "$method" == "full_random" ]] && tag="full_random-s${seed}"
    echo "[m3] NIAH $tag"
    python scripts/niah_eval.py \
        --model_name_or_path "$model" \
        --device "$gpu" --k_bits "$k_bits" --v_bits "$v_bits" \
        --group_size "$group_size" --residual_length "$residual_length" \
        --method "$method" --seed "$seed" \
        --lengths 1024,2048,4096,8192 \
        --depths 0,0.25,0.5,0.75,1 --case_seeds 0,1,2 \
        --prefill_chunk "$prefill_chunk" --resume \
        --json_out "$out/niah/${tag}.json" "${extra[@]}"
}

run_niah() {
    echo "[m3] NIAH subset"
    for method in fp16 kivi_default method fixed_window budget_only_attention prefix_only uniform_attention static_attention; do
        run_niah_row "$method"
    done
    for seed in 0 1 2; do
        run_niah_row full_random "$seed"
    done
}

case "$stage" in
    ppl) run_ppl ;;
    longbench) run_longbench ;;
    niah) run_niah ;;
    all)
        run_ppl
        run_longbench
        run_niah
        ;;
    *)
        echo "[m3] unknown stage '$stage' (ppl|longbench|niah|all)" >&2
        exit 2
        ;;
esac

echo "[m3] stage '$stage' finished"
