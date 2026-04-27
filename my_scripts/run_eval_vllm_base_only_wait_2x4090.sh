#!/bin/bash
set -euo pipefail

source ~/anaconda3/etc/profile.d/conda.sh
conda activate lighteval-vllm

REPO_ROOT=/home/comp/csyfxu/projects/soft_skill
cd "$REPO_ROOT"

export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/$USER/triton-cache}"

BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/recipe_runs/vllm_eval_base_random_oracle_qwen2p5_1p5b_max1024}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
BATCH_SIZE="${BATCH_SIZE:-8}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.8}"
TOP_K="${TOP_K:-20}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.1}"
NUM_ROLLOUTS_PER_EXAMPLE="${NUM_ROLLOUTS_PER_EXAMPLE:-8}"
GPU_MEMORY_THRESHOLD_MIB="${GPU_MEMORY_THRESHOLD_MIB:-500}"

mkdir -p "$RUN_ROOT/gsm8k/base" "$RUN_ROOT/math500/base" "$RUN_ROOT/logs"

wait_for_empty_gpus() {
  while true; do
    mapfile -t used_memory < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    if (( ${#used_memory[@]} >= 2 )) \
      && (( used_memory[0] < GPU_MEMORY_THRESHOLD_MIB )) \
      && (( used_memory[1] < GPU_MEMORY_THRESHOLD_MIB )); then
      echo "$(date -Is) GPUs 0,1 are empty enough: ${used_memory[0]} MiB, ${used_memory[1]} MiB"
      return
    fi
    echo "$(date -Is) waiting for GPUs 0,1 to be empty: ${used_memory[*]} MiB"
    sleep 300
  done
}

run_base_task() {
  local task="$1"
  local gpu="$2"

  CUDA_VISIBLE_DEVICES="$gpu" python recipe/soft_prompt_pool/eval_reasoning.py \
    --task "$task" \
    --mode base \
    --backend vllm \
    --base_model_path "$BASE_MODEL_PATH" \
    --output_dir "$RUN_ROOT/$task/base" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --batch_size "$BATCH_SIZE" \
    --temperature "$TEMPERATURE" \
    --top_p "$TOP_P" \
    --top_k "$TOP_K" \
    --repetition_penalty "$REPETITION_PENALTY" \
    --num_rollouts_per_example "$NUM_ROLLOUTS_PER_EXAMPLE"
}

wait_for_empty_gpus
run_base_task gsm8k 0 > "$RUN_ROOT/logs/gsm8k_base_rerun.log" 2>&1 &
run_base_task math500 1 > "$RUN_ROOT/logs/math500_base_rerun.log" 2>&1 &
wait
