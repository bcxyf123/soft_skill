#!/bin/bash
set -euo pipefail

source ~/anaconda3/etc/profile.d/conda.sh
conda activate lighteval-vllm

REPO_ROOT=/home/comp/csyfxu/projects/soft_skill
cd "$REPO_ROOT"

export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/$USER/triton-cache}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/recipe_runs/vllm_eval_base_random_oracle_qwen2p5_1p5b_max1024}"
PROMPT_POOL_CHECKPOINT="${PROMPT_POOL_CHECKPOINT:-$REPO_ROOT/recipe_runs/soft_prompt_pool_sft_math_qwen2p5_1p5b}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
BATCH_SIZE="${BATCH_SIZE:-8}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.8}"
TOP_K="${TOP_K:-20}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.1}"

mkdir -p "$RUN_ROOT"

run_task() {
  local task="$1"

  python recipe/soft_prompt_pool/eval_reasoning.py \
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
    --repetition_penalty "$REPETITION_PENALTY"

  python recipe/soft_prompt_pool/eval_reasoning.py \
    --task "$task" \
    --mode selector \
    --selector random \
    --backend vllm \
    --base_model_path "$BASE_MODEL_PATH" \
    --prompt_pool_checkpoint "$PROMPT_POOL_CHECKPOINT" \
    --output_dir "$RUN_ROOT/$task/selector_random" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --batch_size "$BATCH_SIZE" \
    --temperature "$TEMPERATURE" \
    --top_p "$TOP_P" \
    --top_k "$TOP_K" \
    --repetition_penalty "$REPETITION_PENALTY"

  python recipe/soft_prompt_pool/eval_reasoning.py \
    --task "$task" \
    --mode oracle \
    --backend vllm \
    --base_model_path "$BASE_MODEL_PATH" \
    --prompt_pool_checkpoint "$PROMPT_POOL_CHECKPOINT" \
    --output_dir "$RUN_ROOT/$task/oracle" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --batch_size "$BATCH_SIZE" \
    --temperature "$TEMPERATURE" \
    --top_p "$TOP_P" \
    --top_k "$TOP_K" \
    --repetition_penalty "$REPETITION_PENALTY"
}

run_task gsm8k
run_task math500
