#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
fi
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/${USER}/triton-cache}"
mkdir -p "${TRITON_CACHE_DIR}"

ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-${SCRIPT_DIR}/accelerate_soft_prompt_pool_2gpu.yaml}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-1.5B-Instruct}"
TOKENIZER_NAME="${TOKENIZER_NAME:-${MODEL_NAME}}"
DATASET_NAME="${DATASET_NAME:-DigitalLearningGmbH/MATH-lighteval}"
DATASET_SPLIT="${DATASET_SPLIT:-train}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/recipe_runs/soft_prompt_pool_sft_math_qwen2p5_1p5b}"
SUBSET_SIZE="${SUBSET_SIZE:-}"
MAX_STEPS="${MAX_STEPS:-1000}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
LEARNING_RATE="${LEARNING_RATE:-1e-3}"
NUM_VIRTUAL_TOKENS="${NUM_VIRTUAL_TOKENS:-32}"
ASSIGNMENT_POLICY="${ASSIGNMENT_POLICY:-random}"
SEED="${SEED:-0}"

ARGS=(
  --model-name-or-path "${MODEL_NAME}"
  --tokenizer-name-or-path "${TOKENIZER_NAME}"
  --dataset-name "${DATASET_NAME}"
  --dataset-split "${DATASET_SPLIT}"
  --output-dir "${OUTPUT_DIR}"
  --max-steps "${MAX_STEPS}"
  --per-device-train-batch-size "${PER_DEVICE_TRAIN_BATCH_SIZE}"
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS}"
  --learning-rate "${LEARNING_RATE}"
  --num-virtual-tokens "${NUM_VIRTUAL_TOKENS}"
  --assignment-policy "${ASSIGNMENT_POLICY}"
  --seed "${SEED}"
)

if [[ -n "${SUBSET_SIZE}" ]]; then
  ARGS+=(--subset-size "${SUBSET_SIZE}")
fi

accelerate launch \
  --config_file "${ACCELERATE_CONFIG}" \
  -m recipe.soft_prompt_pool.main_sft \
  "${ARGS[@]}"
