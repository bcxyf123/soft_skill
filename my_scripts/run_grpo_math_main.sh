#!/bin/bash
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO"

CONDA_ENV="${CONDA_ENV:-lighteval-vllm-cu128}"
source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/${USER}/triton-cache}"
mkdir -p "$TRITON_CACHE_DIR"

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
TOKENIZER_NAME_OR_PATH="${TOKENIZER_NAME_OR_PATH:-$MODEL_NAME_OR_PATH}"
DATASET_NAME="${DATASET_NAME:-DigitalLearningGmbH/MATH-lighteval}"
DATASET_SPLIT="${DATASET_SPLIT:-train}"
EVAL_DATASET_SPLIT="${EVAL_DATASET_SPLIT:-test[:128]}"
RUN_ROOT="${RUN_ROOT:-$REPO/recipe_runs/grpo_math_single_prefix}"
PREFIX_ID="${PREFIX_ID:-0}"
PREFIX_PADDED=$(printf "%03d" "$PREFIX_ID")
OUTPUT_DIR="${OUTPUT_DIR:-$RUN_ROOT/prefix_${PREFIX_PADDED}}"

REPORT_TO="${REPORT_TO:-wandb}"
RUN_NAME="${RUN_NAME:-grpo_math_prefix_${PREFIX_PADDED}}"
WANDB_PROJECT="${WANDB_PROJECT:-soft_prompt_pool_grpo}"
WANDB_GROUP="${WANDB_GROUP:-grpo_math_single_prefix}"
WANDB_MODE="online"

PROMPT_INIT="${PROMPT_INIT:-random}"
PROMPT_INIT_TEXT="${PROMPT_INIT_TEXT:-}"
NUM_VIRTUAL_TOKENS="${NUM_VIRTUAL_TOKENS:-32}"
MAX_STEPS="${MAX_STEPS:-1000}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
BETA="${BETA:-0.01}"
LOSS_TYPE="${LOSS_TYPE:-grpo}"
NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-512}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
LOG_COMPLETIONS="${LOG_COMPLETIONS:-true}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
EVAL_STEPS="${EVAL_STEPS:-200}"
SEED="${SEED:-0}"

export WANDB_PROJECT WANDB_GROUP WANDB_MODE
mkdir -p "$OUTPUT_DIR"

echo "repo=$REPO"
echo "conda_env=$CONDA_ENV"
echo "output_dir=$OUTPUT_DIR"
echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"
echo "model=$MODEL_NAME_OR_PATH dataset=$DATASET_NAME train_split=$DATASET_SPLIT eval_split=$EVAL_DATASET_SPLIT"
echo "prefix_id=$PREFIX_ID lr=$LEARNING_RATE beta=$BETA loss_type=$LOSS_TYPE generations=$NUM_GENERATIONS train_batch=$PER_DEVICE_TRAIN_BATCH_SIZE eval_batch=$PER_DEVICE_EVAL_BATCH_SIZE"

args=(
  --model-name-or-path "$MODEL_NAME_OR_PATH"
  --tokenizer-name-or-path "$TOKENIZER_NAME_OR_PATH"
  --dataset-name "$DATASET_NAME"
  --dataset-split "$DATASET_SPLIT"
  --output-dir "$OUTPUT_DIR"
  --report-to "$REPORT_TO"
  --run-name "$RUN_NAME"
  --wandb-project "$WANDB_PROJECT"
  --wandb-group "$WANDB_GROUP"
  --prefix-id "$PREFIX_ID"
  --prompt-init "$PROMPT_INIT"
  --num-virtual-tokens "$NUM_VIRTUAL_TOKENS"
  --max-steps "$MAX_STEPS"
  --learning-rate "$LEARNING_RATE"
  --beta "$BETA"
  --loss-type "$LOSS_TYPE"
  --num-generations "$NUM_GENERATIONS"
  --max-completion-length "$MAX_COMPLETION_LENGTH"
  --per-device-train-batch-size "$PER_DEVICE_TRAIN_BATCH_SIZE"
  --per-device-eval-batch-size "$PER_DEVICE_EVAL_BATCH_SIZE"
  --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS"
  --temperature "$TEMPERATURE"
  --top-p "$TOP_P"
  --logging-steps "$LOGGING_STEPS"
  --eval-steps "$EVAL_STEPS"
  --seed "$SEED"
)

if [[ -n "$EVAL_DATASET_SPLIT" ]]; then
  args+=(--eval-dataset-split "$EVAL_DATASET_SPLIT")
fi

if [[ -n "$PROMPT_INIT_TEXT" ]]; then
  args+=(--prompt-init-text "$PROMPT_INIT_TEXT")
fi

if [[ "$LOG_COMPLETIONS" == "true" ]]; then
  args+=(--log-completions)
fi

python -u -m recipe.soft_prompt_pool.main_grpo "${args[@]}"
