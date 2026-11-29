#!/bin/bash
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO"

CONDA_ENV="${CONDA_ENV:-lighteval-vllm-cu128}"
source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/${USER}/triton-cache}"
mkdir -p "$TRITON_CACHE_DIR"

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:?Set MODEL_NAME_OR_PATH to a local model directory}"
TOKENIZER_NAME_OR_PATH="${TOKENIZER_NAME_OR_PATH:-$MODEL_NAME_OR_PATH}"
DATASET_NAME="${DATASET_NAME:-DigitalLearningGmbH/MATH-lighteval}"
DATASET_SPLIT="${DATASET_SPLIT:-train}"
EVAL_DATASET_SPLIT="${EVAL_DATASET_SPLIT:-test[:4]}"
RUN_ROOT="${RUN_ROOT:-$REPO/recipe_runs/grpo_math_prefix_rollout_pool}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUN_ROOT/prefix_rollout_pool}"

REPORT_TO="${REPORT_TO:-wandb}"
RUN_NAME="${RUN_NAME:-grpo_qwen3_4b_5e-4}"
WANDB_PROJECT="${WANDB_PROJECT:-soft_prompt_pool_grpo}"
WANDB_GROUP="${WANDB_GROUP:-grpo_base_5e-4}"
WANDB_MODE="online"

NUM_VIRTUAL_TOKENS="${NUM_VIRTUAL_TOKENS:-32}"
MAX_STEPS="${MAX_STEPS:-500}"
LEARNING_RATE="${LEARNING_RATE:-5e-4}"
BETA="${BETA:-0.0}"
LOSS_TYPE="${LOSS_TYPE:-grpo}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
NUM_GENERATIONS_EVAL="${NUM_GENERATIONS_EVAL:-1}"
PREFIXES_PER_PROMPT="${PREFIXES_PER_PROMPT:-2}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-2048}"
MAX_COMPLETION_LENGTH_EVAL="${MAX_COMPLETION_LENGTH_EVAL:-$MAX_COMPLETION_LENGTH}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-4}"
PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-4}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
LOG_COMPLETIONS="${LOG_COMPLETIONS:-false}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
EVAL_STEPS="${EVAL_STEPS:-50}"
SEED="${SEED:-0}"
USE_VLLM_PROMPT_EMBEDS="${USE_VLLM_PROMPT_EMBEDS:-true}"
INITIAL_EVAL_ONLY="${INITIAL_EVAL_ONLY:-false}"
export WANDB_PROJECT WANDB_GROUP WANDB_MODE
if [[ "$USE_VLLM_PROMPT_EMBEDS" == "true" ]]; then
  VLLM_DEFAULT_MAX_NUM_SEQS="$((PER_DEVICE_TRAIN_BATCH_SIZE * NUM_GENERATIONS))"
  export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.8}"
  export VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-2048}"
  export VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-$VLLM_DEFAULT_MAX_NUM_SEQS}"
  export VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-4096}"
fi
mkdir -p "$OUTPUT_DIR"

echo "repo=$REPO"
echo "conda_env=$CONDA_ENV"
echo "output_dir=$OUTPUT_DIR"
echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"
echo "model=$MODEL_NAME_OR_PATH dataset=$DATASET_NAME train_split=$DATASET_SPLIT eval_split=$EVAL_DATASET_SPLIT"
echo "prefix_rollout_pool=true use_vllm_prompt_embeds=$USE_VLLM_PROMPT_EMBEDS lr=$LEARNING_RATE beta=$BETA loss_type=$LOSS_TYPE prefixes_per_prompt=$PREFIXES_PER_PROMPT generations=$NUM_GENERATIONS eval_generations=$NUM_GENERATIONS_EVAL train_batch=$PER_DEVICE_TRAIN_BATCH_SIZE eval_batch=$PER_DEVICE_EVAL_BATCH_SIZE"
echo "max_completion_length=$MAX_COMPLETION_LENGTH max_completion_length_eval=$MAX_COMPLETION_LENGTH_EVAL"
echo "initial_eval_only=$INITIAL_EVAL_ONLY"
if [[ "$USE_VLLM_PROMPT_EMBEDS" == "true" ]]; then
  echo "vllm_gpu_memory_utilization=$VLLM_GPU_MEMORY_UTILIZATION max_model_len=$VLLM_MAX_MODEL_LEN max_num_seqs=$VLLM_MAX_NUM_SEQS max_num_batched_tokens=$VLLM_MAX_NUM_BATCHED_TOKENS"
fi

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
  --num-virtual-tokens "$NUM_VIRTUAL_TOKENS"
  --max-steps "$MAX_STEPS"
  --learning-rate "$LEARNING_RATE"
  --beta "$BETA"
  --loss-type "$LOSS_TYPE"
  --num-generations "$NUM_GENERATIONS"
  --num-generations-eval "$NUM_GENERATIONS_EVAL"
  --prefixes-per-prompt "$PREFIXES_PER_PROMPT"
  --max-completion-length "$MAX_COMPLETION_LENGTH"
  --max-completion-length-eval "$MAX_COMPLETION_LENGTH_EVAL"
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

if [[ "$LOG_COMPLETIONS" == "true" ]]; then
  args+=(--log-completions)
fi

if [[ "$USE_VLLM_PROMPT_EMBEDS" == "true" ]]; then
  args+=(--use-vllm-prompt-embeds)
fi

if [[ "$INITIAL_EVAL_ONLY" == "true" ]]; then
  args+=(--initial-eval-only)
fi

python -u -m recipe.soft_prompt_pool.main_grpo_prefix_pool "${args[@]}"
