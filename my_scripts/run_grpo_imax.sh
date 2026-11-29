#!/bin/bash
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO"

source "${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-lighteval-vllm-cu128}"

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/${USER}/triton-cache}"
export LD_LIBRARY_PATH="${CONDA_PREFIX:+$CONDA_PREFIX/lib:}${LD_LIBRARY_PATH:-}"
mkdir -p "$TRITON_CACHE_DIR"

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:?Set MODEL_NAME_OR_PATH to a local model directory}"
TOKENIZER_NAME_OR_PATH="${TOKENIZER_NAME_OR_PATH:-$MODEL_NAME_OR_PATH}"
Q_PHI_MODEL_NAME_OR_PATH="${Q_PHI_MODEL_NAME_OR_PATH:-$MODEL_NAME_OR_PATH}"
Q_PHI_TOKENIZER_NAME_OR_PATH="${Q_PHI_TOKENIZER_NAME_OR_PATH:-${Q_PHI_MODEL_NAME_OR_PATH:-$TOKENIZER_NAME_OR_PATH}}"
DATASET_NAME="${DATASET_NAME:-DigitalLearningGmbH/MATH-lighteval}"
DATASET_SPLIT="${DATASET_SPLIT:-train}"
EVAL_DATASET_SPLIT="${EVAL_DATASET_SPLIT:-test[:128]}"

RUN_ROOT="${RUN_ROOT:-$REPO/recipe_runs/grpo_qphi_imax_qwen2p5_1p5b_0.000001}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUN_ROOT/output}"
PROMPT_POOL_CHECKPOINT="${PROMPT_POOL_CHECKPOINT:-}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
mkdir -p "$RUN_ROOT/logs" "$OUTPUT_DIR"

REPORT_TO="${REPORT_TO:-wandb}"
RUN_NAME="${RUN_NAME:-grpo_imax_qwen2p5_1p5b_0.000001}"
WANDB_PROJECT="${WANDB_PROJECT:-soft_prompt_pool_grpo}"
WANDB_GROUP="${WANDB_GROUP:-grpo_imax_qwen2p5_1p5b_0.000001}"
WANDB_MODE="online"
export WANDB_PROJECT WANDB_GROUP WANDB_MODE

NUM_VIRTUAL_TOKENS="${NUM_VIRTUAL_TOKENS:-32}"
MAX_STEPS="${MAX_STEPS:-500}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
BETA="${BETA:-0.0}"
LOSS_TYPE="${LOSS_TYPE:-grpo}"
Q_PHI_LEARNING_RATE="${Q_PHI_LEARNING_RATE:-1e-6}"
INTRINSIC_REWARD_WEIGHT="${INTRINSIC_REWARD_WEIGHT:-0.000001}"
INTRINSIC_REWARD_SUCCESS_ONLY="${INTRINSIC_REWARD_SUCCESS_ONLY:-false}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
NUM_GENERATIONS_EVAL="${NUM_GENERATIONS_EVAL:-1}"
PREFIXES_PER_PROMPT="${PREFIXES_PER_PROMPT:-2}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-2048}"
MAX_COMPLETION_LENGTH_EVAL="${MAX_COMPLETION_LENGTH_EVAL:-$MAX_COMPLETION_LENGTH}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-2}"
PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-2}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
LOG_COMPLETIONS="${LOG_COMPLETIONS:-true}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
EVAL_STEPS="${EVAL_STEPS:-50}"
SAVE_STRATEGY="${SAVE_STRATEGY:-steps}"
SAVE_STEPS="${SAVE_STEPS:-100}"
SEED="${SEED:-0}"
USE_VLLM_PROMPT_EMBEDS="${USE_VLLM_PROMPT_EMBEDS:-true}"
INITIAL_EVAL_ONLY="${INITIAL_EVAL_ONLY:-false}"
if [[ "$USE_VLLM_PROMPT_EMBEDS" == "true" ]]; then
  VLLM_DEFAULT_MAX_NUM_SEQS="$((PER_DEVICE_TRAIN_BATCH_SIZE * NUM_GENERATIONS))"
  export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.8}"
  export VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-2048}"
  export VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-$VLLM_DEFAULT_MAX_NUM_SEQS}"
  export VLLM_MAX_NUM_BATCHED_TOKENS="${VLLM_MAX_NUM_BATCHED_TOKENS:-4096}"
fi

if [[ -z "$Q_PHI_MODEL_NAME_OR_PATH" && "$INTRINSIC_REWARD_WEIGHT" != "0" && "$INTRINSIC_REWARD_WEIGHT" != "0.0" ]]; then
  echo "Q_PHI_MODEL_NAME_OR_PATH must point to the q_phi initialization model when intrinsic reward is enabled." >&2
  exit 2
fi

echo "[$(date)] starting q_phi intrinsic GRPO"
echo "host=$(hostname) cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"
echo "repo=$REPO"
echo "conda_env=${CONDA_ENV:-lighteval-vllm-cu128}"
echo "output_dir=$OUTPUT_DIR"
echo "prompt_pool_checkpoint=${PROMPT_POOL_CHECKPOINT:-unset}"
echo "resume_from_checkpoint=${RESUME_FROM_CHECKPOINT:-unset}"
echo "model=$MODEL_NAME_OR_PATH q_phi=$Q_PHI_MODEL_NAME_OR_PATH"
echo "loss_type=$LOSS_TYPE"
echo "prefixes_per_prompt=$PREFIXES_PER_PROMPT num_generations=$NUM_GENERATIONS num_generations_eval=$NUM_GENERATIONS_EVAL"
echo "intrinsic_reward_weight=$INTRINSIC_REWARD_WEIGHT intrinsic_reward_success_only=$INTRINSIC_REWARD_SUCCESS_ONLY"
echo "use_vllm_prompt_embeds=$USE_VLLM_PROMPT_EMBEDS"
if [[ "$USE_VLLM_PROMPT_EMBEDS" == "true" ]]; then
  echo "vllm_gpu_memory_utilization=$VLLM_GPU_MEMORY_UTILIZATION max_model_len=$VLLM_MAX_MODEL_LEN max_num_seqs=$VLLM_MAX_NUM_SEQS max_num_batched_tokens=$VLLM_MAX_NUM_BATCHED_TOKENS"
fi

args=(
  --model-name-or-path "$MODEL_NAME_OR_PATH"
  --tokenizer-name-or-path "$TOKENIZER_NAME_OR_PATH"
  --intrinsic-reward-weight "$INTRINSIC_REWARD_WEIGHT"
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
  --save-strategy "$SAVE_STRATEGY"
  --save-steps "$SAVE_STEPS"
  --seed "$SEED"
)

if [[ -n "$Q_PHI_MODEL_NAME_OR_PATH" ]]; then
  args+=(
    --q-phi-model-name-or-path "$Q_PHI_MODEL_NAME_OR_PATH"
    --q-phi-tokenizer-name-or-path "$Q_PHI_TOKENIZER_NAME_OR_PATH"
    --q-phi-learning-rate "$Q_PHI_LEARNING_RATE"
  )
fi

if [[ -n "$PROMPT_POOL_CHECKPOINT" ]]; then
  args+=(--prompt-pool-checkpoint "$PROMPT_POOL_CHECKPOINT")
fi

if [[ -n "$RESUME_FROM_CHECKPOINT" ]]; then
  args+=(--resume-from-checkpoint "$RESUME_FROM_CHECKPOINT")
fi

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

if [[ "$INTRINSIC_REWARD_SUCCESS_ONLY" == "true" ]]; then
  args+=(--intrinsic-reward-success-only)
fi

python -u -m recipe.soft_prompt_pool.main_grpo_prefix_pool "${args[@]}"

echo "[$(date)] finished q_phi intrinsic GRPO"
