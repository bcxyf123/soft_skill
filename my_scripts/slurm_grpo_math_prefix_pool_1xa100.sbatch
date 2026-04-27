#!/bin/bash
#SBATCH --job-name=grpo_math_prefix
#SBATCH --partition=short
#SBATCH --array=1-8%2
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=48:00:00
#SBATCH --output=/home/comp/csyfxu/projects/soft_skill/recipe_runs/grpo_math_prefix_pool_qwen2p5_1p5b_lr1e4_beta001/logs/slurm_prefix_%A_%a.out
#SBATCH --error=/home/comp/csyfxu/projects/soft_skill/recipe_runs/grpo_math_prefix_pool_qwen2p5_1p5b_lr1e4_beta001/logs/slurm_prefix_%A_%a.err

set -euo pipefail

REPO=/home/comp/csyfxu/projects/soft_skill
cd "$REPO"

source /home/comp/csyfxu/anaconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-lighteval-vllm}"

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/${USER}/triton-cache}"
mkdir -p "$TRITON_CACHE_DIR"

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-1.5B-Instruct}"
TOKENIZER_NAME="${TOKENIZER_NAME:-$MODEL_NAME}"
DATASET_NAME="${DATASET_NAME:-DigitalLearningGmbH/MATH-lighteval}"
DATASET_SPLIT="${DATASET_SPLIT:-train}"
EVAL_DATASET_SPLIT="${EVAL_DATASET_SPLIT:-test[:128]}"
RUN_ROOT="${RUN_ROOT:-$REPO/recipe_runs/grpo_math_prefix_pool_qwen2p5_1p5b_lr1e4_beta001}"
PREFIX_ID="${SLURM_ARRAY_TASK_ID}"
PREFIX_PADDED=$(printf "%03d" "$PREFIX_ID")
OUTPUT_DIR="${OUTPUT_DIR:-$RUN_ROOT/prefix_${PREFIX_PADDED}}"

MAX_STEPS="${MAX_STEPS:-1000}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-512}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
NUM_VIRTUAL_TOKENS="${NUM_VIRTUAL_TOKENS:-32}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
EVAL_STEPS="${EVAL_STEPS:-200}"
SEED="${SEED:-0}"
WANDB_PROJECT="${WANDB_PROJECT:-soft_prompt_pool_grpo}"
WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-grpo_math_prefix_pool_qwen2p5_1p5b_lr1e4_beta001}"
WANDB_MODE="${WANDB_MODE:-online}"
RUN_NAME="${RUN_NAME:-grpo_math_prefix_lr1e4_beta001_${PREFIX_PADDED}}"
REPORT_TO="${REPORT_TO:-wandb}"
BETA="${BETA:-0.01}"
LOG_COMPLETIONS="${LOG_COMPLETIONS:-true}"

export WANDB_PROJECT WANDB_RUN_GROUP WANDB_MODE

mkdir -p "$RUN_ROOT/logs" "$OUTPUT_DIR"

echo "[$(date)] starting GRPO prefix ${PREFIX_ID}"
echo "output_dir=$OUTPUT_DIR"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "learning_rate=$LEARNING_RATE beta=$BETA eval_batch=$PER_DEVICE_EVAL_BATCH_SIZE eval_steps=$EVAL_STEPS"

python -u -m recipe.soft_prompt_pool.main_grpo \
  --model-name-or-path "$MODEL_NAME" \
  --tokenizer-name-or-path "$TOKENIZER_NAME" \
  --dataset-name "$DATASET_NAME" \
  --dataset-split "$DATASET_SPLIT" \
  --eval-dataset-split "$EVAL_DATASET_SPLIT" \
  --output-dir "$OUTPUT_DIR" \
  --report-to "$REPORT_TO" \
  --run-name "$RUN_NAME" \
  --wandb-project "$WANDB_PROJECT" \
  --wandb-group "$WANDB_RUN_GROUP" \
  --prefix-id "$PREFIX_ID" \
  --num-virtual-tokens "$NUM_VIRTUAL_TOKENS" \
  --max-steps "$MAX_STEPS" \
  --learning-rate "$LEARNING_RATE" \
  --beta "$BETA" \
  --num-generations "$NUM_GENERATIONS" \
  --max-completion-length "$MAX_COMPLETION_LENGTH" \
  --per-device-train-batch-size "$PER_DEVICE_TRAIN_BATCH_SIZE" \
  --per-device-eval-batch-size "$PER_DEVICE_EVAL_BATCH_SIZE" \
  --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS" \
  --temperature "$TEMPERATURE" \
  --top-p "$TOP_P" \
  --logging-steps "$LOGGING_STEPS" \
  --eval-steps "$EVAL_STEPS" \
  --seed "$SEED" \
  ${LOG_COMPLETIONS:+--log-completions}

echo "[$(date)] finished GRPO prefix ${PREFIX_ID}"
