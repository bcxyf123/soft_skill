#!/bin/bash
#SBATCH --job-name=grpo_qphi_intrinsic
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=48:00:00
#SBATCH --output=/home/comp/csyfxu/projects/soft_skill/my_scripts/slurm_logs/grpo_qphi_intrinsic_%j.out
#SBATCH --error=/home/comp/csyfxu/projects/soft_skill/my_scripts/slurm_logs/grpo_qphi_intrinsic_%j.err

set -euo pipefail

REPO="${REPO:-/home/comp/csyfxu/projects/soft_skill}"
cd "$REPO"

source /home/comp/csyfxu/anaconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-lighteval-vllm}"

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/${USER}/triton-cache}"
export LD_LIBRARY_PATH="/home/comp/csyfxu/anaconda3/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "$TRITON_CACHE_DIR"

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
TOKENIZER_NAME_OR_PATH="${TOKENIZER_NAME_OR_PATH:-$MODEL_NAME_OR_PATH}"
Q_PHI_MODEL_NAME_OR_PATH="${Q_PHI_MODEL_NAME_OR_PATH:-$MODEL_NAME_OR_PATH}"
Q_PHI_TOKENIZER_NAME_OR_PATH="${Q_PHI_TOKENIZER_NAME_OR_PATH:-${Q_PHI_MODEL_NAME_OR_PATH:-$TOKENIZER_NAME_OR_PATH}}"
DATASET_NAME="${DATASET_NAME:-DigitalLearningGmbH/MATH-lighteval}"
DATASET_SPLIT="${DATASET_SPLIT:-train}"
EVAL_DATASET_SPLIT="${EVAL_DATASET_SPLIT:-test[:128]}"

RUN_ROOT="${RUN_ROOT:-$REPO/recipe_runs/grpo_qphi_intrinsic_prefix_pool_qwen2p5_1p5b}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUN_ROOT/output}"
mkdir -p "$RUN_ROOT/logs" "$OUTPUT_DIR"

REPORT_TO="${REPORT_TO:-wandb}"
RUN_NAME="${RUN_NAME:-grpo_qphi_intrinsic_p2_g4}"
WANDB_PROJECT="${WANDB_PROJECT:-soft_prompt_pool_grpo}"
WANDB_GROUP="${WANDB_GROUP:-grpo_qphi_intrinsic_prefix_pool_qwen2p5_1p5b}"
WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT WANDB_GROUP WANDB_MODE

NUM_VIRTUAL_TOKENS="${NUM_VIRTUAL_TOKENS:-32}"
MAX_STEPS="${MAX_STEPS:-300}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
BETA="${BETA:-0.0}"
Q_PHI_LEARNING_RATE="${Q_PHI_LEARNING_RATE:-1e-5}"
INTRINSIC_REWARD_WEIGHT="${INTRINSIC_REWARD_WEIGHT:-0.1}"
INTRINSIC_REWARD_SUCCESS_ONLY="${INTRINSIC_REWARD_SUCCESS_ONLY:-false}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
NUM_GENERATIONS_EVAL="${NUM_GENERATIONS_EVAL:-1}"
PREFIXES_PER_PROMPT="${PREFIXES_PER_PROMPT:-2}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-512}"
MAX_COMPLETION_LENGTH_EVAL="${MAX_COMPLETION_LENGTH_EVAL:-$MAX_COMPLETION_LENGTH}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-4}"
PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-8}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
LOG_COMPLETIONS="${LOG_COMPLETIONS:-true}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
EVAL_STEPS="${EVAL_STEPS:-100}"
SEED="${SEED:-0}"
USE_VLLM_PROMPT_EMBEDS="${USE_VLLM_PROMPT_EMBEDS:-false}"
INITIAL_EVAL_ONLY="${INITIAL_EVAL_ONLY:-false}"

if [[ -z "$Q_PHI_MODEL_NAME_OR_PATH" && "$INTRINSIC_REWARD_WEIGHT" != "0" && "$INTRINSIC_REWARD_WEIGHT" != "0.0" ]]; then
  echo "Q_PHI_MODEL_NAME_OR_PATH must point to the q_phi initialization model when intrinsic reward is enabled." >&2
  exit 2
fi

echo "[$(date)] starting q_phi intrinsic GRPO"
echo "node=${SLURMD_NODENAME:-unknown} cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"
echo "output_dir=$OUTPUT_DIR"
echo "model=$MODEL_NAME_OR_PATH q_phi=$Q_PHI_MODEL_NAME_OR_PATH"
echo "prefixes_per_prompt=$PREFIXES_PER_PROMPT num_generations=$NUM_GENERATIONS num_generations_eval=$NUM_GENERATIONS_EVAL"
echo "intrinsic_reward_weight=$INTRINSIC_REWARD_WEIGHT intrinsic_reward_success_only=$INTRINSIC_REWARD_SUCCESS_ONLY"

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

if [[ -n "$Q_PHI_MODEL_NAME_OR_PATH" ]]; then
  args+=(
    --q-phi-model-name-or-path "$Q_PHI_MODEL_NAME_OR_PATH"
    --q-phi-tokenizer-name-or-path "$Q_PHI_TOKENIZER_NAME_OR_PATH"
    --q-phi-learning-rate "$Q_PHI_LEARNING_RATE"
  )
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
