#!/bin/bash
#SBATCH --job-name=eval_trainlike_sp
#SBATCH --partition=long
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/home/comp/csyfxu/projects/soft_skill/recipe_runs/slurm_eval_trainlike_softprompt_%j.out
#SBATCH --error=/home/comp/csyfxu/projects/soft_skill/recipe_runs/slurm_eval_trainlike_softprompt_%j.err

set -euo pipefail

REPO_ROOT=/home/comp/csyfxu/projects/soft_skill
cd "$REPO_ROOT"

source /home/comp/csyfxu/anaconda3/etc/profile.d/conda.sh
conda activate lighteval-vllm

export TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/$USER/triton-cache}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.70}"
export VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-4096}"
export VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-128}"

BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
PROMPT_POOL_CHECKPOINT="${PROMPT_POOL_CHECKPOINT:-$REPO_ROOT/recipe_runs/grpo_math_softprompt_prompt_group_qwen2p5_1p5b_lr1e3_bs8_g4_p2_max2048_eval128_e1_300steps_gpu25_clean/output}"
RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/recipe_runs/vllm_eval_trainlike_softprompts_lr1e3_single_process}"
TASKS="${TASKS:-gsm8k math500}"
PROMPT_IDS="${PROMPT_IDS:-pool_001,pool_002}"
ROLLOUTS_PER_PROMPT="${ROLLOUTS_PER_PROMPT:-4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
BATCH_SIZE="${BATCH_SIZE:-32}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.8}"
TOP_K="${TOP_K:-20}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.1}"

mkdir -p "$RUN_ROOT"

echo "[$(date)] starting single-process training-like eval"
echo "RUN_ROOT=$RUN_ROOT"
echo "TASKS=$TASKS"
echo "PROMPT_IDS=$PROMPT_IDS"
echo "ROLLOUTS_PER_PROMPT=$ROLLOUTS_PER_PROMPT"
echo "BATCH_SIZE=$BATCH_SIZE"

python -u recipe/soft_prompt_pool/eval_trainlike.py \
  --tasks $TASKS \
  --base_model_path "$BASE_MODEL_PATH" \
  --prompt_pool_checkpoint "$PROMPT_POOL_CHECKPOINT" \
  --prompt_ids "$PROMPT_IDS" \
  --rollouts_per_prompt "$ROLLOUTS_PER_PROMPT" \
  --output_dir "$RUN_ROOT" \
  --max_new_tokens "$MAX_NEW_TOKENS" \
  --batch_size "$BATCH_SIZE" \
  --temperature "$TEMPERATURE" \
  --top_p "$TOP_P" \
  --top_k "$TOP_K" \
  --repetition_penalty "$REPETITION_PENALTY"

echo "[$(date)] finished single-process training-like eval"
