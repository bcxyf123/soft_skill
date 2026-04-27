#!/bin/bash
#SBATCH --job-name=fixed_prefix_rollouts
#SBATCH --partition=short
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/home/comp/csyfxu/projects/soft_skill/recipe_runs/vllm_eval_base_random_oracle_qwen2p5_1p5b_max1024/logs/slurm_fixed_prefix_rollouts_%j.out
#SBATCH --error=/home/comp/csyfxu/projects/soft_skill/recipe_runs/vllm_eval_base_random_oracle_qwen2p5_1p5b_max1024/logs/slurm_fixed_prefix_rollouts_%j.err

set -euo pipefail

REPO=/home/comp/csyfxu/projects/soft_skill
RUN_ROOT=$REPO/recipe_runs/vllm_eval_base_random_oracle_qwen2p5_1p5b_max1024
PROMPT_POOL=$REPO/recipe_runs/soft_prompt_pool_sft_math_qwen2p5_1p5b
BASE_MODEL=Qwen/Qwen2.5-1.5B-Instruct

cd "$REPO"
mkdir -p "$RUN_ROOT/logs"

source /home/comp/csyfxu/anaconda3/etc/profile.d/conda.sh
conda activate lighteval-vllm

export TOKENIZERS_PARALLELISM=false
export VLLM_GPU_MEMORY_UTILIZATION=0.45

common_args=(
  --base_model_path "$BASE_MODEL"
  --prompt_pool_checkpoint "$PROMPT_POOL"
  --backend vllm
  --max_new_tokens 1024
  --batch_size 8
  --temperature 0.7
  --top_p 0.8
  --top_k 20
  --repetition_penalty 1.1
  --num_rollouts_per_example 8
)

echo "[$(date)] start gsm8k selector_random_fixed"
python -u recipe/soft_prompt_pool/eval_reasoning.py \
  --task gsm8k \
  --mode selector \
  --selector random_fixed \
  --output_dir "$RUN_ROOT/gsm8k/selector_random_fixed" \
  "${common_args[@]}"

echo "[$(date)] start gsm8k oracle_prefix_rollout"
python -u recipe/soft_prompt_pool/eval_reasoning.py \
  --task gsm8k \
  --mode selector \
  --selector precomputed \
  --precomputed_prompt_ids_jsonl "$RUN_ROOT/gsm8k/oracle/traces.jsonl" \
  --output_dir "$RUN_ROOT/gsm8k/oracle_prefix_rollout" \
  "${common_args[@]}"

echo "[$(date)] start math500 selector_random_fixed"
python -u recipe/soft_prompt_pool/eval_reasoning.py \
  --task math500 \
  --mode selector \
  --selector random_fixed \
  --output_dir "$RUN_ROOT/math500/selector_random_fixed" \
  "${common_args[@]}"

echo "[$(date)] start math500 oracle_prefix_rollout"
python -u recipe/soft_prompt_pool/eval_reasoning.py \
  --task math500 \
  --mode selector \
  --selector precomputed \
  --precomputed_prompt_ids_jsonl "$RUN_ROOT/math500/oracle/traces.jsonl" \
  --output_dir "$RUN_ROOT/math500/oracle_prefix_rollout" \
  "${common_args[@]}"

echo "[$(date)] finished fixed prefix rollouts"
