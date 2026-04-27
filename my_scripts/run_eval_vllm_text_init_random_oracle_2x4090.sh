#!/bin/bash
set -euo pipefail

source ~/anaconda3/etc/profile.d/conda.sh
conda activate lighteval-vllm

REPO_ROOT=/home/comp/csyfxu/projects/soft_skill
cd "$REPO_ROOT"

export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/$USER/triton-cache}"

BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
RUN_ROOT="${RUN_ROOT:-$REPO_ROOT/recipe_runs/vllm_eval_text_init_random_oracle_qwen2p5_1p5b_max1024}"
TEXT_INIT_CHECKPOINT="${TEXT_INIT_CHECKPOINT:-$RUN_ROOT/text_init_prompt_pool}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
BATCH_SIZE="${BATCH_SIZE:-8}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.8}"
TOP_K="${TOP_K:-20}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.1}"

mkdir -p "$RUN_ROOT"
export BASE_MODEL_PATH TEXT_INIT_CHECKPOINT

python - <<'PY'
import os
from pathlib import Path

from transformers import AutoModelForCausalLM

from recipe.soft_prompt_pool.config import DEFAULT_PREFIX_POOL, SoftPromptPoolModelConfig
from recipe.soft_prompt_pool.peft_factory import build_prompt_tuning_configs_from_pool
from recipe.soft_prompt_pool.pool_utils import initialize_prompt_pool_from_configs, save_prompt_pool

checkpoint_dir = Path(os.environ["TEXT_INIT_CHECKPOINT"])
if checkpoint_dir.exists() and (checkpoint_dir / "manifest.json").exists():
    print(f"Reusing text-initialized prompt pool checkpoint at {checkpoint_dir}")
    raise SystemExit(0)

base_model_path = os.environ["BASE_MODEL_PATH"]
model = AutoModelForCausalLM.from_pretrained(base_model_path)
model_config = SoftPromptPoolModelConfig(
    base_model_name_or_path=base_model_path,
    tokenizer_name_or_path=base_model_path,
    prompt_tuning_num_virtual_tokens=20,
    prompt_tuning_tokenizer_name_or_path=base_model_path,
)
peft_configs = build_prompt_tuning_configs_from_pool(model_config, DEFAULT_PREFIX_POOL)
pooled_model = initialize_prompt_pool_from_configs(model, peft_configs)
adapter_names = sorted(peft_configs.keys())
save_prompt_pool(
    pooled_model,
    checkpoint_dir,
    {
        "base_model_name_or_path": base_model_path,
        "pool_size": len(adapter_names),
        "adapter_names": adapter_names,
        "adapter_type": "prompt_tuning",
        "training_stage": "text_init",
        "selection_policy": "random",
    },
)
print(f"Created text-initialized prompt pool checkpoint at {checkpoint_dir}")
PY

run_task() {
  local task="$1"
  local gpu="$2"

  CUDA_VISIBLE_DEVICES="$gpu" python recipe/soft_prompt_pool/eval_reasoning.py \
    --task "$task" \
    --mode selector \
    --selector random \
    --backend vllm \
    --base_model_path "$BASE_MODEL_PATH" \
    --prompt_pool_checkpoint "$TEXT_INIT_CHECKPOINT" \
    --output_dir "$RUN_ROOT/$task/selector_random" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --batch_size "$BATCH_SIZE" \
    --temperature "$TEMPERATURE" \
    --top_p "$TOP_P" \
    --top_k "$TOP_K" \
    --repetition_penalty "$REPETITION_PENALTY"

  CUDA_VISIBLE_DEVICES="$gpu" python recipe/soft_prompt_pool/eval_reasoning.py \
    --task "$task" \
    --mode oracle \
    --backend vllm \
    --base_model_path "$BASE_MODEL_PATH" \
    --prompt_pool_checkpoint "$TEXT_INIT_CHECKPOINT" \
    --output_dir "$RUN_ROOT/$task/oracle" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --batch_size "$BATCH_SIZE" \
    --temperature "$TEMPERATURE" \
    --top_p "$TOP_P" \
    --top_k "$TOP_K" \
    --repetition_penalty "$REPETITION_PENALTY"
}

run_task gsm8k 0 &
run_task math500 1 &
wait
