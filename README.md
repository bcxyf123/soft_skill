# Soft Prompt Pool

This project trains and evaluates a learned pool of soft prompts for mathematical reasoning models. It extends TRL with recipe-local SFT and GRPO workflows, then compares how prompt-selection strategies affect accuracy and pass@K.

The core implementation lives in `recipe/soft_prompt_pool/`.

## Evaluation modes

The evaluator supports five prompt-selection conditions:

- `base`: evaluate the base model without a learned soft prompt.
- `single_prompt`: evaluate one selected prompt from the pool.
- `best_single`: use the best fixed prompt selected from prior evaluation.
- `selector`: choose a prompt for each problem with the learned selector.
- `oracle`: report the best outcome available across the prompt pool.

## Key behavior

- `main_sft.py` trains soft prompts with supervised fine-tuning.
- `main_grpo.py` trains one soft prompt with GRPO.
- `main_grpo_prefix_pool.py` trains and evaluates a multi-prompt pool, with optional vLLM prompt-embedding rollouts.
- `eval_reasoning.py` supports GSM8K, MATH, MATH-500, Minerva Math, AMC, AIME, GPQA, and IFEval.
- `eval_math500_passk.py` produces rollout traces, and `analyze_passk.py` derives pass@K and avg@K without regenerating outputs.

## Training

The launcher scripts use environment variables for the model and Conda environment; no machine-specific paths are required.

```bash
MODEL_NAME_OR_PATH=/path/to/model \
CONDA_ENV=your-conda-env \
bash my_scripts/run_grpo_math_main.sh
```

For multi-prompt GRPO training:

```bash
MODEL_NAME_OR_PATH=/path/to/model \
CONDA_ENV=your-conda-env \
bash my_scripts/run_grpo_math_prefix_pool_main.sh
```

The intrinsic-reward/Q-phi variant additionally requires `Q_PHI_MODEL_NAME_OR_PATH`:

```bash
MODEL_NAME_OR_PATH=/path/to/model \
Q_PHI_MODEL_NAME_OR_PATH=/path/to/q-phi-model \
CONDA_ENV=your-conda-env \
bash my_scripts/run_grpo_imax.sh
```

## Evaluation

Run a reasoning benchmark with a trained prompt-pool checkpoint:

```bash
python -m recipe.soft_prompt_pool.eval_reasoning \
  --task math500 \
  --mode selector \
  --base_model_path /path/to/base-model \
  --prompt_pool_checkpoint /path/to/prompt-pool-checkpoint \
  --output_dir outputs/math500-selector
```

Generate MATH-500 rollout traces and summarize pass@K:

```bash
python -m recipe.soft_prompt_pool.eval_math500_passk \
  --base_model_path /path/to/base-model \
  --prompt_pool_checkpoint /path/to/prompt-pool-checkpoint \
  --output_dir outputs/math500-rollouts

python -m recipe.soft_prompt_pool.analyze_passk \
  --traces_jsonl outputs/math500-rollouts/traces.jsonl \
  --output_json outputs/math500-rollouts/passk.json
```

## Outputs

Training and evaluation commands write checkpoints, JSON summaries, and rollout traces only to the output directory you provide. Experimental results are intentionally not versioned in this repository.
