from argparse import Namespace

from datasets import Dataset
from peft import PromptTuningInit

from recipe.soft_prompt_pool.config import DEFAULT_PREFIX_POOL
from recipe.soft_prompt_pool.main_grpo import (
    MATH_PROMPT_SUFFIX,
    build_grpo_config,
    build_model_config,
    prepare_math_grpo_dataset,
    validate_main_grpo_args,
)
from recipe.soft_prompt_pool.peft_factory import build_prompt_tuning_config


def test_prepare_math_grpo_dataset_returns_conversational_prompt_and_solution():
    solution = "We compute 2 + 3 = " + chr(92) + "boxed{5}."
    raw_dataset = Dataset.from_dict(
        {
            "problem": ["Compute 2 + 3."],
            "solution": [solution],
        }
    )

    dataset = prepare_math_grpo_dataset(raw_dataset)

    assert dataset.column_names == ["prompt", "solution"]
    assert dataset[0]["prompt"] == [
        {
            "role": "user",
            "content": f"Compute 2 + 3.{MATH_PROMPT_SUFFIX}",
        }
    ]
    assert dataset[0]["solution"] == solution


def test_prefix_id_initializes_prompt_tuning_from_default_prefix_pool():
    args = Namespace(
        model_name_or_path="dummy-model",
        prefix_id=1,
        prompt_init="random",
        prompt_init_text=None,
        num_virtual_tokens=4,
    )

    model_config = build_model_config(args, "dummy-tokenizer")
    peft_config = build_prompt_tuning_config(model_config)

    assert model_config.prompt_tuning_init == "TEXT"
    assert model_config.prompt_tuning_init_text == DEFAULT_PREFIX_POOL[1]
    assert peft_config.prompt_tuning_init == PromptTuningInit.TEXT
    assert peft_config.prompt_tuning_init_text == DEFAULT_PREFIX_POOL[1]


def test_prefix_zero_aliases_first_default_prefix():
    args = Namespace(
        model_name_or_path="dummy-model",
        prefix_id=0,
        prompt_init="random",
        prompt_init_text=None,
        num_virtual_tokens=4,
    )

    model_config = build_model_config(args, "dummy-tokenizer")

    assert model_config.prompt_tuning_init == "TEXT"
    assert model_config.prompt_tuning_init_text == DEFAULT_PREFIX_POOL[1]


def test_build_grpo_config_enables_eval_and_wandb_when_eval_split_is_set():
    args = Namespace(
        output_dir="/tmp/soft-skill-grpo-test",
        report_to="wandb",
        run_name="test-run",
        learning_rate=1e-3,
        beta=0.01,
        max_steps=1,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=2,
        num_generations=2,
        num_generations_eval=None,
        max_completion_length=16,
        max_completion_length_eval=None,
        temperature=1.0,
        top_p=1.0,
        log_completions=True,
        logging_steps=1,
        eval_steps=1,
        eval_dataset_split="train[2:4]",
        seed=0,
    )

    config = build_grpo_config(args)

    assert config.do_eval
    assert config.report_to == ["wandb"]
    assert config.run_name == "test-run"
    assert config.eval_steps == 1
    assert config.logging_steps == 1
    assert config.per_device_eval_batch_size == 2
    assert config.beta == 0.01
    assert config.log_completions


def test_single_prefix_grpo_rejects_q_phi_intrinsic_reward():
    args = Namespace(intrinsic_reward_weight=0.1)

    try:
        validate_main_grpo_args(args)
    except ValueError as error:
        assert "main_grpo_prefix_pool" in str(error)
    else:
        raise AssertionError("Expected single-prefix GRPO to reject q_phi intrinsic reward.")
