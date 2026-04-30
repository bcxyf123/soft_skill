import argparse
import os

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, set_seed
from trl import GRPOConfig, GRPOTrainer
from trl.rewards import accuracy_reward

from .config import DEFAULT_PREFIX_POOL, SoftPromptPoolModelConfig
from .peft_factory import build_prompt_tuning_config


MATH_PROMPT_SUFFIX = "\n\nLet's think step by step and output the final answer within \\boxed{}."


def build_math_prompt(problem: str):
    return [{"role": "user", "content": f"{problem.strip()}{MATH_PROMPT_SUFFIX}"}]


def prepare_math_grpo_dataset(dataset):
    dataset = dataset.filter(lambda example: bool(example["problem"]) and bool(example["solution"]))
    dataset = dataset.map(
        lambda example: {
            "prompt": build_math_prompt(example["problem"]),
            "solution": example["solution"],
        }
    )
    return dataset.select_columns(["prompt", "solution"])


def build_parser():
    parser = argparse.ArgumentParser(description="Run recipe-local MATH soft-prompt GRPO with TRL.")
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--tokenizer-name-or-path")
    parser.add_argument("--dataset-name", default="DigitalLearningGmbH/MATH-lighteval")
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--eval-dataset-split")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report-to", default="wandb")
    parser.add_argument("--run-name")
    parser.add_argument("--wandb-project", default="soft_prompt_pool_grpo")
    parser.add_argument("--wandb-group")
    parser.add_argument("--prefix-id", type=int, choices=[0, *sorted(DEFAULT_PREFIX_POOL)])
    parser.add_argument("--prompt-init", choices=["random", "text"], default="random")
    parser.add_argument("--prompt-init-text")
    parser.add_argument("--num-virtual-tokens", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument(
        "--loss-type",
        choices=["grpo", "dapo", "bnpo", "dr_grpo", "cispo", "sapo", "luspo", "vespo"],
        default="grpo",
    )
    parser.add_argument("--q-phi-model-name-or-path")
    parser.add_argument("--q-phi-tokenizer-name-or-path")
    parser.add_argument("--q-phi-learning-rate", type=float, default=0.0)
    parser.add_argument("--cfn-model-name-or-path")
    parser.add_argument("--cfn-tokenizer-name-or-path")
    parser.add_argument("--cfn-output-dim", type=int, default=128)
    parser.add_argument("--intrinsic-reward-weight", type=float, default=0.0)
    parser.add_argument("--intrinsic-reward-method", choices=["q_phi", "diver", "merci"], default="q_phi")
    parser.add_argument(
        "--intrinsic-reward-success-only",
        "--intrinsic-reward-only-on-success",
        action="store_true",
        dest="intrinsic_reward_success_only",
        help="Apply the intrinsic reward only to samples with positive task reward.",
    )
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--num-generations-eval", type=int)
    parser.add_argument("--max-completion-length", type=int, default=512)
    parser.add_argument("--max-completion-length-eval", type=int)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--log-completions", action="store_true")
    parser.add_argument("--logging-steps", type=float, default=10)
    parser.add_argument("--eval-steps", type=float, default=100)
    parser.add_argument("--save-strategy", default="no")
    parser.add_argument("--save-steps", type=float, default=500)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def build_model_config(args, tokenizer_name_or_path):
    prompt_tuning_init = args.prompt_init.upper()
    prompt_tuning_init_text = args.prompt_init_text
    if args.prefix_id is not None:
        prompt_tuning_init = "TEXT"
        prefix_id = 1 if args.prefix_id == 0 else args.prefix_id
        prompt_tuning_init_text = DEFAULT_PREFIX_POOL[prefix_id]
    elif args.prompt_init == "text" and args.prompt_init_text is None:
        raise ValueError("--prompt-init-text is required when --prompt-init text is used.")

    return SoftPromptPoolModelConfig(
        base_model_name_or_path=args.model_name_or_path,
        tokenizer_name_or_path=tokenizer_name_or_path,
        prompt_tuning_num_virtual_tokens=args.num_virtual_tokens,
        prompt_tuning_init=prompt_tuning_init,
        prompt_tuning_init_text=prompt_tuning_init_text,
        prompt_tuning_tokenizer_name_or_path=tokenizer_name_or_path,
    )


def build_grpo_config(args):
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    return GRPOConfig(
        output_dir=args.output_dir,
        report_to=args.report_to,
        run_name=args.run_name,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_generations=args.num_generations,
        num_generations_eval=args.num_generations_eval,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=args.top_p,
        beta=args.beta,
        loss_type=args.loss_type,
        log_completions=args.log_completions,
        sync_ref_model=False,
        remove_unused_columns=False,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        eval_strategy="steps" if args.eval_dataset_split is not None else "no",
        eval_steps=args.eval_steps,
        use_vllm=False,
        bf16=use_bf16,
        use_cpu=not torch.cuda.is_available(),
        seed=args.seed,
        model_init_kwargs={"dtype": "auto"},
    )


def validate_main_grpo_args(args):
    if args.intrinsic_reward_weight != 0.0:
        raise ValueError("Single-prefix GRPO does not use intrinsic reward; use main_grpo_prefix_pool instead.")


def main(argv=None):
    args = build_parser().parse_args(argv)
    validate_main_grpo_args(args)
    if args.report_to == "wandb":
        os.environ.setdefault("WANDB_PROJECT", args.wandb_project)
        if args.wandb_group is not None:
            os.environ.setdefault("WANDB_RUN_GROUP", args.wandb_group)
        if args.run_name is not None:
            os.environ.setdefault("WANDB_NAME", args.run_name)
    set_seed(args.seed)

    dataset = load_dataset(args.dataset_name, split=args.dataset_split)
    train_dataset = prepare_math_grpo_dataset(dataset)
    eval_dataset = None
    if args.eval_dataset_split is not None:
        eval_dataset = prepare_math_grpo_dataset(load_dataset(args.dataset_name, split=args.eval_dataset_split))

    tokenizer_name_or_path = args.tokenizer_name_or_path or args.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    model_config = build_model_config(args, tokenizer_name_or_path)
    prompt_tuning_config = build_prompt_tuning_config(model_config)

    trainer = GRPOTrainer(
        model=args.model_name_or_path,
        args=build_grpo_config(args),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        reward_funcs=[accuracy_reward],
        peft_config=prompt_tuning_config,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_state()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
