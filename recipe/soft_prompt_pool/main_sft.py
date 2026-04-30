import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig

from .config import DEFAULT_PREFIX_POOL, SoftPromptPoolConfig, SoftPromptPoolModelConfig
from .data import assign_dataset_adapter_ids, prepare_math_lighteval_dataset
from .pool_utils import read_prompt_pool_manifest
from .sft_trainer import SoftPromptPoolSFTTrainer


def load_prefix_pool_json(path):
    raw_pool = json.loads(Path(path).read_text())
    if isinstance(raw_pool, list):
        return {index + 1: text for index, text in enumerate(raw_pool)}
    return {int(key): value for key, value in raw_pool.items()}


def build_parser():
    parser = argparse.ArgumentParser(description="Run recipe-local soft prompt pool SFT.")
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--tokenizer-name-or-path")
    parser.add_argument("--dataset-name", default="DigitalLearningGmbH/MATH-lighteval")
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--subset-size", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-virtual-tokens", type=int, default=32)
    parser.add_argument("--assignment-policy", default="random")
    parser.add_argument("--prefix-pool-json")
    parser.add_argument("--prompt-pool-checkpoint")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.prefix_pool_json is not None and args.prompt_pool_checkpoint is not None:
        raise ValueError("Pass only one of --prefix-pool-json or --prompt-pool-checkpoint.")

    strategy_pool = DEFAULT_PREFIX_POOL
    pool_checkpoint_manifest = None
    if args.prefix_pool_json is not None:
        strategy_pool = load_prefix_pool_json(args.prefix_pool_json)
    elif args.prompt_pool_checkpoint is not None:
        pool_checkpoint_manifest = read_prompt_pool_manifest(args.prompt_pool_checkpoint)
        strategy_pool = pool_checkpoint_manifest.get("strategy_pool")

    dataset = load_dataset(args.dataset_name, split=args.dataset_split)
    if args.subset_size is not None:
        dataset = dataset.select(range(min(args.subset_size, len(dataset))))
    dataset = prepare_math_lighteval_dataset(dataset)
    pool_size = len(pool_checkpoint_manifest["adapter_names"]) if pool_checkpoint_manifest is not None else len(strategy_pool)
    dataset = assign_dataset_adapter_ids(
        dataset,
        pool_size=pool_size,
        assignment_policy=args.assignment_policy,
        seed=args.seed,
    )

    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path)
    tokenizer_name_or_path = args.tokenizer_name_or_path or args.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path)
    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    trainer = SoftPromptPoolSFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=args.output_dir,
            report_to="none",
            use_cpu=not torch.cuda.is_available(),
            max_steps=args.max_steps,
            save_strategy="no",
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            learning_rate=args.learning_rate,
        ),
        train_dataset=dataset,
        processing_class=tokenizer,
        model_config=SoftPromptPoolModelConfig(
            base_model_name_or_path=args.model_name_or_path,
            tokenizer_name_or_path=tokenizer_name_or_path,
            prompt_tuning_num_virtual_tokens=args.num_virtual_tokens,
        ),
        pool_config=SoftPromptPoolConfig(
            pool_size=pool_size,
            adapter_name_prefix="pool",
            selection_policy=args.assignment_policy,
        ),
        strategy_pool=strategy_pool,
        assignment_policy=args.assignment_policy,
        dataset_name=args.dataset_name,
        dataset_split=args.dataset_split,
        pool_checkpoint_dir=args.prompt_pool_checkpoint,
    )
    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
