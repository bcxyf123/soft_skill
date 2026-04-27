import os

import torch
from datasets import Dataset
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, set_seed
from trl.rewards import accuracy_reward

from .config import DEFAULT_PREFIX_POOL, SoftPromptPoolModelConfig
from .grpo_pool_trainer import SoftPromptPoolGRPOTrainer
from .main_grpo import build_grpo_config, build_parser, prepare_math_grpo_dataset
from .peft_factory import build_prompt_tuning_configs_from_pool
from .pool_utils import initialize_prompt_pool_from_configs


def select_default_prefix_pool(prefix_count: int):
    if prefix_count < 1 or prefix_count > len(DEFAULT_PREFIX_POOL):
        raise ValueError(f"--prefixes-per-prompt must be between 1 and {len(DEFAULT_PREFIX_POOL)}.")
    return dict(list(DEFAULT_PREFIX_POOL.items())[:prefix_count])


def expand_dataset_with_prefixes(dataset, adapter_names):
    rows = []
    for example in dataset:
        for adapter_id, adapter_name in enumerate(adapter_names):
            row = dict(example)
            row["adapter_id"] = adapter_id
            row["prefix_adapter"] = adapter_name
            rows.append(row)
    return Dataset.from_list(rows)


def configure_sequence_classifier_padding(tokenizer, model):
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id


def freeze_q_phi_backbone(model):
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("score."))


def main(argv=None):
    parser = build_parser()
    parser.description = "Run recipe-local MATH GRPO with one soft-prompt prefix per rollout."
    parser.add_argument("--use-vllm-prompt-embeds", action="store_true")
    parser.add_argument("--initial-eval-only", action="store_true")
    parser.add_argument("--prefixes-per-prompt", type=int, default=2)
    args = parser.parse_args(argv)
    if args.prefix_id is not None:
        raise ValueError("Prefix-pool GRPO uses all prefixes; do not pass --prefix-id.")
    if args.beta != 0.0:
        raise ValueError("Prefix-pool GRPO requires --beta 0.0 until per-prefix reference adapters are added.")
    if args.intrinsic_reward_weight != 0.0 and args.q_phi_model_name_or_path is None:
        raise ValueError("--q-phi-model-name-or-path is required when --intrinsic-reward-weight is nonzero.")

    if args.report_to == "wandb":
        os.environ.setdefault("WANDB_PROJECT", args.wandb_project)
        if args.wandb_group is not None:
            os.environ.setdefault("WANDB_RUN_GROUP", args.wandb_group)
        if args.run_name is not None:
            os.environ.setdefault("WANDB_NAME", args.run_name)
    set_seed(args.seed)
    active_prefix_pool = select_default_prefix_pool(args.prefixes_per_prompt)

    dataset = load_dataset(args.dataset_name, split=args.dataset_split)
    adapter_names = [f"pool_{index:03d}" for index in range(1, len(active_prefix_pool) + 1)]
    train_dataset = expand_dataset_with_prefixes(prepare_math_grpo_dataset(dataset), adapter_names)
    eval_dataset = None
    if args.eval_dataset_split is not None:
        eval_dataset = expand_dataset_with_prefixes(
            prepare_math_grpo_dataset(load_dataset(args.dataset_name, split=args.eval_dataset_split)),
            adapter_names,
        )

    tokenizer_name_or_path = args.tokenizer_name_or_path or args.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    model_config = SoftPromptPoolModelConfig(
        base_model_name_or_path=args.model_name_or_path,
        tokenizer_name_or_path=tokenizer_name_or_path,
        prompt_tuning_num_virtual_tokens=args.num_virtual_tokens,
        prompt_tuning_tokenizer_name_or_path=tokenizer_name_or_path,
    )
    peft_configs = build_prompt_tuning_configs_from_pool(model_config, active_prefix_pool)
    base_model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, torch_dtype="auto")
    pooled_model = initialize_prompt_pool_from_configs(base_model, peft_configs)
    q_phi_model = None
    q_phi_tokenizer = None
    q_phi_optimizer = None
    if args.q_phi_model_name_or_path is not None:
        q_phi_tokenizer_name = args.q_phi_tokenizer_name_or_path or args.q_phi_model_name_or_path
        q_phi_tokenizer = AutoTokenizer.from_pretrained(q_phi_tokenizer_name)
        q_phi_model = AutoModelForSequenceClassification.from_pretrained(
            args.q_phi_model_name_or_path,
            num_labels=len(active_prefix_pool),
        )
        configure_sequence_classifier_padding(q_phi_tokenizer, q_phi_model)
        if args.q_phi_learning_rate > 0.0:
            freeze_q_phi_backbone(q_phi_model)
            q_phi_model.train()
            q_phi_optimizer = torch.optim.AdamW(
                [parameter for parameter in q_phi_model.parameters() if parameter.requires_grad],
                lr=args.q_phi_learning_rate,
            )
        else:
            q_phi_model.eval()
            for parameter in q_phi_model.parameters():
                parameter.requires_grad_(False)

    trainer = SoftPromptPoolGRPOTrainer(
        model=pooled_model,
        args=build_grpo_config(args),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        reward_funcs=[accuracy_reward],
        adapter_names=sorted(peft_configs),
        model_config=model_config,
        strategy_pool=active_prefix_pool,
        dataset_name=args.dataset_name,
        dataset_split=args.dataset_split,
        max_completion_length_eval=args.max_completion_length_eval,
        use_vllm_prompt_embeds=args.use_vllm_prompt_embeds,
        randomize_adapter_ids=False,
        q_phi_model=q_phi_model,
        q_phi_processing_class=q_phi_tokenizer,
        q_phi_optimizer=q_phi_optimizer,
        intrinsic_reward_weight=args.intrinsic_reward_weight,
        intrinsic_reward_success_only=args.intrinsic_reward_success_only,
    )
    if eval_dataset is not None:
        trainer.evaluate()
    if args.initial_eval_only:
        return
    trainer.train()
    trainer.save_state()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
