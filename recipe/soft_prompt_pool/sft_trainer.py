import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from trl import SFTTrainer
from trl.trainer.utils import use_adapter

from .data import assign_dataset_adapter_ids, ensure_adapter_ids
from .peft_factory import build_prompt_tuning_config, build_prompt_tuning_configs_from_pool
from .pool_utils import (
    group_indices_by_adapter,
    initialize_prompt_pool,
    initialize_prompt_pool_from_configs,
    list_pool_adapters,
    load_prompt_pool,
    save_prompt_pool,
)


class SoftPromptPoolSFTTrainer(SFTTrainer):
    def __init__(
        self,
        model,
        args,
        train_dataset,
        processing_class,
        model_config,
        pool_config,
        strategy_pool=None,
        assignment_policy=None,
        dataset_name=None,
        dataset_split=None,
        pool_checkpoint_dir=None,
        **kwargs,
    ):
        self.model_config = model_config
        self.pool_config = pool_config
        self.strategy_pool = strategy_pool
        self.assignment_policy = assignment_policy or pool_config.selection_policy
        self.dataset_name = dataset_name
        self.dataset_split = dataset_split
        self.pool_checkpoint_dir = pool_checkpoint_dir

        if strategy_pool is None:
            peft_config = build_prompt_tuning_config(model_config)
            pooled_model = initialize_prompt_pool(
                model,
                peft_config,
                pool_size=pool_config.pool_size,
                adapter_name_prefix=pool_config.adapter_name_prefix,
            )
        else:
            peft_configs = build_prompt_tuning_configs_from_pool(model_config, strategy_pool)
            pooled_model = initialize_prompt_pool_from_configs(model, peft_configs)

        if pool_checkpoint_dir is not None:
            self.pool_manifest = load_prompt_pool(pooled_model, pool_checkpoint_dir)
        else:
            self.pool_manifest = None

        if "adapter_id" in train_dataset.column_names:
            train_dataset = ensure_adapter_ids(
                train_dataset,
                pool_size=pool_config.pool_size,
                selection_policy=self.assignment_policy,
            )
        else:
            train_dataset = assign_dataset_adapter_ids(
                train_dataset,
                pool_size=pool_config.pool_size,
                assignment_policy=self.assignment_policy,
            )

        super().__init__(
            model=pooled_model,
            args=args,
            train_dataset=train_dataset,
            processing_class=processing_class,
            **kwargs,
        )

        original_data_collator = self.data_collator

        def data_collator_with_adapter_ids(examples):
            batch = original_data_collator(examples)
            if "adapter_id" in examples[0]:
                batch["adapter_id"] = torch.tensor([example["adapter_id"] for example in examples], dtype=torch.long)
            return batch

        self.data_collator = data_collator_with_adapter_ids
        self.pool_adapter_names = list_pool_adapters(self.model, pool_config.adapter_name_prefix)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if "adapter_id" not in inputs:
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )

        adapter_ids = inputs.pop("adapter_id")
        grouped_indices = group_indices_by_adapter(adapter_ids.tolist())
        total_items = len(adapter_ids)
        total_loss = None
        partition_outputs = {}

        for adapter_id, indices in grouped_indices.items():
            index_tensor = torch.tensor(indices, device=adapter_ids.device)
            partition_inputs = {}
            for key, value in inputs.items():
                if isinstance(value, torch.Tensor):
                    partition_inputs[key] = value.index_select(0, index_tensor.to(value.device))
                else:
                    partition_inputs[key] = value

            adapter_name = f"{self.pool_config.adapter_name_prefix}_{adapter_id:03d}"
            with use_adapter(model, adapter_name):
                partition_loss, outputs = super().compute_loss(
                    model,
                    partition_inputs,
                    return_outputs=True,
                    num_items_in_batch=len(indices),
                )

            weighted_loss = partition_loss * (len(indices) / total_items)
            total_loss = weighted_loss if total_loss is None else total_loss + weighted_loss
            partition_outputs[adapter_name] = outputs

        if return_outputs:
            return total_loss, partition_outputs
        return total_loss

    def save_model(self, output_dir=None, _internal_call=False):
        if output_dir is None:
            output_dir = self.args.output_dir

        manifest = {
            "base_model_name_or_path": self.model_config.base_model_name_or_path,
            "pool_size": self.pool_config.pool_size,
            "adapter_names": self.pool_adapter_names,
            "adapter_type": "prompt_tuning",
            "training_stage": "sft",
            "assignment_policy": self.assignment_policy,
        }
        if self.strategy_pool is not None:
            manifest["strategy_pool"] = self.strategy_pool
        if self.dataset_name is not None:
            manifest["dataset_name"] = self.dataset_name
        if self.dataset_split is not None:
            manifest["dataset_split"] = self.dataset_split
        save_prompt_pool(self.model, output_dir, manifest)
        self.pool_manifest = manifest
