import json
import random
from pathlib import Path

from peft import PeftModel, PromptTuningConfig, get_peft_model
from safetensors.torch import load_file


def initialize_prompt_pool(model, peft_config, pool_size, adapter_name_prefix):
    if not isinstance(peft_config, PromptTuningConfig):
        raise ValueError("initialize_prompt_pool only supports PromptTuningConfig in v1")

    adapter_names = [f"{adapter_name_prefix}_{index:03d}" for index in range(pool_size)]
    pooled_model = get_peft_model(model, peft_config, adapter_name=adapter_names[0])
    for adapter_name in adapter_names[1:]:
        pooled_model.add_adapter(adapter_name, peft_config)
    return pooled_model


def initialize_prompt_pool_from_configs(model, peft_configs):
    adapter_names = sorted(peft_configs.keys())
    pooled_model = get_peft_model(model, peft_configs[adapter_names[0]], adapter_name=adapter_names[0])
    for adapter_name in adapter_names[1:]:
        pooled_model.add_adapter(adapter_name, peft_configs[adapter_name])
    return pooled_model


def list_pool_adapters(model, adapter_name_prefix):
    return sorted(name for name in model.peft_config if name.startswith(f"{adapter_name_prefix}_"))


def select_adapter_ids(batch_size, step, policy, stats):
    pool_size = stats["pool_size"]
    if policy == "round_robin":
        return [(step + index) % pool_size for index in range(batch_size)]
    if policy == "random":
        rng = random.Random(stats.get("seed", 0) + step)
        return [rng.randrange(pool_size) for _ in range(batch_size)]
    raise ValueError(f"Unsupported selection policy: {policy}")


def group_indices_by_adapter(adapter_ids):
    grouped_indices = {}
    for index, adapter_id in enumerate(adapter_ids):
        grouped_indices.setdefault(adapter_id, []).append(index)
    return grouped_indices


def save_prompt_pool(model, output_dir, manifest):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    model.save_pretrained(str(output_dir), selected_adapters=manifest["adapter_names"])


def read_prompt_pool_manifest(checkpoint_dir):
    checkpoint_dir = Path(checkpoint_dir)
    return json.loads((checkpoint_dir / "manifest.json").read_text())


def load_prompt_pool(model, checkpoint_dir):
    checkpoint_dir = Path(checkpoint_dir)
    manifest = read_prompt_pool_manifest(checkpoint_dir)
    adapter_names = manifest["adapter_names"]
    for adapter_name in adapter_names[1:]:
        model.load_adapter(str(checkpoint_dir / adapter_name), adapter_name)
    return manifest


def load_prompt_pool_for_training(model, checkpoint_dir):
    checkpoint_dir = Path(checkpoint_dir)
    manifest = read_prompt_pool_manifest(checkpoint_dir)
    adapter_names = manifest["adapter_names"]
    peft_configs = {}
    for adapter_name in adapter_names:
        peft_config = PromptTuningConfig.from_pretrained(str(checkpoint_dir / adapter_name))
        peft_config.inference_mode = False
        peft_configs[adapter_name] = peft_config

    pooled_model = get_peft_model(model, peft_configs[adapter_names[0]], adapter_name=adapter_names[0])
    for adapter_name in adapter_names[1:]:
        pooled_model.add_adapter(adapter_name, peft_configs[adapter_name])

    for adapter_name in adapter_names:
        adapter_state = load_file(str(checkpoint_dir / adapter_name / "adapter_model.safetensors"))
        prompt_embeddings = adapter_state["prompt_embeddings"]
        target_embeddings = pooled_model.prompt_encoder[adapter_name].embedding.weight
        target_embeddings.data.copy_(prompt_embeddings.to(device=target_embeddings.device, dtype=target_embeddings.dtype))
        for parameter in pooled_model.prompt_encoder[adapter_name].parameters():
            parameter.requires_grad_(True)
    return pooled_model, manifest


def load_prompt_pool_for_inference(model, checkpoint_dir):
    checkpoint_dir = Path(checkpoint_dir)
    manifest = read_prompt_pool_manifest(checkpoint_dir)
    adapter_names = manifest["adapter_names"]
    pooled_model = PeftModel.from_pretrained(
        model,
        str(checkpoint_dir / adapter_names[0]),
        adapter_name=adapter_names[0],
        is_trainable=False,
    )
    load_prompt_pool(pooled_model, checkpoint_dir)
    return pooled_model, manifest
