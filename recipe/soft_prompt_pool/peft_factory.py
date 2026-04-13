from peft import PromptTuningConfig, PromptTuningInit

from .config import SoftPromptPoolModelConfig


def build_prompt_tuning_config(model_config: SoftPromptPoolModelConfig) -> PromptTuningConfig:
    prompt_tuning_kwargs = {
        "task_type": model_config.prompt_tuning_task_type,
        "num_virtual_tokens": model_config.prompt_tuning_num_virtual_tokens,
        "prompt_tuning_init": PromptTuningInit[model_config.prompt_tuning_init],
    }
    if model_config.prompt_tuning_init_text is not None:
        prompt_tuning_kwargs["prompt_tuning_init_text"] = model_config.prompt_tuning_init_text
    if model_config.prompt_tuning_tokenizer_name_or_path is not None:
        prompt_tuning_kwargs["tokenizer_name_or_path"] = model_config.prompt_tuning_tokenizer_name_or_path

    return PromptTuningConfig(**prompt_tuning_kwargs)


def build_prompt_tuning_configs_from_pool(model_config: SoftPromptPoolModelConfig, strategy_pool: dict[int, str]):
    peft_configs = {}
    tokenizer_name_or_path = model_config.prompt_tuning_tokenizer_name_or_path or model_config.tokenizer_name_or_path

    for strategy_id, strategy_text in sorted(strategy_pool.items()):
        peft_configs[f"pool_{strategy_id:03d}"] = PromptTuningConfig(
            task_type=model_config.prompt_tuning_task_type,
            num_virtual_tokens=model_config.prompt_tuning_num_virtual_tokens,
            prompt_tuning_init=PromptTuningInit.TEXT,
            prompt_tuning_init_text=strategy_text,
            tokenizer_name_or_path=tokenizer_name_or_path,
        )

    return peft_configs
