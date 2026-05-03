import os
import math
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from trl import GRPOTrainer
from trl.data_utils import apply_chat_template, is_conversational
from trl.trainer.utils import use_adapter

from .pool_utils import save_prompt_pool


def sample_random_adapter_ids(batch_size: int, pool_size: int, device=None, generator=None):
    if pool_size <= 0:
        raise ValueError("pool_size must be positive.")
    return torch.randint(pool_size, (batch_size,), device=device, generator=generator, dtype=torch.long)


def compute_q_phi_intrinsic_rewards(q_phi_logits, adapter_ids):
    adapter_ids = torch.as_tensor(adapter_ids, device=q_phi_logits.device, dtype=torch.long)
    if q_phi_logits.size(0) != adapter_ids.size(0):
        raise ValueError("adapter_id length must match q_phi logits batch size.")
    log_probs = torch.log_softmax(q_phi_logits, dim=-1)
    rows = torch.arange(q_phi_logits.size(0), device=q_phi_logits.device)
    pool_size = q_phi_logits.size(-1)
    log_pool_size = torch.log(torch.tensor(pool_size, device=q_phi_logits.device, dtype=log_probs.dtype))
    rewards = (log_probs[rows, adapter_ids] + log_pool_size) / log_pool_size
    return rewards.clamp_min(0.0).detach()


def compute_q_phi_loss(q_phi_logits, adapter_ids):
    adapter_ids = torch.as_tensor(adapter_ids, device=q_phi_logits.device, dtype=torch.long)
    if q_phi_logits.size(0) != adapter_ids.size(0):
        raise ValueError("adapter_id length must match q_phi logits batch size.")
    return torch.nn.functional.cross_entropy(q_phi_logits, adapter_ids)


def q_phi_intrinsic(prompts, completions, **kwargs):
    return [0.0] * len(prompts)


def diver_intrinsic(prompts, completions, **kwargs):
    return [0.0] * len(prompts)


def merci_intrinsic(prompts, completions, **kwargs):
    return [0.0] * len(prompts)


class CoinFlipNetwork(torch.nn.Module):
    def __init__(self, base_model, hidden_size: int, output_dim: int):
        super().__init__()
        self.base_model = base_model
        self.output_dim = output_dim
        self.trainable_head = torch.nn.Linear(hidden_size, output_dim)
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)

    def forward(self, input_ids, attention_mask=None):
        with torch.no_grad():
            outputs = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            last_hidden_state = outputs.hidden_states[-1]
        last_hidden_state = last_hidden_state.to(self.trainable_head.weight.dtype)
        return torch.clamp(self.trainable_head(last_hidden_state), min=-5.0, max=5.0)


def _completion_to_text(completion):
    if isinstance(completion, str):
        return completion
    return "".join(message.get("content", "") for message in completion)


def _ngram_counts(tokens, n):
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[index : index + n]) for index in range(len(tokens) - n + 1))


def _sentence_bleu(candidate_text, reference_text, max_order=4, smooth=1.0):
    candidate_tokens = candidate_text.split()
    reference_tokens = reference_text.split()
    if not candidate_tokens or not reference_tokens:
        return 0.0

    log_precision_sum = 0.0
    for n in range(1, max_order + 1):
        candidate_counts = _ngram_counts(candidate_tokens, n)
        reference_counts = _ngram_counts(reference_tokens, n)
        overlap = sum(min(count, reference_counts[ngram]) for ngram, count in candidate_counts.items())
        total = sum(candidate_counts.values())
        precision = (overlap + smooth) / (total + smooth)
        log_precision_sum += math.log(precision)

    brevity_penalty = 1.0
    if len(candidate_tokens) < len(reference_tokens):
        brevity_penalty = math.exp(1.0 - len(reference_tokens) / len(candidate_tokens))
    return float(brevity_penalty * math.exp(log_precision_sum / max_order))


def compute_diver_intrinsic_rewards(completions, num_generations: int, device=None):
    if num_generations < 2:
        raise ValueError("DIVER intrinsic reward requires at least two rollouts per prompt.")
    if len(completions) % num_generations != 0:
        raise ValueError("The rollout batch size must be divisible by num_generations.")

    completion_texts = [_completion_to_text(completion) for completion in completions]
    rewards = []
    for group_start in range(0, len(completion_texts), num_generations):
        group = completion_texts[group_start : group_start + num_generations]
        for index, completion in enumerate(group):
            pairwise_diversities = [
                1.0 - _sentence_bleu(completion, other_completion)
                for other_index, other_completion in enumerate(group)
                if other_index != index
            ]
            rewards.append(sum(pairwise_diversities) / len(pairwise_diversities))
    return torch.tensor(rewards, device=device, dtype=torch.float32)


def compute_merci_intrinsic_rewards(cfn_outputs, attention_mask, completion_ids_list):
    squared_magnitude = torch.norm(cfn_outputs, p=2, dim=-1) ** 2
    token_bonuses = squared_magnitude / cfn_outputs.size(-1)
    rewards = []
    for row_index, completion_ids in enumerate(completion_ids_list):
        completion_length = len(completion_ids)
        valid_length = int(attention_mask[row_index].sum().item())
        start_index = max(valid_length - completion_length, 0)
        completion_bonus = token_bonuses[row_index, start_index:valid_length]
        if completion_bonus.numel() == 0:
            rewards.append(token_bonuses.new_tensor(0.0))
        else:
            rewards.append(torch.sqrt(completion_bonus.mean()))
    return torch.stack(rewards).detach()


def build_grouped_rollout_adapter_ids(adapter_ids, num_generations: int, device=None):
    if len(adapter_ids) % num_generations != 0:
        raise ValueError("The rollout batch size must be divisible by num_generations.")
    output = torch.as_tensor(adapter_ids, device=device, dtype=torch.long)
    grouped = output.view(-1, num_generations)
    if not torch.all(grouped == grouped[:, :1]):
        raise ValueError("Each GRPO group must use exactly one soft-prompt adapter.")
    return output


class SoftPromptPoolGRPOTrainer(GRPOTrainer):
    def __init__(
        self,
        *args,
        adapter_names,
        model_config,
        strategy_pool,
        dataset_name=None,
        dataset_split=None,
        max_completion_length_eval=None,
        use_vllm_prompt_embeds=False,
        randomize_adapter_ids=False,
        q_phi_model=None,
        q_phi_processing_class=None,
        q_phi_optimizer=None,
        cfn_model=None,
        cfn_processing_class=None,
        intrinsic_reward_weight: float = 0.0,
        intrinsic_reward_method: str = "q_phi",
        intrinsic_reward_success_only: bool = False,
        **kwargs,
    ):
        self.pool_adapter_names = sorted(adapter_names)
        self.model_config = model_config
        self.strategy_pool = strategy_pool
        self.dataset_name = dataset_name
        self.dataset_split = dataset_split
        self.max_completion_length_eval = max_completion_length_eval
        self.use_vllm_prompt_embeds = use_vllm_prompt_embeds
        self.randomize_adapter_ids = randomize_adapter_ids
        self.q_phi_model = q_phi_model
        self.q_phi_processing_class = q_phi_processing_class
        self.q_phi_optimizer = q_phi_optimizer
        self.cfn_model = cfn_model
        self.cfn_processing_class = cfn_processing_class
        self.intrinsic_reward_weight = float(intrinsic_reward_weight)
        self.intrinsic_reward_method = intrinsic_reward_method
        self.intrinsic_reward_success_only = intrinsic_reward_success_only
        self.vllm_prompt_embed_model = None
        self.vllm_sampling_params_cls = None
        self._generation_adapter_ids = None
        self._loss_adapter_ids = None
        if kwargs["args"].beta != 0.0:
            raise ValueError("SoftPromptPoolGRPOTrainer requires beta=0.0 until per-prefix reference adapters are added.")
        if self.intrinsic_reward_weight != 0.0:
            reward_funcs = kwargs["reward_funcs"]
            if not isinstance(reward_funcs, list):
                reward_funcs = [reward_funcs]
            intrinsic_reward_func = {
                "q_phi": q_phi_intrinsic,
                "diver": diver_intrinsic,
                "merci": merci_intrinsic,
            }[self.intrinsic_reward_method]
            kwargs["reward_funcs"] = reward_funcs + [intrinsic_reward_func]

        super().__init__(*args, **kwargs)
        if self.intrinsic_reward_method not in {"q_phi", "diver", "merci"}:
            raise ValueError("intrinsic_reward_method must be 'q_phi', 'diver', or 'merci'.")
        if self.intrinsic_reward_weight != 0.0 and self.intrinsic_reward_method == "q_phi" and self.q_phi_model is None:
            raise ValueError("q_phi_model is required when intrinsic_reward_weight is nonzero.")
        if self.intrinsic_reward_weight != 0.0 and self.intrinsic_reward_method == "merci" and self.cfn_model is None:
            raise ValueError("cfn_model is required when intrinsic_reward_method is 'merci'.")
        if self.intrinsic_reward_weight != 0.0:
            self.reward_weights[-1] = self.intrinsic_reward_weight
        if self.q_phi_model is not None:
            self.q_phi_model.to(self.accelerator.device)
        if self.cfn_model is not None:
            self.cfn_model.to(self.accelerator.device)
        if self.max_completion_length_eval is None:
            self.max_completion_length_eval = self.max_completion_length

        if self.accelerator.num_processes != 1:
            raise ValueError("SoftPromptPoolGRPOTrainer currently supports single-process training only.")
        if self.use_vllm:
            raise ValueError("SoftPromptPoolGRPOTrainer does not support TRL vLLM rollouts yet.")
        if self.use_liger_kernel:
            raise ValueError("SoftPromptPoolGRPOTrainer does not support Liger loss yet.")
        if self.num_generations < 2:
            raise ValueError("SoftPromptPoolGRPOTrainer requires at least two rollouts per soft-prompt prompt.")
        generate_every = self.args.steps_per_generation * self.num_iterations
        if self.args.gradient_accumulation_steps % generate_every != 0:
            raise ValueError(
                "SoftPromptPoolGRPOTrainer requires generation and optimizer steps to align so old logprobs are not "
                "computed with the wrong adapter. Set gradient_accumulation_steps to a multiple of "
                "steps_per_generation * num_iterations."
            )

    def _ensure_q_phi_model_on_device(self):
        if self.q_phi_model is None:
            return
        q_phi_device = next(self.q_phi_model.parameters()).device
        if q_phi_device != self.accelerator.device:
            self.q_phi_model.to(self.accelerator.device)

    def _offload_q_phi_model(self):
        if self.q_phi_model is None or not torch.cuda.is_available():
            return
        self.q_phi_model.to("cpu")
        torch.cuda.empty_cache()

    def _ensure_cfn_model_on_device(self):
        if self.cfn_model is None:
            return
        cfn_device = next(self.cfn_model.parameters()).device
        if cfn_device != self.accelerator.device:
            self.cfn_model.to(self.accelerator.device)

    def _offload_cfn_model(self):
        if self.cfn_model is None or not torch.cuda.is_available():
            return
        self.cfn_model.to("cpu")
        torch.cuda.empty_cache()

    def _current_generation_adapter_ids(self, batch_size: int, device=None):
        if self._generation_adapter_ids is None:
            raise ValueError("SoftPromptPoolGRPOTrainer requires adapter_id in every prompt row.")
        adapter_ids = self._generation_adapter_ids.to(device=device)
        if adapter_ids.size(0) != batch_size:
            raise ValueError("adapter_id length must match the generation batch size.")
        return adapter_ids

    def _load_vllm_prompt_embed_runtime(self):
        from vllm import LLM, SamplingParams

        llm_kwargs = {}
        if "VLLM_GPU_MEMORY_UTILIZATION" in os.environ:
            llm_kwargs["gpu_memory_utilization"] = float(os.environ["VLLM_GPU_MEMORY_UTILIZATION"])
        if "VLLM_MAX_MODEL_LEN" in os.environ:
            llm_kwargs["max_model_len"] = int(os.environ["VLLM_MAX_MODEL_LEN"])
        if "VLLM_MAX_NUM_SEQS" in os.environ:
            llm_kwargs["max_num_seqs"] = int(os.environ["VLLM_MAX_NUM_SEQS"])
        if "VLLM_MAX_NUM_BATCHED_TOKENS" in os.environ:
            llm_kwargs["max_num_batched_tokens"] = int(os.environ["VLLM_MAX_NUM_BATCHED_TOKENS"])
        if "VLLM_TENSOR_PARALLEL_SIZE" in os.environ:
            llm_kwargs["tensor_parallel_size"] = int(os.environ["VLLM_TENSOR_PARALLEL_SIZE"])
        if os.environ.get("VLLM_ENFORCE_EAGER", "").lower() in {"1", "true", "yes"}:
            llm_kwargs["enforce_eager"] = True

        return LLM(model=self.model_config.base_model_name_or_path, enable_prompt_embeds=True, **llm_kwargs), SamplingParams

    def _ensure_vllm_prompt_embed_runtime(self):
        if self.vllm_prompt_embed_model is not None and self.vllm_sampling_params_cls is not None:
            return
        self.vllm_prompt_embed_model, self.vllm_sampling_params_cls = self._load_vllm_prompt_embed_runtime()

    def _build_vllm_sampling_params(self):
        if self.model.training:
            sampling_kwargs = {
                "n": 1,
                "max_tokens": self.max_completion_length,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "top_k": self.top_k,
            }
            if self.temperature == 0:
                sampling_kwargs["top_p"] = 1.0
        else:
            sampling_kwargs = {
                "n": 1,
                "max_tokens": self.max_completion_length_eval,
                "temperature": 0,
                "top_p": 1.0,
                "top_k": -1,
            }
        return self.vllm_sampling_params_cls(**sampling_kwargs)

    def _build_vllm_prompt_embeds(self, prompt_ids, adapter_ids):
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        embedding_layer = unwrapped_model.get_input_embeddings()
        prompt_embeds = [None] * len(prompt_ids)

        for adapter_id, adapter_name in enumerate(self.pool_adapter_names):
            indices = (adapter_ids == adapter_id).nonzero(as_tuple=True)[0].tolist()
            if not indices:
                continue
            with torch.no_grad(), use_adapter(unwrapped_model, adapter_name):
                adapter_prompt_embeddings = unwrapped_model.get_prompt(batch_size=len(indices))
                for row_offset, row_index in enumerate(indices):
                    token_ids = torch.tensor(prompt_ids[row_index], device=embedding_layer.weight.device)
                    token_embeddings = embedding_layer(token_ids).to(adapter_prompt_embeddings.dtype)
                    prompt_embeds[row_index] = {
                        "prompt_embeds": torch.cat(
                            [adapter_prompt_embeddings[row_offset], token_embeddings], dim=0
                        ).detach().cpu()
                    }

        return prompt_embeds

    def _generate_single_turn_vllm_prompt_embeds(self, prompt_ids, images, multimodal_fields):
        if images is not None or multimodal_fields:
            raise ValueError("SoftPromptPoolGRPOTrainer currently supports text-only vLLM prompt-embed rollouts.")

        self._ensure_vllm_prompt_embed_runtime()
        adapter_ids = self._current_generation_adapter_ids(len(prompt_ids), device=self.accelerator.device)
        prompt_embeds = self._build_vllm_prompt_embeds(prompt_ids, adapter_ids)
        outputs = self.vllm_prompt_embed_model.generate(
            prompt_embeds,
            sampling_params=self._build_vllm_sampling_params(),
            use_tqdm=False,
        )
        empty_completion_token_id = self.processing_class.eos_token_id
        if empty_completion_token_id is None:
            empty_completion_token_id = self.processing_class.pad_token_id
        completion_ids = []
        for output in outputs:
            token_ids = list(output.outputs[0].token_ids)
            if not token_ids:
                token_ids = [empty_completion_token_id]
            completion_ids.append(token_ids)
        return completion_ids, None

    def _generate_single_turn(self, prompt_ids, images, multimodal_fields):
        if self.use_vllm_prompt_embeds:
            return self._generate_single_turn_vllm_prompt_embeds(prompt_ids, images, multimodal_fields)
        if images is not None or multimodal_fields:
            raise ValueError("SoftPromptPoolGRPOTrainer currently supports text-only prompts.")

        adapter_ids = self._current_generation_adapter_ids(len(prompt_ids), device=self.accelerator.device)
        completion_ids = [None] * len(prompt_ids)
        logprobs = None
        unwrapped_model = self.accelerator.unwrap_model(self.model)

        for adapter_id, adapter_name in enumerate(self.pool_adapter_names):
            indices = (adapter_ids == adapter_id).nonzero(as_tuple=True)[0].tolist()
            if not indices:
                continue
            adapter_prompt_ids = [prompt_ids[index] for index in indices]
            with use_adapter(unwrapped_model, adapter_name):
                adapter_completion_ids, adapter_logprobs = super()._generate_single_turn(adapter_prompt_ids, None, {})
            if adapter_logprobs is not None:
                if logprobs is None:
                    logprobs = [None] * len(prompt_ids)
                for index, value in zip(indices, adapter_logprobs, strict=True):
                    logprobs[index] = value
            for index, value in zip(indices, adapter_completion_ids, strict=True):
                completion_ids[index] = value

        return completion_ids, logprobs

    def _generate_and_score_completions(self, inputs):
        num_generations = self.num_generations if self.model.training else self.num_generations_eval
        if self.randomize_adapter_ids:
            if len(inputs) % num_generations != 0:
                raise ValueError("The rollout batch size must be divisible by num_generations.")
            group_count = len(inputs) // num_generations
            group_adapter_ids = sample_random_adapter_ids(
                batch_size=group_count,
                pool_size=len(self.pool_adapter_names),
                device=self.accelerator.device,
            )
            adapter_ids = group_adapter_ids.repeat_interleave(num_generations)
            for example, adapter_id in zip(inputs, adapter_ids.tolist(), strict=True):
                example["adapter_id"] = adapter_id
                example["prefix_adapter"] = self.pool_adapter_names[adapter_id]
        else:
            adapter_ids = build_grouped_rollout_adapter_ids(
                [example["adapter_id"] for example in inputs],
                num_generations=num_generations,
                device=self.accelerator.device,
            )
        self._generation_adapter_ids = adapter_ids
        try:
            output = super()._generate_and_score_completions(inputs)
        finally:
            self._generation_adapter_ids = None
        output["adapter_id"] = adapter_ids.to(output["prompt_ids"].device)
        return output

    def _compute_q_phi_logits(self, inputs, prompts, completions):
        self._ensure_q_phi_model_on_device()
        if self.q_phi_processing_class is None:
            q_phi_output = self.q_phi_model(prompts=prompts, completions=completions, inputs=inputs)
            return q_phi_output.logits

        if is_conversational(inputs[0]):
            messages = [{"messages": p + c} for p, c in zip(prompts, completions, strict=True)]
            texts = [
                apply_chat_template(text, self.q_phi_processing_class, **self.chat_template_kwargs)["text"]
                for text in messages
            ]
        else:
            texts = [p + c for p, c in zip(prompts, completions, strict=True)]
        q_phi_inputs = self.q_phi_processing_class(
            text=texts,
            return_tensors="pt",
            padding=True,
            padding_side="right",
            add_special_tokens=False,
        )
        q_phi_device = next(self.q_phi_model.parameters()).device
        q_phi_inputs = {key: value.to(q_phi_device) for key, value in q_phi_inputs.items()}
        q_phi_output = self.q_phi_model(**q_phi_inputs)
        return q_phi_output.logits

    def _compute_cfn_rewards(self, prompts, completions, completion_ids_list):
        self._ensure_cfn_model_on_device()
        if self.cfn_processing_class is None:
            cfn_output = self.cfn_model(prompts=prompts, completions=completions, completion_ids=completion_ids_list)
            return cfn_output.rewards.to(self.accelerator.device)

        texts = [_completion_to_text(prompt) + _completion_to_text(completion) for prompt, completion in zip(prompts, completions, strict=True)]
        cfn_inputs = self.cfn_processing_class(
            text=texts,
            return_tensors="pt",
            padding=True,
            padding_side="right",
            add_special_tokens=False,
        )
        cfn_device = next(self.cfn_model.parameters()).device
        cfn_inputs = {key: value.to(cfn_device) for key, value in cfn_inputs.items()}
        cfn_outputs = self.cfn_model(**cfn_inputs)
        return compute_merci_intrinsic_rewards(
            cfn_outputs,
            cfn_inputs["attention_mask"],
            completion_ids_list,
        ).to(self.accelerator.device)

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        rewards_per_func = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        if self.intrinsic_reward_weight == 0.0:
            return rewards_per_func
        if not self.model.training:
            rewards_per_func[:, -1] = 0.0
            return rewards_per_func

        task_rewards = (rewards_per_func[:, :-1] * self.reward_weights[:-1].to(rewards_per_func.device)).nansum(dim=1)
        if self.intrinsic_reward_method == "diver":
            num_generations = self.num_generations if self.model.training else self.num_generations_eval
            if num_generations < 2:
                raise ValueError("DIVER intrinsic reward requires at least two rollouts per prompt.")
            intrinsic_rewards = compute_diver_intrinsic_rewards(
                completions,
                num_generations=num_generations,
                device=rewards_per_func.device,
            )
            mode = "train" if self.model.training else "eval"
            self._metrics[mode]["rewards/diver_intrinsic_raw/mean"].append(intrinsic_rewards.mean().item())
            if self.intrinsic_reward_success_only:
                intrinsic_rewards = intrinsic_rewards * (task_rewards > 0).to(intrinsic_rewards.dtype)
            rewards_per_func[:, -1] = intrinsic_rewards
            return rewards_per_func

        if self.intrinsic_reward_method == "merci":
            with torch.no_grad():
                intrinsic_rewards = self._compute_cfn_rewards(prompts, completions, completion_ids_list).to(
                    rewards_per_func.device
                )

            mode = "train" if self.model.training else "eval"
            self._metrics[mode]["rewards/merci_intrinsic_raw/mean"].append(intrinsic_rewards.mean().item())
            if self.intrinsic_reward_success_only:
                intrinsic_rewards = intrinsic_rewards * (task_rewards > 0).to(intrinsic_rewards.dtype)
            rewards_per_func[:, -1] = intrinsic_rewards.detach()
            self._offload_cfn_model()
            return rewards_per_func

        adapter_ids = torch.tensor([example["adapter_id"] for example in inputs], device=rewards_per_func.device)
        if self.q_phi_optimizer is None or not self.model.training:
            with torch.no_grad():
                q_phi_logits = self._compute_q_phi_logits(inputs, prompts, completions).to(rewards_per_func.device)
        else:
            q_phi_logits = self._compute_q_phi_logits(inputs, prompts, completions).to(rewards_per_func.device)
        intrinsic_rewards = compute_q_phi_intrinsic_rewards(q_phi_logits, adapter_ids)

        mode = "train" if self.model.training else "eval"
        if self.intrinsic_reward_success_only:
            intrinsic_rewards = intrinsic_rewards * (task_rewards > 0).to(intrinsic_rewards.dtype)

        rewards_per_func[:, -1] = intrinsic_rewards

        if self.q_phi_optimizer is not None and self.model.training:
            q_phi_loss = compute_q_phi_loss(q_phi_logits, adapter_ids)
            self.q_phi_optimizer.zero_grad()
            q_phi_loss.backward()
            self.q_phi_optimizer.step()
            self._metrics[mode]["q_phi/loss"].append(q_phi_loss.detach().item())
            predictions = q_phi_logits.detach().argmax(dim=-1)
            accuracy = (predictions == adapter_ids).float().mean()
            self._metrics[mode]["q_phi/accuracy"].append(accuracy.item())
        self._offload_q_phi_model()
        return rewards_per_func

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        self._loss_adapter_ids = inputs.pop("adapter_id")
        try:
            return super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )
        finally:
            self._loss_adapter_ids = None

    def _get_per_token_logps_and_entropies(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        compute_entropy=False,
        pixel_values=None,
        image_grid_thw=None,
        num_images=None,
        pixel_attention_mask=None,
        image_sizes=None,
        token_type_ids=None,
        mm_token_type_ids=None,
        pixel_position_ids=None,
    ):
        if self._loss_adapter_ids is None:
            return super()._get_per_token_logps_and_entropies(
                model,
                input_ids,
                attention_mask,
                logits_to_keep,
                batch_size=batch_size,
                compute_entropy=compute_entropy,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                num_images=num_images,
                pixel_attention_mask=pixel_attention_mask,
                image_sizes=image_sizes,
                token_type_ids=token_type_ids,
                mm_token_type_ids=mm_token_type_ids,
                pixel_position_ids=pixel_position_ids,
            )
        if any(value is not None for value in [pixel_values, image_grid_thw, pixel_attention_mask, image_sizes, pixel_position_ids]):
            raise ValueError("SoftPromptPoolGRPOTrainer currently supports text-only loss routing.")

        adapter_ids = self._loss_adapter_ids.to(input_ids.device)
        if adapter_ids.size(0) != input_ids.size(0):
            raise ValueError("adapter_id length must match the local loss batch size.")

        routed_logps = None
        routed_entropies = None
        unwrapped_model = self.accelerator.unwrap_model(model)
        route_batch_size = batch_size or input_ids.size(0)

        for adapter_id, adapter_name in enumerate(self.pool_adapter_names):
            indices = (adapter_ids == adapter_id).nonzero(as_tuple=True)[0]
            if indices.numel() == 0:
                continue

            kwargs = {}
            if token_type_ids is not None:
                kwargs["token_type_ids"] = token_type_ids.index_select(0, indices)
            if mm_token_type_ids is not None:
                kwargs["mm_token_type_ids"] = mm_token_type_ids.index_select(0, indices)

            with use_adapter(unwrapped_model, adapter_name):
                adapter_logps, adapter_entropies = super()._get_per_token_logps_and_entropies(
                    model,
                    input_ids.index_select(0, indices),
                    attention_mask.index_select(0, indices),
                    logits_to_keep,
                    batch_size=min(route_batch_size, indices.numel()),
                    compute_entropy=compute_entropy,
                    **kwargs,
                )

            if routed_logps is None:
                routed_logps = torch.empty(
                    input_ids.size(0),
                    adapter_logps.size(1),
                    device=adapter_logps.device,
                    dtype=adapter_logps.dtype,
                )
            routed_logps.index_copy_(0, indices.to(adapter_logps.device), adapter_logps)

            if compute_entropy:
                if routed_entropies is None:
                    routed_entropies = torch.empty(
                        input_ids.size(0),
                        adapter_entropies.size(1),
                        device=adapter_entropies.device,
                        dtype=adapter_entropies.dtype,
                    )
                routed_entropies.index_copy_(0, indices.to(adapter_entropies.device), adapter_entropies)

        return routed_logps, routed_entropies

    def save_model(self, output_dir=None, _internal_call=False):
        if output_dir is None:
            output_dir = self.args.output_dir
        manifest = {
            "base_model_name_or_path": self.model_config.base_model_name_or_path,
            "pool_size": len(self.pool_adapter_names),
            "adapter_names": self.pool_adapter_names,
            "adapter_type": "prompt_tuning",
            "training_stage": "grpo",
            "rollout_assignment": "soft_prompt_prompt_group",
            "rollouts_per_soft_prompt_prompt": self.num_generations,
            "strategy_pool": self.strategy_pool,
        }
        if self.dataset_name is not None:
            manifest["dataset_name"] = self.dataset_name
        if self.dataset_split is not None:
            manifest["dataset_split"] = self.dataset_split
        save_prompt_pool(self.model, output_dir, manifest)
        if self.q_phi_model is not None:
            self.q_phi_model.save_pretrained(os.path.join(output_dir, "q_phi"))
            if self.q_phi_processing_class is not None:
                self.q_phi_processing_class.save_pretrained(os.path.join(output_dir, "q_phi"))
        if self.cfn_model is not None:
            torch.save(self.cfn_model.trainable_head.state_dict(), os.path.join(output_dir, "cfn_head.pt"))
