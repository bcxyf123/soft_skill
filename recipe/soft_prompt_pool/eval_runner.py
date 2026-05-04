import importlib.util
import json
import os
import random
import shutil
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl.trainer.utils import use_adapter

# Previous suffixes:
# MATH_INSTRUCTION_FOLLOWING = (
#     "Take a deep breath and work on this problem step-by-step and output the final answer within \\boxed{}."
# )
# GSM8K_INSTRUCTION_FOLLOWING = (
#     "Take a deep breath and work on this problem step-by-step. "
#     "End your response with the final answer after ####, for example: #### 42."
# )
# INSTRUCTION_FOLLOWING = "Let's think step by step and output the final answer within \\boxed{}."
GSM8K_INSTRUCTION_FOLLOWING = "Let's think step by step and output the final answer after ###."
MATH_INSTRUCTION_FOLLOWING = "Let's think step by step and output the final answer within \\boxed{}."


def _load_local_module(filename, module_name):
    module_path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_eval_metrics = _load_local_module("eval_metrics.py", "recipe.soft_prompt_pool.eval_metrics")
_pool_utils = _load_local_module("pool_utils.py", "recipe.soft_prompt_pool.pool_utils")

aggregate_results = _eval_metrics.aggregate_results
score_example = _eval_metrics.score_example
load_prompt_pool_for_inference = _pool_utils.load_prompt_pool_for_inference
read_prompt_pool_manifest = _pool_utils.read_prompt_pool_manifest


class SoftPromptPoolEvalRunner:
    SUPPORTED_MODES = {"base", "single_prompt", "best_single", "selector", "oracle"}
    SUPPORTED_STAGES = {"base", "sft", "grpo"}
    SUPPORTED_BACKENDS = {"hf", "vllm"}

    def __init__(
        self,
        base_model_path,
        prompt_pool_checkpoint_path=None,
        stage="base",
        backend="hf",
        max_new_tokens=64,
        batch_size=8,
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        repetition_penalty=1.0,
        num_rollouts_per_example=8,
        seed=0,
        show_progress=False,
        prompt_embedding_device="cpu",
        vllm_rollout_chunk_size=None,
    ):
        if stage not in self.SUPPORTED_STAGES:
            raise ValueError(f"Unsupported checkpoint stage: {stage}")
        if backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported evaluation backend: {backend}")

        self.base_model_path = base_model_path
        self.prompt_pool_checkpoint_path = prompt_pool_checkpoint_path
        self.stage = stage
        self.backend = backend
        self.max_new_tokens = max_new_tokens
        self.batch_size = batch_size
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.repetition_penalty = repetition_penalty
        self.num_rollouts_per_example = num_rollouts_per_example
        self.seed = seed
        self.show_progress = show_progress
        self.prompt_embedding_device = prompt_embedding_device
        self.vllm_rollout_chunk_size = vllm_rollout_chunk_size

        self.prompt_ids = []
        self.model = None
        self.tokenizer = None
        self.pool_manifest = None
        self.vllm_model = None
        self.vllm_sampling_params_cls = None
        self.vllm_tokenizer_path = None
        self.hf_device = None
        if prompt_embedding_device == "auto":
            prompt_embedding_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedding_device = torch.device(prompt_embedding_device)
        self.prompt_embedding_table = None
        self.prompt_embedding_by_adapter = None
        self._random = random.Random(self.seed)

    def _progress(self, iterable, *, total=None, desc=None):
        if not self.show_progress:
            return iterable
        return tqdm(iterable, total=total, desc=desc)

    def _progress_bar(self, *, total=None, desc=None):
        if not self.show_progress:
            return nullcontext()
        return tqdm(total=total, desc=desc)

    def _uses_real_prompt_runner(self):
        return getattr(self._run_prompt_on_examples, "__func__", None) is SoftPromptPoolEvalRunner._run_prompt_on_examples

    def _uses_real_selector(self):
        return getattr(self._select_prompt_id, "__func__", None) is SoftPromptPoolEvalRunner._select_prompt_id

    def _load_tokenizer(self):
        tokenizer = AutoTokenizer.from_pretrained(self.base_model_path, extra_special_tokens={})
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        return tokenizer

    def _load_model(self):
        base_model = AutoModelForCausalLM.from_pretrained(self.base_model_path)
        if self.prompt_pool_checkpoint_path is None:
            return base_model, None, []

        model, pool_manifest = load_prompt_pool_for_inference(base_model, self.prompt_pool_checkpoint_path)
        return model, pool_manifest, list(pool_manifest["adapter_names"])

    def _ensure_runtime_loaded(self):
        if self.backend == "hf":
            self._ensure_hf_runtime_loaded()
            return

        if self.tokenizer is None:
            self.tokenizer = self._load_tokenizer()

    def _ensure_hf_runtime_loaded(self):
        if self.model is not None and self.tokenizer is not None:
            return

        self.tokenizer = self._load_tokenizer()
        self.model, self.pool_manifest, self.prompt_ids = self._load_model()
        if self.backend == "hf":
            if self.hf_device is None:
                self.hf_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            target_device = self.hf_device
        else:
            target_device = self.embedding_device
        self.model.to(target_device)
        self.model.eval()

    def _load_vllm_runtime(self):
        from vllm import LLM, SamplingParams

        llm_kwargs = {}
        tokenizer_path = self._prepare_vllm_tokenizer_path()
        if tokenizer_path is not None:
            llm_kwargs["tokenizer"] = tokenizer_path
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

        return (
            LLM(model=self.base_model_path, enable_prompt_embeds=True, **llm_kwargs),
            SamplingParams,
        )

    def _prepare_vllm_tokenizer_path(self):
        tokenizer_config_path = Path(self.base_model_path) / "tokenizer_config.json"
        if not tokenizer_config_path.exists():
            return None

        with open(tokenizer_config_path, encoding="utf-8") as f:
            tokenizer_config = json.load(f)
        if not isinstance(tokenizer_config.get("extra_special_tokens"), list):
            return None
        if self.vllm_tokenizer_path is not None:
            return self.vllm_tokenizer_path

        tokenizer_dir = Path(tempfile.mkdtemp(prefix="soft_skill_vllm_tokenizer_"))
        for pattern in ("tokenizer*", "special_tokens_map.json", "vocab.json", "merges.txt", "chat_template*"):
            for src_path in Path(self.base_model_path).glob(pattern):
                if src_path.is_file():
                    shutil.copy2(src_path, tokenizer_dir / src_path.name)

        tokenizer_config["extra_special_tokens"] = {}
        with open(tokenizer_dir / "tokenizer_config.json", "w", encoding="utf-8") as f:
            json.dump(tokenizer_config, f, indent=2, ensure_ascii=False)
            f.write("\n")
        self.vllm_tokenizer_path = str(tokenizer_dir)
        return self.vllm_tokenizer_path

    def _ensure_vllm_runtime_loaded(self):
        if self.vllm_model is not None and self.vllm_sampling_params_cls is not None:
            return

        self.vllm_model, self.vllm_sampling_params_cls = self._load_vllm_runtime()

    def _load_base_embedding_weight(self):
        model_dir = Path(self.base_model_path)
        weight_names = [
            "model.embed_tokens.weight",
            "transformer.wte.weight",
            "gpt_neox.embed_in.weight",
            "embeddings.word_embeddings.weight",
        ]
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text())["weight_map"]
            for weight_name in weight_names:
                if weight_name in weight_map:
                    shard_path = model_dir / weight_map[weight_name]
                    with safe_open(shard_path, framework="pt", device="cpu") as shard:
                        return shard.get_tensor(weight_name)

        for shard_path in sorted(model_dir.glob("*.safetensors")):
            with safe_open(shard_path, framework="pt", device="cpu") as shard:
                shard_keys = set(shard.keys())
                for weight_name in weight_names:
                    if weight_name in shard_keys:
                        return shard.get_tensor(weight_name)

        raise ValueError(f"Could not find a supported embedding weight in {model_dir}.")

    def _ensure_prompt_embed_runtime_loaded(self):
        if self.prompt_embedding_table is not None and self.prompt_embedding_by_adapter is not None:
            return
        if self.prompt_pool_checkpoint_path is None:
            raise ValueError("Prompt embedding runtime requires a prompt pool checkpoint.")

        self._ensure_runtime_loaded()
        self.pool_manifest = read_prompt_pool_manifest(self.prompt_pool_checkpoint_path)
        self.prompt_ids = list(self.pool_manifest["adapter_names"])
        self.prompt_embedding_table = self._load_base_embedding_weight().to(self.embedding_device)
        self.prompt_embedding_by_adapter = {}
        checkpoint_dir = Path(self.prompt_pool_checkpoint_path)
        for adapter_name in self.prompt_ids:
            adapter_state = load_file(str(checkpoint_dir / adapter_name / "adapter_model.safetensors"))
            self.prompt_embedding_by_adapter[adapter_name] = adapter_state["prompt_embeddings"].to(
                device=self.embedding_device,
                dtype=self.prompt_embedding_table.dtype,
            )

    def _require_runtime_for_prompt_eval(self):
        if not self._uses_real_prompt_runner():
            return

        self._ensure_runtime_loaded()
        if self.backend == "vllm":
            self._ensure_prompt_embed_runtime_loaded()
            self._ensure_vllm_runtime_loaded()

    def _require_runtime_for_selector_eval(self):
        if not (self._uses_real_prompt_runner() or self._uses_real_selector()):
            return

        self._ensure_runtime_loaded()
        if self.backend == "vllm":
            self._ensure_prompt_embed_runtime_loaded()
            self._ensure_vllm_runtime_loaded()

    def _infer_task_name(self, example):
        if "task_name" in example:
            return example["task_name"]

        example_id = example.get("example_id", "")
        if "-" in example_id:
            return example_id.split("-", 1)[0]
        return "gsm8k"

    def _build_user_prompt(self, example):
        question = example["question"].strip()
        task_name = self._infer_task_name(example)
        if task_name in {"amc", "gpqa", "ifeval"}:
            return question
        if task_name == "gsm8k":
            instruction = GSM8K_INSTRUCTION_FOLLOWING
        else:
            instruction = MATH_INSTRUCTION_FOLLOWING
        return f"{question} {instruction}"

    def _build_model_input(self, example):
        question = self._build_user_prompt(example)
        if (
            self.tokenizer is None
            or not hasattr(self.tokenizer, "apply_chat_template")
            or getattr(self.tokenizer, "chat_template", None) is None
        ):
            return question

        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def _prepare_generation_inputs(self, examples):
        prompt_texts = [self._build_model_input(example) for example in examples]
        inputs = self.tokenizer(prompt_texts, padding=True, return_tensors="pt")
        inputs.pop("token_type_ids", None)
        inputs = {key: value.to(self.hf_device) for key, value in inputs.items()}
        prompt_length = inputs["input_ids"].shape[1]
        return prompt_texts, inputs, prompt_length

    def _build_prompt_texts(self, examples):
        return [self._build_model_input(example) for example in examples]

    def _build_hf_generation_kwargs(self):
        generation_kwargs = {"max_new_tokens": self.max_new_tokens, "do_sample": self.temperature > 0}
        if self.tokenizer is not None:
            generation_kwargs["pad_token_id"] = self.tokenizer.pad_token_id
        if generation_kwargs["do_sample"]:
            generation_kwargs["temperature"] = self.temperature
            generation_kwargs["top_p"] = self.top_p
            if self.top_k >= 0:
                generation_kwargs["top_k"] = self.top_k
        if self.repetition_penalty != 1.0:
            generation_kwargs["repetition_penalty"] = self.repetition_penalty
        return generation_kwargs

    def _build_vllm_sampling_params(self, n=1):
        if self.temperature == 0:
            n = 1
        sampling_kwargs = {
            "max_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
            "n": n,
        }
        if self.temperature == 0:
            sampling_kwargs["top_p"] = 1.0
        return self.vllm_sampling_params_cls(**sampling_kwargs)

    def _adapter_context(self, adapter_name):
        if self.prompt_pool_checkpoint_path is None:
            return nullcontext()
        return use_adapter(self.model, adapter_name)

    def _build_vllm_prompt_embeds(self, examples, adapter_name):
        prompt_texts = self._build_prompt_texts(examples)
        inputs = self.tokenizer(prompt_texts, padding=True, return_tensors="pt")
        inputs.pop("token_type_ids", None)
        attention_mask = inputs["attention_mask"]
        input_ids = inputs["input_ids"].to(self.embedding_device)
        if self.prompt_embedding_table is not None:
            token_embeddings = self.prompt_embedding_table[input_ids]
            prompt_embeddings = self.prompt_embedding_by_adapter[adapter_name].expand(len(examples), -1, -1)
        else:
            embedding_layer = self.model.get_input_embeddings()
            with torch.no_grad(), self._adapter_context(adapter_name):
                token_embeddings = embedding_layer(input_ids)
                prompt_embeddings = self.model.get_prompt(batch_size=len(examples)).to(token_embeddings.dtype)

        prompt_embed_batches = []
        for row_index in range(len(examples)):
            token_count = int(attention_mask[row_index].sum().item())
            token_embed_slice = token_embeddings[row_index, -token_count:]
            prompt_embed_batches.append(
                {
                    "prompt_embeds": torch.cat([prompt_embeddings[row_index], token_embed_slice], dim=0),
                }
            )
        return prompt_texts, prompt_embed_batches

    def _build_vllm_prompt_embeds_for_adapters(self, examples, adapter_names):
        prompt_texts = self._build_prompt_texts(examples)
        inputs = self.tokenizer(prompt_texts, padding=True, return_tensors="pt")
        inputs.pop("token_type_ids", None)
        attention_mask = inputs["attention_mask"]
        input_ids = inputs["input_ids"].to(self.embedding_device)
        if self.prompt_embedding_table is not None:
            token_embeddings = self.prompt_embedding_table[input_ids]
        else:
            embedding_layer = self.model.get_input_embeddings()
            with torch.no_grad():
                token_embeddings = embedding_layer(input_ids)

        prompt_text_batches = []
        prompt_embed_batches = []
        prompt_example_indices = []
        prompt_adapter_names = []
        for adapter_name in adapter_names:
            if self.prompt_embedding_by_adapter is not None:
                prompt_embeddings = self.prompt_embedding_by_adapter[adapter_name].expand(len(examples), -1, -1)
            else:
                with torch.no_grad(), self._adapter_context(adapter_name):
                    prompt_embeddings = self.model.get_prompt(batch_size=len(examples)).to(token_embeddings.dtype)

            for row_index, prompt_text in enumerate(prompt_texts):
                token_count = int(attention_mask[row_index].sum().item())
                token_embed_slice = token_embeddings[row_index, -token_count:]
                prompt_text_batches.append(prompt_text)
                prompt_embed_batches.append(
                    {
                        "prompt_embeds": torch.cat([prompt_embeddings[row_index], token_embed_slice], dim=0),
                    }
                )
                prompt_example_indices.append(row_index)
                prompt_adapter_names.append(adapter_name)

        return prompt_text_batches, prompt_embed_batches, prompt_example_indices, prompt_adapter_names

    def _generate_batch_hf(self, examples, adapter_name=None):
        self._ensure_hf_runtime_loaded()
        prompt_texts, inputs, prompt_length = self._prepare_generation_inputs(examples)

        with torch.no_grad(), self._adapter_context(adapter_name):
            outputs = self.model.generate(**inputs, **self._build_hf_generation_kwargs())

        batch_outputs = []
        for row_index, prompt_text in enumerate(prompt_texts):
            generated_tokens = outputs[row_index][prompt_length:]
            prediction_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
            batch_outputs.append((prompt_text, prediction_text, int(generated_tokens.shape[0])))
        return batch_outputs

    def _generate_batch_vllm(self, examples, adapter_name=None):
        self._ensure_runtime_loaded()
        self._ensure_vllm_runtime_loaded()
        sampling_params = self._build_vllm_sampling_params()
        if adapter_name is None:
            prompt_texts = self._build_prompt_texts(examples)
            outputs = self.vllm_model.generate(prompt_texts, sampling_params=sampling_params, use_tqdm=False)
        else:
            self._ensure_hf_runtime_loaded()
            prompt_texts, prompt_embeds = self._build_vllm_prompt_embeds(examples, adapter_name)
            outputs = self.vllm_model.generate(prompt_embeds, sampling_params=sampling_params, use_tqdm=False)

        batch_outputs = []
        for prompt_text, output in zip(prompt_texts, outputs):
            generated_output = output.outputs[0]
            batch_outputs.append((prompt_text, generated_output.text.strip(), len(generated_output.token_ids)))
        return batch_outputs

    def _generate_batch_vllm_rollouts(self, examples, adapter_name=None, num_rollouts=1):
        self._ensure_runtime_loaded()
        self._ensure_vllm_runtime_loaded()
        sampling_params = self._build_vllm_sampling_params(n=num_rollouts)
        if adapter_name is None:
            prompt_texts = self._build_prompt_texts(examples)
            outputs = self.vllm_model.generate(prompt_texts, sampling_params=sampling_params, use_tqdm=False)
        else:
            self._ensure_hf_runtime_loaded()
            prompt_texts, prompt_embeds = self._build_vllm_prompt_embeds(examples, adapter_name)
            outputs = self.vllm_model.generate(prompt_embeds, sampling_params=sampling_params, use_tqdm=False)

        batch_outputs = []
        for prompt_text, output in zip(prompt_texts, outputs):
            rollout_outputs = []
            for generated_output in output.outputs:
                rollout_outputs.append(
                    (prompt_text, generated_output.text.strip(), len(generated_output.token_ids))
                )
            if self.temperature == 0 and rollout_outputs:
                rollout_outputs = rollout_outputs * num_rollouts
            batch_outputs.append(rollout_outputs)
        return batch_outputs

    def _generate_batch_vllm_rollouts_for_prompts(self, examples, prompt_ids, rollouts_per_prompt, progress_bar=None):
        self._ensure_runtime_loaded()
        self._ensure_prompt_embed_runtime_loaded()
        self._ensure_vllm_runtime_loaded()
        prompt_texts, prompt_embeds, prompt_example_indices, prompt_adapter_names = (
            self._build_vllm_prompt_embeds_for_adapters(examples, prompt_ids)
        )

        rollout_chunk_size = self.vllm_rollout_chunk_size or rollouts_per_prompt
        rollout_chunk_size = min(rollout_chunk_size, rollouts_per_prompt)
        chunk_outputs = []
        generated_rollouts = 0
        while generated_rollouts < rollouts_per_prompt:
            current_chunk_size = min(rollout_chunk_size, rollouts_per_prompt - generated_rollouts)
            sampling_params = self._build_vllm_sampling_params(n=current_chunk_size)
            chunk_outputs.append(
                self.vllm_model.generate(prompt_embeds, sampling_params=sampling_params, use_tqdm=False)
            )
            generated_rollouts += current_chunk_size
            if progress_bar is not None:
                progress_bar.update(len(examples) * len(prompt_ids) * current_chunk_size)

        batch_outputs = [[] for _ in examples]
        for prompt_text_index, (prompt_text, example_index, prompt_id) in enumerate(zip(
            prompt_texts,
            prompt_example_indices,
            prompt_adapter_names,
        )):
            rollout_outputs = []
            for outputs in chunk_outputs:
                output = outputs[prompt_text_index]
                for generated_output in output.outputs:
                    rollout_outputs.append(
                        (prompt_text, generated_output.text.strip(), len(generated_output.token_ids), prompt_id)
                    )
            if self.temperature == 0 and rollout_outputs:
                rollout_outputs = rollout_outputs[:1] * rollouts_per_prompt
            batch_outputs[example_index].extend(rollout_outputs)
        return batch_outputs

    def _generate_batch(self, examples, adapter_name=None):
        if self.backend == "vllm":
            return self._generate_batch_vllm(examples, adapter_name=adapter_name)
        return self._generate_batch_hf(examples, adapter_name=adapter_name)

    def _score_generated_example(self, example, prompt_text, prediction_text, output_tokens, prompt_id=None):
        example_result = score_example(
            self._infer_task_name(example),
            prediction_text,
            example["gold_answer"],
            example=example,
        )
        example_result.update(
            {
                "example_id": example["example_id"],
                "prompt_text": prompt_text,
                "prediction_text": prediction_text,
                "output_tokens": output_tokens,
            }
        )
        if prompt_id is not None:
            example_result["prompt_id"] = prompt_id
        return example_result

    def _aggregate_rollout_group(self, example, rollout_results, mode):
        pass_is_correct = any(result.get("is_correct", False) for result in rollout_results)
        aggregated_result = {
            "example_id": example["example_id"],
            "rollout_results": rollout_results,
            "num_rollouts": len(rollout_results),
            "pass_is_correct": pass_is_correct,
            "avg_correct": sum(bool(result.get("is_correct", False)) for result in rollout_results) / len(rollout_results)
            if rollout_results
            else 0.0,
            "is_correct": pass_is_correct,
            "generation_seconds": sum(result.get("generation_seconds", 0.0) for result in rollout_results),
            "scoring_seconds": sum(result.get("scoring_seconds", 0.0) for result in rollout_results),
            "duration_seconds": sum(result.get("duration_seconds", 0.0) for result in rollout_results),
        }
        if mode == "selector":
            aggregated_result["selected_prompt_ids"] = [result.get("selected_prompt") for result in rollout_results]
            if rollout_results:
                aggregated_result["selected_prompt"] = rollout_results[0].get("selected_prompt")
        return aggregated_result

    def _evaluate_examples(self, task_examples, adapter_name=None, mode="base", prompt_id=None):
        example_results = []
        batch_starts = range(0, len(task_examples), self.batch_size)
        with self._progress_bar(total=len(task_examples), desc="Generating") as progress_bar:
            for start in batch_starts:
                batch_examples = task_examples[start : start + self.batch_size]
                generation_start = time.perf_counter()
                batch_outputs = self._generate_batch(batch_examples, adapter_name=adapter_name)
                generation_seconds = time.perf_counter() - generation_start
                generation_seconds_per_example = generation_seconds / len(batch_examples) if batch_examples else 0.0
                for example, (prompt_text, prediction_text, output_tokens) in zip(batch_examples, batch_outputs):
                    scoring_start = time.perf_counter()
                    result = self._score_generated_example(
                        example,
                        prompt_text=prompt_text,
                        prediction_text=prediction_text,
                        output_tokens=output_tokens,
                        prompt_id=prompt_id,
                    )
                    scoring_seconds = time.perf_counter() - scoring_start
                    result["generation_seconds"] = generation_seconds_per_example
                    result["scoring_seconds"] = scoring_seconds
                    result["duration_seconds"] = generation_seconds_per_example + scoring_seconds
                    example_results.append(result)
                if progress_bar is not None:
                    progress_bar.update(len(batch_examples))

        result = {
            "mode": mode,
            "summary": aggregate_results(example_results, mode=mode),
            "example_results": example_results,
        }
        if prompt_id is not None:
            result["prompt_id"] = prompt_id
        return result

    def run_mode(self, mode, task_examples=None):
        if mode not in self.SUPPORTED_MODES:
            raise ValueError(f"Unsupported evaluation mode: {mode}")

        if mode == "base" and task_examples is not None:
            return self.run_base_eval(task_examples)

        return {
            "mode": mode,
            "base_model_path": self.base_model_path,
            "prompt_pool_checkpoint_path": self.prompt_pool_checkpoint_path,
            "stage": self.stage,
        }

    def run_base_eval(self, task_examples):
        if self.backend == "vllm":
            return self.run_base_vllm_rollout_eval(task_examples)

        example_rollouts = [[] for _ in task_examples]
        for _ in self._progress(range(self.num_rollouts_per_example), total=self.num_rollouts_per_example, desc="Rollouts"):
            rollout_result = self._evaluate_examples(task_examples, mode="base")
            for index, example_result in enumerate(rollout_result["example_results"]):
                example_rollouts[index].append(example_result)

        example_results = [
            self._aggregate_rollout_group(example, rollout_results, mode="base")
            for example, rollout_results in zip(task_examples, example_rollouts)
        ]
        return {
            "mode": "base",
            "example_results": example_results,
        }

    def run_base_vllm_rollout_eval(self, task_examples):
        generated_rollouts = [[] for _ in task_examples]
        batch_starts = range(0, len(task_examples), self.batch_size)
        with self._progress_bar(total=len(task_examples), desc="Generating") as progress_bar:
            for start in batch_starts:
                batch_examples = task_examples[start : start + self.batch_size]
                generation_start = time.perf_counter()
                batch_outputs = self._generate_batch_vllm_rollouts(
                    batch_examples,
                    num_rollouts=self.num_rollouts_per_example,
                )
                generation_seconds = time.perf_counter() - generation_start
                num_batch_rollouts = sum(len(rollout_outputs) for rollout_outputs in batch_outputs)
                generation_seconds_per_rollout = generation_seconds / num_batch_rollouts if num_batch_rollouts else 0.0
                for batch_index, (example, rollout_outputs) in enumerate(zip(batch_examples, batch_outputs)):
                    example_index = start + batch_index
                    for rollout_index, (prompt_text, prediction_text, output_tokens) in enumerate(rollout_outputs):
                        generated_rollouts[example_index].append(
                            (rollout_index, prompt_text, prediction_text, output_tokens, generation_seconds_per_rollout)
                        )
                if progress_bar is not None:
                    progress_bar.update(len(batch_examples))

        example_rollouts = [[] for _ in task_examples]
        with self._progress_bar(total=len(task_examples), desc="Scoring") as progress_bar:
            for example_index, (example, rollout_outputs) in enumerate(zip(task_examples, generated_rollouts)):
                for rollout_index, prompt_text, prediction_text, output_tokens, generation_seconds in rollout_outputs:
                    scoring_start = time.perf_counter()
                    result = self._score_generated_example(
                        example,
                        prompt_text=prompt_text,
                        prediction_text=prediction_text,
                        output_tokens=output_tokens,
                    )
                    scoring_seconds = time.perf_counter() - scoring_start
                    result["rollout_index"] = rollout_index
                    result["generation_seconds"] = generation_seconds
                    result["scoring_seconds"] = scoring_seconds
                    result["duration_seconds"] = generation_seconds + scoring_seconds
                    example_rollouts[example_index].append(result)
                if progress_bar is not None:
                    progress_bar.update(1)

        return {
            "mode": "base",
            "example_results": [
                self._aggregate_rollout_group(example, rollout_results, mode="base")
                for example, rollout_results in zip(task_examples, example_rollouts)
            ],
        }

    def _run_prompt_on_examples(self, task_examples, prompt_id):
        return self._evaluate_examples(task_examples, adapter_name=prompt_id, mode="single_prompt", prompt_id=prompt_id)

    def run_single_prompt_eval(self, task_examples, prompt_id):
        if self.prompt_pool_checkpoint_path is None:
            raise ValueError("single_prompt mode requires a prompt pool checkpoint")

        self._require_runtime_for_prompt_eval()
        if self.prompt_ids and prompt_id not in self.prompt_ids:
            raise ValueError(f"Unknown prompt id: {prompt_id}")

        return self._run_prompt_on_examples(task_examples, prompt_id)

    def run_prompt_pool_rollout_eval(self, task_examples, prompt_ids, rollouts_per_prompt):
        if self.prompt_pool_checkpoint_path is None:
            raise ValueError("prompt pool rollout eval requires a prompt pool checkpoint")
        if self.backend != "vllm":
            raise ValueError("prompt pool rollout eval currently requires the vLLM backend")

        self._require_runtime_for_prompt_eval()
        unknown_prompt_ids = [prompt_id for prompt_id in prompt_ids if prompt_id not in self.prompt_ids]
        if unknown_prompt_ids:
            raise ValueError(f"Unknown prompt ids: {unknown_prompt_ids}")

        generated_rollouts = [[] for _ in task_examples]
        batch_starts = range(0, len(task_examples), self.batch_size)
        total_generation_units = len(task_examples) * len(prompt_ids) * rollouts_per_prompt
        with self._progress_bar(total=total_generation_units, desc="Generating") as progress_bar:
            for start in batch_starts:
                batch_examples = task_examples[start : start + self.batch_size]
                generation_start = time.perf_counter()
                batch_outputs = self._generate_batch_vllm_rollouts_for_prompts(
                    batch_examples,
                    prompt_ids=prompt_ids,
                    rollouts_per_prompt=rollouts_per_prompt,
                    progress_bar=progress_bar,
                )
                generation_seconds = time.perf_counter() - generation_start
                num_batch_rollouts = sum(len(rollout_outputs) for rollout_outputs in batch_outputs)
                generation_seconds_per_rollout = generation_seconds / num_batch_rollouts if num_batch_rollouts else 0.0
                for batch_index, (example, rollout_outputs) in enumerate(zip(batch_examples, batch_outputs)):
                    example_index = start + batch_index
                    prompt_rollout_counts = {}
                    for prompt_text, prediction_text, output_tokens, prompt_id in rollout_outputs:
                        rollout_index = prompt_rollout_counts.get(prompt_id, 0)
                        prompt_rollout_counts[prompt_id] = rollout_index + 1
                        generated_rollouts[example_index].append(
                            (
                                rollout_index,
                                prompt_text,
                                prediction_text,
                                output_tokens,
                                prompt_id,
                                generation_seconds_per_rollout,
                            )
                        )

        example_rollouts = [[] for _ in task_examples]
        with self._progress_bar(total=len(task_examples), desc="Scoring") as progress_bar:
            for example_index, (example, rollout_outputs) in enumerate(zip(task_examples, generated_rollouts)):
                for rollout_index, prompt_text, prediction_text, output_tokens, prompt_id, generation_seconds in rollout_outputs:
                    scoring_start = time.perf_counter()
                    result = self._score_generated_example(
                        example,
                        prompt_text=prompt_text,
                        prediction_text=prediction_text,
                        output_tokens=output_tokens,
                        prompt_id=prompt_id,
                    )
                    scoring_seconds = time.perf_counter() - scoring_start
                    result["rollout_index"] = rollout_index
                    result["generation_seconds"] = generation_seconds
                    result["scoring_seconds"] = scoring_seconds
                    result["duration_seconds"] = generation_seconds + scoring_seconds
                    example_rollouts[example_index].append(result)
                if progress_bar is not None:
                    progress_bar.update(1)

        return {
            "mode": "prompt_pool_rollout",
            "prompt_ids": prompt_ids,
            "rollouts_per_prompt": rollouts_per_prompt,
            "example_results": [
                self._aggregate_rollout_group(example, rollout_results, mode="single_prompt")
                for example, rollout_results in zip(task_examples, example_rollouts)
            ],
        }

    def run_best_single_eval(self, task_examples):
        self._require_runtime_for_prompt_eval()
        per_prompt_results = {}
        for prompt_id in self.prompt_ids:
            per_prompt_results[prompt_id] = self._run_prompt_on_examples(task_examples, prompt_id)

        if not per_prompt_results:
            return {
                "mode": "best_single",
                "best_prompt_id": None,
                "best_accuracy": 0.0,
                "per_prompt_results": {},
            }

        best_prompt_id, best_result = max(
            per_prompt_results.items(), key=lambda item: item[1].get("summary", {}).get("accuracy", 0.0)
        )
        return {
            "mode": "best_single",
            "best_prompt_id": best_prompt_id,
            "best_accuracy": best_result.get("summary", {}).get("accuracy", 0.0),
            "per_prompt_results": per_prompt_results,
        }

    def _select_prompt_id(self, example, selector="random", precomputed=None):
        if selector == "precomputed":
            if precomputed is None:
                raise ValueError("precomputed selector requires prompt ids")
            if isinstance(precomputed, dict):
                return precomputed.get(example["example_id"])
            return precomputed

        if selector in {"random", "random_fixed"}:
            if not self.prompt_ids:
                raise ValueError("random selector requires available prompt ids")
            return self._random.choice(self.prompt_ids)

        raise ValueError(f"Unsupported selector: {selector}")

    def run_selector_eval(self, task_examples, selector="random", precomputed=None):
        self._require_runtime_for_selector_eval()
        if selector in {"random_fixed", "precomputed"}:
            return self.run_fixed_selector_eval(task_examples, selector=selector, precomputed=precomputed)

        example_rollouts = [[] for _ in task_examples]
        for _ in range(self.num_rollouts_per_example):
            rollout_results = [None] * len(task_examples)
            grouped_examples = {}
            for index, example in enumerate(task_examples):
                selected_prompt = self._select_prompt_id(example, selector=selector, precomputed=precomputed)
                grouped_examples.setdefault(selected_prompt, []).append((index, example))

            for selected_prompt in self.prompt_ids:
                indexed_examples = grouped_examples.get(selected_prompt)
                if not indexed_examples:
                    continue
                prompt_result = self._run_prompt_on_examples(
                    [example for _, example in indexed_examples],
                    selected_prompt,
                )
                for (index, _), example_result in zip(indexed_examples, prompt_result["example_results"]):
                    result = dict(example_result)
                    result["selected_prompt"] = selected_prompt
                    rollout_results[index] = result

            for index, rollout_result in enumerate(rollout_results):
                example_rollouts[index].append(rollout_result)

        example_results = [
            self._aggregate_rollout_group(example, rollout_results, mode="selector")
            for example, rollout_results in zip(task_examples, example_rollouts)
        ]

        return {
            "mode": "selector",
            "selector": selector,
            "example_results": example_results,
        }

    def run_fixed_selector_eval(self, task_examples, selector="random_fixed", precomputed=None):
        self._require_runtime_for_selector_eval()
        selected_prompts = []
        for example in task_examples:
            selected_prompts.append(self._select_prompt_id(example, selector=selector, precomputed=precomputed))

        example_rollouts = [[] for _ in task_examples]
        for _ in range(self.num_rollouts_per_example):
            rollout_results = [None] * len(task_examples)
            grouped_examples = {}
            for index, (example, selected_prompt) in enumerate(zip(task_examples, selected_prompts)):
                if selected_prompt is None:
                    continue
                grouped_examples.setdefault(selected_prompt, []).append((index, example))

            for selected_prompt, indexed_examples in grouped_examples.items():
                prompt_result = self._run_prompt_on_examples(
                    [example for _, example in indexed_examples],
                    selected_prompt,
                )
                for (index, _), example_result in zip(indexed_examples, prompt_result["example_results"]):
                    result = dict(example_result)
                    result["selected_prompt"] = selected_prompt
                    rollout_results[index] = result

            for index, rollout_result in enumerate(rollout_results):
                if rollout_result is not None:
                    example_rollouts[index].append(rollout_result)

        example_results = []
        for example, selected_prompt, rollout_results in zip(task_examples, selected_prompts, example_rollouts):
            result = self._aggregate_rollout_group(example, rollout_results, mode="selector")
            result["selected_prompt"] = selected_prompt
            result["selected_prompt_ids"] = [selected_prompt] * len(rollout_results)
            example_results.append(result)

        return {
            "mode": "selector",
            "selector": selector,
            "example_results": example_results,
        }

    def run_oracle_eval(self, task_examples):
        self._require_runtime_for_prompt_eval()
        oracle_by_prompt = {}
        for prompt_id in self.prompt_ids:
            oracle_by_prompt[prompt_id] = self._run_prompt_on_examples(task_examples, prompt_id)["example_results"]

        example_results = []
        for index, example in enumerate(task_examples):
            oracle_results = [dict(oracle_by_prompt[prompt_id][index]) for prompt_id in self.prompt_ids]
            winning_prompt_ids = [result["prompt_id"] for result in oracle_results if result.get("is_correct", False)]
            example_results.append(
                {
                    "example_id": example.get("example_id"),
                    "oracle_results": oracle_results,
                    "oracle_winning_prompt_ids": winning_prompt_ids,
                    "oracle_prompt_id": winning_prompt_ids[0] if winning_prompt_ids else None,
                    "is_correct": bool(winning_prompt_ids),
                }
            )

        return {
            "mode": "oracle",
            "example_results": example_results,
        }
