import importlib.util
from pathlib import Path

from peft import PromptTuningConfig, PromptTuningInit
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast


def load_eval_runner_module():
    module_path = Path(__file__).resolve().parents[2] / "recipe" / "soft_prompt_pool" / "eval_runner.py"
    spec = importlib.util.spec_from_file_location("tests_recipe.soft_prompt_pool.eval_runner", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_pool_utils_module():
    module_path = Path(__file__).resolve().parents[2] / "recipe" / "soft_prompt_pool" / "pool_utils.py"
    spec = importlib.util.spec_from_file_location("tests_recipe.soft_prompt_pool.pool_utils", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_eval_report_module():
    module_path = Path(__file__).resolve().parents[2] / "recipe" / "soft_prompt_pool" / "eval_report.py"
    spec = importlib.util.spec_from_file_location("tests_recipe.soft_prompt_pool.eval_report", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_eval_tasks_module():
    module_path = Path(__file__).resolve().parents[2] / "recipe" / "soft_prompt_pool" / "eval_tasks.py"
    spec = importlib.util.spec_from_file_location("tests_recipe.soft_prompt_pool.eval_tasks", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_eval_metrics_module():
    module_path = Path(__file__).resolve().parents[2] / "recipe" / "soft_prompt_pool" / "eval_metrics.py"
    spec = importlib.util.spec_from_file_location("tests_recipe.soft_prompt_pool.eval_metrics", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def build_tiny_model_dir(tmp_path):
    model_dir = tmp_path / "tiny-model"
    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        "hello": 4,
        "world": 5,
        "question": 6,
        "answer": 7,
        "42": 8,
        "?": 9,
    }
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        pad_token="<pad>",
    )
    fast_tokenizer.save_pretrained(model_dir)

    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(vocab),
            n_positions=256,
            n_ctx=256,
            n_embd=16,
            n_layer=1,
            n_head=1,
            bos_token_id=vocab["<bos>"],
            eos_token_id=vocab["<eos>"],
            pad_token_id=vocab["<pad>"],
        )
    )
    model.save_pretrained(model_dir)
    return model_dir


def build_tiny_prompt_pool_checkpoint(tmp_path, model_dir):
    pool_utils = load_pool_utils_module()
    checkpoint_dir = tmp_path / "tiny-pool"
    base_model = AutoModelForCausalLM.from_pretrained(model_dir)
    pooled_model = pool_utils.initialize_prompt_pool(
        base_model,
        PromptTuningConfig(
            task_type="CAUSAL_LM",
            num_virtual_tokens=4,
            prompt_tuning_init=PromptTuningInit.RANDOM,
        ),
        pool_size=2,
        adapter_name_prefix="pool",
    )
    adapter_names = pool_utils.list_pool_adapters(pooled_model, "pool")
    pool_utils.save_prompt_pool(
        pooled_model,
        checkpoint_dir,
        {
            "adapter_names": adapter_names,
            "adapter_type": "prompt_tuning",
            "pool_size": len(adapter_names),
            "training_stage": "sft",
        },
    )
    return checkpoint_dir, adapter_names


class FakeVLLMGeneration:
    def __init__(self, text, token_ids):
        self.text = text
        self.token_ids = token_ids


class FakeVLLMRequestOutput:
    def __init__(self, outputs):
        self.outputs = outputs


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeVLLM:
    def __init__(self, texts):
        self.texts = texts
        self.calls = []
        self.offset = 0

    def generate(self, prompts, sampling_params=None, use_tqdm=False):
        self.calls.append(
            {
                "prompts": prompts,
                "sampling_params": sampling_params,
                "use_tqdm": use_tqdm,
            }
        )
        outputs = []
        n = sampling_params.kwargs.get("n", 1) if sampling_params is not None else 1
        for index in range(len(prompts)):
            generated_outputs = []
            for output_index in range(n):
                text = self.texts[self.offset + index * n + output_index]
                generated_outputs.append(FakeVLLMGeneration(text, list(range(index + output_index + 1))))
            outputs.append(FakeVLLMRequestOutput(generated_outputs))
        self.offset += len(prompts) * n
        return outputs


def test_runner_construction_succeeds_with_base_model_path():
    eval_runner = load_eval_runner_module()

    runner = eval_runner.SoftPromptPoolEvalRunner(base_model_path="Qwen/Qwen2.5-1.5B-Instruct")

    assert runner.base_model_path == "Qwen/Qwen2.5-1.5B-Instruct"
    assert runner.prompt_pool_checkpoint_path is None


def test_runner_can_operate_in_base_mode():
    eval_runner = load_eval_runner_module()

    runner = eval_runner.SoftPromptPoolEvalRunner(base_model_path="Qwen/Qwen2.5-1.5B-Instruct")

    result = runner.run_mode("base")

    assert result["mode"] == "base"
    assert result["base_model_path"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert result["prompt_pool_checkpoint_path"] is None


def test_runner_accepts_optional_prompt_pool_checkpoint_path():
    eval_runner = load_eval_runner_module()

    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path="Qwen/Qwen2.5-1.5B-Instruct",
        prompt_pool_checkpoint_path="/tmp/pool_checkpoint",
    )

    assert runner.prompt_pool_checkpoint_path == "/tmp/pool_checkpoint"


def test_runner_accepts_vllm_backend():
    eval_runner = load_eval_runner_module()

    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path="Qwen/Qwen2.5-1.5B-Instruct",
        backend="vllm",
    )

    assert runner.backend == "vllm"


def test_runner_rejects_unknown_backend():
    eval_runner = load_eval_runner_module()

    try:
        eval_runner.SoftPromptPoolEvalRunner(base_model_path="base", backend="unknown")
    except ValueError as error:
        assert "Unsupported evaluation backend" in str(error)
    else:
        raise AssertionError("Expected unsupported backend to raise ValueError")


def test_build_user_prompt_leaves_ifeval_prompt_unchanged():
    eval_runner = load_eval_runner_module()
    runner = eval_runner.SoftPromptPoolEvalRunner(base_model_path="base")

    prompt = runner._build_user_prompt(
        {
            "example_id": "ifeval-test-0",
            "task_name": "ifeval",
            "question": "Write exactly three words about cats.",
        }
    )

    assert prompt == "Write exactly three words about cats."


def test_runner_loads_real_tokenizer_and_model_and_generates_in_base_mode(tmp_path):
    eval_runner = load_eval_runner_module()
    model_dir = build_tiny_model_dir(tmp_path)
    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path=str(model_dir),
        max_new_tokens=4,
        num_rollouts_per_example=2,
    )

    result = runner.run_base_eval(
        [
            {
                "example_id": "gsm8k-test-0",
                "question": "hello world",
                "gold_answer": "42",
                "metadata": {},
            }
        ]
    )

    assert runner.tokenizer is not None
    assert runner.model is not None
    assert result["mode"] == "base"
    assert len(result["example_results"]) == 1
    assert len(result["example_results"][0]["rollout_results"]) == 2
    assert all(isinstance(item["prediction_text"], str) for item in result["example_results"][0]["rollout_results"])
    assert all(item["output_tokens"] >= 1 for item in result["example_results"][0]["rollout_results"])


def test_runner_uses_vllm_text_generation_in_base_mode(tmp_path, monkeypatch):
    eval_runner = load_eval_runner_module()
    model_dir = build_tiny_model_dir(tmp_path)
    fake_vllm = FakeVLLM(["\\boxed{42}", "\\boxed{42}"])
    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path=str(model_dir),
        backend="vllm",
        max_new_tokens=4,
        temperature=0.0,
        num_rollouts_per_example=2,
    )
    monkeypatch.setattr(runner, "_load_vllm_runtime", lambda: (fake_vllm, FakeSamplingParams))

    result = runner.run_base_eval(
        [
            {
                "example_id": "gsm8k-test-0",
                "question": "hello world",
                "gold_answer": "42",
                "metadata": {},
            }
        ]
    )

    assert runner.model is None
    assert len(fake_vllm.calls) == 1
    assert fake_vllm.calls[0]["prompts"] == [
        "hello world Let's think step by step and output the final answer after ###."
    ]
    assert fake_vllm.calls[0]["sampling_params"].kwargs["max_tokens"] == 4
    assert fake_vllm.calls[0]["sampling_params"].kwargs["n"] == 1
    assert fake_vllm.calls[0]["sampling_params"].kwargs["top_k"] == -1
    assert fake_vllm.calls[0]["sampling_params"].kwargs["repetition_penalty"] == 1.0
    assert [item["prediction_text"] for item in result["example_results"][0]["rollout_results"]] == [
        "\\boxed{42}",
        "\\boxed{42}",
    ]
    assert [item["output_tokens"] for item in result["example_results"][0]["rollout_results"]] == [1, 1]


def test_runner_passes_vllm_sampling_controls(tmp_path, monkeypatch):
    eval_runner = load_eval_runner_module()
    model_dir = build_tiny_model_dir(tmp_path)
    fake_vllm = FakeVLLM(["\\boxed{42}", "\\boxed{42}"])
    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path=str(model_dir),
        backend="vllm",
        max_new_tokens=4,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        repetition_penalty=1.1,
        num_rollouts_per_example=2,
    )
    monkeypatch.setattr(runner, "_load_vllm_runtime", lambda: (fake_vllm, FakeSamplingParams))

    runner.run_base_eval(
        [
            {
                "example_id": "gsm8k-test-0",
                "question": "hello world",
                "gold_answer": "42",
                "metadata": {},
            }
        ]
    )

    kwargs = fake_vllm.calls[0]["sampling_params"].kwargs
    assert kwargs["temperature"] == 0.7
    assert kwargs["top_p"] == 0.8
    assert kwargs["top_k"] == 20
    assert kwargs["repetition_penalty"] == 1.1
    assert kwargs["n"] == 2


def test_runner_loads_prompt_pool_checkpoint_and_switches_adapters_in_single_prompt_mode(tmp_path, monkeypatch):
    eval_runner = load_eval_runner_module()
    model_dir = build_tiny_model_dir(tmp_path)
    checkpoint_dir, adapter_names = build_tiny_prompt_pool_checkpoint(tmp_path, model_dir)
    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path=str(model_dir),
        prompt_pool_checkpoint_path=str(checkpoint_dir),
        max_new_tokens=4,
    )

    runner._ensure_runtime_loaded()
    seen_adapters = []
    original_generate = runner.model.generate

    def tracked_generate(*args, **kwargs):
        seen_adapters.append(runner.model.active_adapter)
        return original_generate(*args, **kwargs)

    monkeypatch.setattr(runner.model, "generate", tracked_generate)

    result = runner.run_single_prompt_eval(
        [
            {
                "example_id": "gsm8k-test-0",
                "question": "question ?",
                "gold_answer": "42",
                "metadata": {},
            }
        ],
        prompt_id=adapter_names[1],
    )

    assert runner.prompt_ids == adapter_names
    assert seen_adapters == [adapter_names[1]]
    assert result["prompt_id"] == adapter_names[1]
    assert result["example_results"][0]["prompt_id"] == adapter_names[1]


def test_runner_uses_vllm_prompt_embeds_in_single_prompt_mode(tmp_path, monkeypatch):
    eval_runner = load_eval_runner_module()
    model_dir = build_tiny_model_dir(tmp_path)
    checkpoint_dir, adapter_names = build_tiny_prompt_pool_checkpoint(tmp_path, model_dir)
    fake_vllm = FakeVLLM(["\\boxed{42}"])
    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path=str(model_dir),
        prompt_pool_checkpoint_path=str(checkpoint_dir),
        backend="vllm",
        max_new_tokens=4,
    )
    monkeypatch.setattr(runner, "_load_vllm_runtime", lambda: (fake_vllm, FakeSamplingParams))

    result = runner.run_single_prompt_eval(
        [
            {
                "example_id": "gsm8k-test-0",
                "question": "question ?",
                "gold_answer": "42",
                "metadata": {},
            }
        ],
        prompt_id=adapter_names[0],
    )

    prompts = fake_vllm.calls[0]["prompts"]
    assert len(prompts) == 1
    assert list(prompts[0].keys()) == ["prompt_embeds"]
    assert prompts[0]["prompt_embeds"].ndim == 2
    assert prompts[0]["prompt_embeds"].shape[0] > 4
    assert result["example_results"][0]["prompt_id"] == adapter_names[0]
    assert result["example_results"][0]["prediction_text"] == "\\boxed{42}"


def test_prompt_pool_rollout_eval_batches_prompt_ids_in_one_vllm_call(tmp_path, monkeypatch):
    eval_runner = load_eval_runner_module()
    model_dir = build_tiny_model_dir(tmp_path)
    checkpoint_dir, adapter_names = build_tiny_prompt_pool_checkpoint(tmp_path, model_dir)
    fake_vllm = FakeVLLM(["\\boxed{42}", "\\boxed{42}", "not boxed", "not boxed"])
    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path=str(model_dir),
        prompt_pool_checkpoint_path=str(checkpoint_dir),
        backend="vllm",
        max_new_tokens=4,
        temperature=0.7,
        num_rollouts_per_example=4,
    )
    monkeypatch.setattr(runner, "_load_vllm_runtime", lambda: (fake_vllm, FakeSamplingParams))

    result = runner.run_prompt_pool_rollout_eval(
        [
            {
                "example_id": "gsm8k-test-0",
                "question": "question ?",
                "gold_answer": "42",
                "metadata": {},
            }
        ],
        prompt_ids=adapter_names,
        rollouts_per_prompt=2,
    )

    assert len(fake_vllm.calls) == 1
    assert len(fake_vllm.calls[0]["prompts"]) == 2
    assert fake_vllm.calls[0]["sampling_params"].kwargs["n"] == 2
    rollout_results = result["example_results"][0]["rollout_results"]
    assert [item["prompt_id"] for item in rollout_results] == [
        adapter_names[0],
        adapter_names[0],
        adapter_names[1],
        adapter_names[1],
    ]
    assert [item["rollout_index"] for item in rollout_results] == [0, 1, 0, 1]


def test_base_eval_batches_multiple_examples_into_one_generate_call(tmp_path, monkeypatch):
    eval_runner = load_eval_runner_module()
    model_dir = build_tiny_model_dir(tmp_path)
    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path=str(model_dir),
        max_new_tokens=4,
        batch_size=2,
        num_rollouts_per_example=2,
    )
    runner._ensure_runtime_loaded()

    generate_calls = []
    original_generate = runner.model.generate

    def tracked_generate(*args, **kwargs):
        generate_calls.append(kwargs["input_ids"].shape[0])
        return original_generate(*args, **kwargs)

    monkeypatch.setattr(runner.model, "generate", tracked_generate)

    runner.run_base_eval(
        [
            {"example_id": "gsm8k-test-0", "question": "hello world", "gold_answer": "42", "metadata": {}},
            {"example_id": "gsm8k-test-1", "question": "question ?", "gold_answer": "42", "metadata": {}},
        ]
    )

    assert generate_calls == [2, 2]


def test_base_real_generation_trace_includes_prompt_and_output_text(tmp_path):
    eval_runner = load_eval_runner_module()
    model_dir = build_tiny_model_dir(tmp_path)
    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path=str(model_dir),
        max_new_tokens=4,
        num_rollouts_per_example=2,
    )

    result = runner.run_base_eval(
        [
            {
                "example_id": "gsm8k-test-0",
                "question": "hello world",
                "gold_answer": "42",
                "metadata": {},
            }
        ]
    )

    trace = result["example_results"][0]["rollout_results"][0]
    assert "hello world" in trace["prompt_text"]
    assert "Let's think step by step and output the final answer after ###." in trace["prompt_text"]
    assert isinstance(trace["prediction_text"], str)
    assert trace["output_tokens"] >= 1


def test_gpqa_prompt_is_used_without_math_suffix():
    eval_runner = load_eval_runner_module()
    runner = eval_runner.SoftPromptPoolEvalRunner(base_model_path="base")
    example = {
        "example_id": "gpqa-test-0",
        "question": "Answer the following multiple choice question.\n\nQuestion?\n\nA) one\nB) two\nC) three\nD) four",
        "gold_answer": "C",
        "metadata": {},
    }

    assert runner._build_user_prompt(example) == example["question"]


def test_amc_prompt_is_used_without_math_suffix():
    eval_runner = load_eval_runner_module()
    runner = eval_runner.SoftPromptPoolEvalRunner(base_model_path="base")
    example = {
        "example_id": "amc-test-0",
        "question": "Answer the following multiple choice question.\n\nQuestion?\n\n(A) one\n(B) two\n(C) three\n(D) four\n(E) five",
        "gold_answer": "C",
        "metadata": {},
    }

    assert runner._build_user_prompt(example) == example["question"]


def test_single_prompt_real_generation_trace_includes_requested_adapter(tmp_path):
    eval_runner = load_eval_runner_module()
    model_dir = build_tiny_model_dir(tmp_path)
    checkpoint_dir, adapter_names = build_tiny_prompt_pool_checkpoint(tmp_path, model_dir)
    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path=str(model_dir),
        prompt_pool_checkpoint_path=str(checkpoint_dir),
        max_new_tokens=4,
    )

    result = runner.run_single_prompt_eval(
        [
            {
                "example_id": "gsm8k-test-0",
                "question": "question ?",
                "gold_answer": "42",
                "metadata": {},
            }
        ],
        prompt_id=adapter_names[0],
    )

    trace = result["example_results"][0]
    assert trace["prompt_id"] == adapter_names[0]
    assert "question ?" in trace["prompt_text"]
    assert "Let's think step by step and output the final answer after ###." in trace["prompt_text"]
    assert isinstance(trace["prediction_text"], str)
    assert trace["output_tokens"] >= 1


def test_selector_real_generation_runs_one_prompt_per_example_and_keeps_trace_fields(tmp_path):
    eval_runner = load_eval_runner_module()
    model_dir = build_tiny_model_dir(tmp_path)
    checkpoint_dir, adapter_names = build_tiny_prompt_pool_checkpoint(tmp_path, model_dir)
    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path=str(model_dir),
        prompt_pool_checkpoint_path=str(checkpoint_dir),
        max_new_tokens=4,
        num_rollouts_per_example=2,
    )
    runner._ensure_runtime_loaded()

    selections = iter([adapter_names[0], adapter_names[1], adapter_names[1], adapter_names[0]])
    runner._select_prompt_id = lambda example, selector="random", precomputed=None: next(selections)

    result = runner.run_selector_eval(
        [
            {
                "example_id": "gsm8k-test-0",
                "question": "hello world",
                "gold_answer": "42",
                "metadata": {},
            },
            {
                "example_id": "gsm8k-test-1",
                "question": "question ?",
                "gold_answer": "42",
                "metadata": {},
            },
        ]
    )

    assert len(result["example_results"]) == 2
    assert result["example_results"][0]["selected_prompt_ids"] == [adapter_names[0], adapter_names[1]]
    assert result["example_results"][1]["selected_prompt_ids"] == [adapter_names[1], adapter_names[0]]
    assert "hello world" in result["example_results"][0]["rollout_results"][0]["prompt_text"]
    assert "question ?" in result["example_results"][1]["rollout_results"][0]["prompt_text"]
    assert isinstance(result["example_results"][0]["rollout_results"][0]["prediction_text"], str)
    assert isinstance(result["example_results"][1]["rollout_results"][0]["prediction_text"], str)


def test_selector_eval_batches_by_selected_prompt(monkeypatch):
    eval_runner = load_eval_runner_module()
    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path="base",
        prompt_pool_checkpoint_path="/tmp/pool",
        num_rollouts_per_example=2,
    )
    runner.prompt_ids = ["pool_001", "pool_002"]

    calls = []

    def fake_score(task_examples, prompt_id):
        calls.append(([example["example_id"] for example in task_examples], prompt_id))
        return {
            "mode": "single_prompt",
            "prompt_id": prompt_id,
            "example_results": [
                {"example_id": example["example_id"], "prompt_id": prompt_id, "is_correct": True}
                for example in task_examples
            ],
        }

    monkeypatch.setattr(runner, "_run_prompt_on_examples", fake_score)
    monkeypatch.setattr(
        runner,
        "_select_prompt_id",
        lambda example, selector="random", precomputed=None: "pool_001"
        if example["example_id"] in {"ex-1", "ex-3"}
        else "pool_002",
    )

    selection_sequences = iter(["pool_001", "pool_002", "pool_001", "pool_002", "pool_001", "pool_002"])
    monkeypatch.setattr(
        runner,
        "_select_prompt_id",
        lambda example, selector="random", precomputed=None: next(selection_sequences),
    )

    result = runner.run_selector_eval([{"example_id": "ex-1"}, {"example_id": "ex-2"}, {"example_id": "ex-3"}])

    assert calls == [
        (["ex-1", "ex-3"], "pool_001"),
        (["ex-2"], "pool_002"),
        (["ex-2"], "pool_001"),
        (["ex-1", "ex-3"], "pool_002"),
    ]
    assert [item["selected_prompt_ids"] for item in result["example_results"]] == [
        ["pool_001", "pool_002"],
        ["pool_002", "pool_001"],
        ["pool_001", "pool_002"],
    ]


def test_oracle_real_generation_records_one_result_per_prompt_per_example(tmp_path):
    eval_runner = load_eval_runner_module()
    model_dir = build_tiny_model_dir(tmp_path)
    checkpoint_dir, adapter_names = build_tiny_prompt_pool_checkpoint(tmp_path, model_dir)
    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path=str(model_dir),
        prompt_pool_checkpoint_path=str(checkpoint_dir),
        max_new_tokens=4,
    )

    result = runner.run_oracle_eval(
        [
            {
                "example_id": "gsm8k-test-0",
                "question": "hello world",
                "gold_answer": "42",
                "metadata": {},
            }
        ]
    )

    oracle_results = result["example_results"][0]["oracle_results"]
    assert len(oracle_results) == len(adapter_names)
    assert {item["prompt_id"] for item in oracle_results} == set(adapter_names)
    assert all("hello world" in item["prompt_text"] for item in oracle_results)
    assert all(isinstance(item["prediction_text"], str) for item in oracle_results)


def test_oracle_vllm_generation_records_prompt_distribution_fields(tmp_path, monkeypatch):
    eval_runner = load_eval_runner_module()
    model_dir = build_tiny_model_dir(tmp_path)
    checkpoint_dir, adapter_names = build_tiny_prompt_pool_checkpoint(tmp_path, model_dir)
    fake_vllm = FakeVLLM(["\\boxed{42}", "not boxed"])
    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path=str(model_dir),
        prompt_pool_checkpoint_path=str(checkpoint_dir),
        backend="vllm",
        max_new_tokens=4,
    )
    monkeypatch.setattr(runner, "_load_vllm_runtime", lambda: (fake_vllm, FakeSamplingParams))

    result = runner.run_oracle_eval(
        [
            {
                "example_id": "gsm8k-test-0",
                "question": "hello world",
                "gold_answer": "42",
                "metadata": {},
            }
        ]
    )

    trace = result["example_results"][0]
    assert trace["oracle_prompt_id"] == adapter_names[0]
    assert trace["oracle_winning_prompt_ids"] == [adapter_names[0]]
    assert [item["prompt_id"] for item in trace["oracle_results"]] == adapter_names


def test_gsm8k_end_to_end_base_path(monkeypatch, tmp_path):
    eval_runner = load_eval_runner_module()
    eval_tasks = load_eval_tasks_module()
    eval_metrics = load_eval_metrics_module()

    raw_examples = [
        {
            "question": "If there are 3 cars and 2 more arrive, how many cars are there?",
            "answer": "Reasoning here #### 5",
        }
    ]

    class FakeDataset(list):
        pass

    monkeypatch.setattr(eval_tasks, "load_dataset", lambda *args, **kwargs: FakeDataset(raw_examples))

    task_examples = eval_tasks.load_task("gsm8k", split="test", limit=1)
    model_dir = build_tiny_model_dir(tmp_path)
    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path=str(model_dir),
        max_new_tokens=4,
        num_rollouts_per_example=2,
    )

    result = runner.run_base_eval(task_examples)
    summary = eval_metrics.aggregate_results(result["example_results"], mode="base")

    assert len(task_examples) == 1
    assert task_examples[0]["example_id"] == "gsm8k-test-0"
    assert task_examples[0]["gold_answer"] == "5"
    assert result["mode"] == "base"
    assert len(result["example_results"]) == 1
    assert result["example_results"][0]["example_id"] == "gsm8k-test-0"
    assert len(result["example_results"][0]["rollout_results"]) == 2
    assert (
        result["example_results"][0]["rollout_results"][0]["prompt_text"]
        == f"{task_examples[0]['question']} Let's think step by step and output the final answer after ###."
    )
    assert "prediction_text" in result["example_results"][0]["rollout_results"][0]
    assert "is_correct" in result["example_results"][0]["rollout_results"][0]
    assert summary["mode"] == "base"
    assert summary["num_examples"] == 1


def test_math_end_to_end_base_path(monkeypatch, tmp_path):
    eval_runner = load_eval_runner_module()
    eval_tasks = load_eval_tasks_module()
    eval_metrics = load_eval_metrics_module()

    raw_examples = [
        {
            "problem": "Compute 12 + 12.",
            "solution": "We add to get \\boxed{24}.",
            "level": "Level 1",
            "type": "Algebra",
        }
    ]

    class FakeDataset(list):
        pass

    monkeypatch.setattr(eval_tasks, "load_dataset", lambda *args, **kwargs: FakeDataset(raw_examples))

    task_examples = eval_tasks.load_task("math", split="test", limit=1)
    model_dir = build_tiny_model_dir(tmp_path)
    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path=str(model_dir),
        max_new_tokens=4,
        num_rollouts_per_example=2,
    )

    result = runner.run_base_eval(task_examples)
    summary = eval_metrics.aggregate_results(result["example_results"], mode="base")

    assert len(task_examples) == 1
    assert task_examples[0]["example_id"] == "math-test-0"
    assert task_examples[0]["gold_answer"] == "24"
    assert result["mode"] == "base"
    assert len(result["example_results"]) == 1
    assert result["example_results"][0]["example_id"] == "math-test-0"
    assert len(result["example_results"][0]["rollout_results"]) == 2
    assert (
        result["example_results"][0]["rollout_results"][0]["prompt_text"]
        == f"{task_examples[0]['question']} Let's think step by step and output the final answer within \\boxed{{}}."
    )
    assert "prediction_text" in result["example_results"][0]["rollout_results"][0]
    assert "is_correct" in result["example_results"][0]["rollout_results"][0]
    assert summary["mode"] == "base"
    assert summary["num_examples"] == 1


def test_run_single_prompt_eval_uses_only_requested_prompt_id(monkeypatch):
    eval_runner = load_eval_runner_module()
    runner = eval_runner.SoftPromptPoolEvalRunner(base_model_path="base", prompt_pool_checkpoint_path="/tmp/pool")

    calls = []

    def fake_score(task_examples, prompt_id):
        calls.append(prompt_id)
        return {
            "mode": "single_prompt",
            "prompt_id": prompt_id,
            "example_results": [{"prompt_id": prompt_id, "is_correct": True}],
        }

    monkeypatch.setattr(runner, "_run_prompt_on_examples", fake_score)

    result = runner.run_single_prompt_eval([{"example_id": "ex-1"}], prompt_id="pool_003")

    assert calls == ["pool_003"]
    assert result["prompt_id"] == "pool_003"


def test_run_best_single_eval_evaluates_every_prompt_independently(monkeypatch):
    eval_runner = load_eval_runner_module()
    runner = eval_runner.SoftPromptPoolEvalRunner(base_model_path="base", prompt_pool_checkpoint_path="/tmp/pool")
    runner.prompt_ids = ["pool_001", "pool_002", "pool_003"]

    calls = []

    def fake_score(task_examples, prompt_id):
        calls.append(prompt_id)
        accuracy_by_prompt = {"pool_001": 0.4, "pool_002": 0.8, "pool_003": 0.6}
        return {
            "mode": "single_prompt",
            "prompt_id": prompt_id,
            "summary": {"accuracy": accuracy_by_prompt[prompt_id]},
            "example_results": [{"prompt_id": prompt_id, "is_correct": accuracy_by_prompt[prompt_id] > 0.5}],
        }

    monkeypatch.setattr(runner, "_run_prompt_on_examples", fake_score)

    result = runner.run_best_single_eval([{"example_id": "ex-1"}])

    assert calls == ["pool_001", "pool_002", "pool_003"]
    assert result["best_prompt_id"] == "pool_002"
    assert result["best_accuracy"] == 0.8


def test_run_best_single_eval_preserves_per_prompt_traces(monkeypatch):
    eval_runner = load_eval_runner_module()
    runner = eval_runner.SoftPromptPoolEvalRunner(base_model_path="base", prompt_pool_checkpoint_path="/tmp/pool")
    runner.prompt_ids = ["pool_001", "pool_002"]

    def fake_score(task_examples, prompt_id):
        return {
            "mode": "single_prompt",
            "prompt_id": prompt_id,
            "summary": {"accuracy": 1.0 if prompt_id == "pool_002" else 0.0},
            "example_results": [{"example_id": "ex-1", "prompt_id": prompt_id, "is_correct": prompt_id == "pool_002"}],
        }

    monkeypatch.setattr(runner, "_run_prompt_on_examples", fake_score)

    result = runner.run_best_single_eval([{"example_id": "ex-1"}])

    assert set(result["per_prompt_results"]) == {"pool_001", "pool_002"}
    assert result["per_prompt_results"]["pool_001"]["example_results"][0]["prompt_id"] == "pool_001"
    assert result["per_prompt_results"]["pool_002"]["example_results"][0]["prompt_id"] == "pool_002"


def test_run_selector_eval_chooses_exactly_one_prompt_per_example(monkeypatch):
    eval_runner = load_eval_runner_module()
    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path="base",
        prompt_pool_checkpoint_path="/tmp/pool",
        num_rollouts_per_example=2,
    )
    runner.prompt_ids = ["pool_001", "pool_002"]

    calls = []

    def fake_score(task_examples, prompt_id):
        calls.append(([example["example_id"] for example in task_examples], prompt_id))
        return {
            "mode": "single_prompt",
            "prompt_id": prompt_id,
            "summary": {"accuracy": 1.0},
            "example_results": [
                {"example_id": example["example_id"], "prompt_id": prompt_id, "is_correct": True}
                for example in task_examples
            ],
        }

    monkeypatch.setattr(runner, "_run_prompt_on_examples", fake_score)
    selection_sequences = iter(["pool_002", "pool_002", "pool_002", "pool_002"])
    monkeypatch.setattr(
        runner,
        "_select_prompt_id",
        lambda example, selector="random", precomputed=None: next(selection_sequences),
    )

    task_examples = [{"example_id": "ex-1"}, {"example_id": "ex-2"}]
    result = runner.run_selector_eval(task_examples)

    assert calls == [(["ex-1", "ex-2"], "pool_002"), (["ex-1", "ex-2"], "pool_002")]
    assert [item["selected_prompt_ids"] for item in result["example_results"]] == [
        ["pool_002", "pool_002"],
        ["pool_002", "pool_002"],
    ]


def test_run_oracle_eval_evaluates_all_prompts_per_example(monkeypatch):
    eval_runner = load_eval_runner_module()
    runner = eval_runner.SoftPromptPoolEvalRunner(base_model_path="base", prompt_pool_checkpoint_path="/tmp/pool")
    runner.prompt_ids = ["pool_001", "pool_002"]

    calls = []

    def fake_score(task_examples, prompt_id):
        calls.append((task_examples[0]["example_id"], prompt_id))
        return {
            "mode": "single_prompt",
            "prompt_id": prompt_id,
            "summary": {"accuracy": 1.0 if prompt_id == "pool_002" else 0.0},
            "example_results": [
                {
                    "example_id": task_examples[0]["example_id"],
                    "prompt_id": prompt_id,
                    "is_correct": prompt_id == "pool_002",
                }
            ],
        }

    monkeypatch.setattr(runner, "_run_prompt_on_examples", fake_score)

    result = runner.run_oracle_eval([{"example_id": "ex-1"}])

    assert calls == [("ex-1", "pool_001"), ("ex-1", "pool_002")]
    assert len(result["example_results"][0]["oracle_results"]) == 2
    assert result["example_results"][0]["is_correct"] is True


def test_run_selector_eval_retains_chosen_prompt_ids(monkeypatch):
    eval_runner = load_eval_runner_module()
    runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path="base",
        prompt_pool_checkpoint_path="/tmp/pool",
        num_rollouts_per_example=2,
    )
    runner.prompt_ids = ["pool_001", "pool_002"]

    def fake_score(task_examples, prompt_id):
        return {
            "mode": "single_prompt",
            "prompt_id": prompt_id,
            "summary": {"accuracy": 0.0},
            "example_results": [{"example_id": task_examples[0]["example_id"], "prompt_id": prompt_id, "is_correct": False}],
        }

    monkeypatch.setattr(runner, "_run_prompt_on_examples", fake_score)
    selection_sequences = iter(["pool_001", "pool_002", "pool_002", "pool_001"])
    monkeypatch.setattr(
        runner,
        "_select_prompt_id",
        lambda example, selector="random", precomputed=None: next(selection_sequences),
    )

    result = runner.run_selector_eval([{"example_id": "ex-1"}, {"example_id": "ex-2"}])

    assert result["example_results"][0]["selected_prompt_ids"] == ["pool_001", "pool_002"]
    assert result["example_results"][1]["selected_prompt_ids"] == ["pool_002", "pool_001"]


def test_runner_stage_metadata_distinguishes_base_sft_and_grpo():
    eval_runner = load_eval_runner_module()

    base_runner = eval_runner.SoftPromptPoolEvalRunner(base_model_path="base-model", stage="base")
    sft_runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path="base-model",
        prompt_pool_checkpoint_path="/tmp/sft-checkpoint",
        stage="sft",
    )
    grpo_runner = eval_runner.SoftPromptPoolEvalRunner(
        base_model_path="base-model",
        prompt_pool_checkpoint_path="/tmp/grpo-checkpoint",
        stage="grpo",
    )

    assert base_runner.stage == "base"
    assert sft_runner.stage == "sft"
    assert grpo_runner.stage == "grpo"


def test_compare_stage_summaries_builds_one_comparison_object():
    eval_report = load_eval_report_module()

    stage_summaries = [
        {"stage": "base", "task": "gsm8k", "accuracy": 0.5},
        {"stage": "sft", "task": "gsm8k", "accuracy": 0.62},
        {"stage": "grpo", "task": "gsm8k", "accuracy": 0.68},
    ]

    comparison = eval_report.build_stage_comparison_summary(stage_summaries)

    assert comparison["task"] == "gsm8k"
    assert comparison["stages"]["base"]["accuracy"] == 0.5
    assert comparison["stages"]["sft"]["accuracy"] == 0.62
    assert comparison["stages"]["grpo"]["accuracy"] == 0.68


def test_compare_stage_summaries_reports_stage_order_and_best_stage():
    eval_report = load_eval_report_module()

    stage_summaries = [
        {"stage": "base", "task": "math", "accuracy": 0.3},
        {"stage": "sft", "task": "math", "accuracy": 0.45},
        {"stage": "grpo", "task": "math", "accuracy": 0.4},
    ]

    comparison = eval_report.build_stage_comparison_summary(stage_summaries)

    assert comparison["stage_order"] == ["base", "sft", "grpo"]
    assert comparison["best_stage"] == "sft"
