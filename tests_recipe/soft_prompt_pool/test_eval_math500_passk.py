import importlib.util
from pathlib import Path


def load_eval_math500_passk_module():
    module_path = Path(__file__).resolve().parents[2] / "recipe" / "soft_prompt_pool" / "eval_math500_passk.py"
    spec = importlib.util.spec_from_file_location("tests_recipe.soft_prompt_pool.eval_math500_passk", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_resolve_checkpoint_treats_plain_path_as_base_checkpoint(tmp_path):
    eval_math500_passk = load_eval_math500_passk_module()

    model_dir = tmp_path / "base-model"
    model_dir.mkdir()

    resolved = eval_math500_passk._resolve_checkpoint(model_dir)

    assert resolved["checkpoint_kind"] == "base"
    assert resolved["base_model_path"] == str(model_dir)
    assert resolved["prompt_pool_checkpoint_path"] is None
    assert resolved["prompt_ids"] is None


def test_resolve_checkpoint_requires_explicit_base_model_for_prompt_pool(tmp_path):
    eval_math500_passk = load_eval_math500_passk_module()

    checkpoint_dir = tmp_path / "prompt-pool"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "manifest.json").write_text(
        '{\n'
        '  "adapter_names": ["pool_001", "pool_002"],\n'
        '  "base_model_name_or_path": "/models/base"\n'
        '}\n'
    )

    try:
        eval_math500_passk._resolve_checkpoint(checkpoint_dir)
    except ValueError as error:
        assert "--base_model_path" in str(error)
    else:
        raise AssertionError("Expected missing base model path to raise ValueError")


def test_resolve_checkpoint_reads_prompt_pool_manifest_prompt_ids(tmp_path):
    eval_math500_passk = load_eval_math500_passk_module()

    checkpoint_dir = tmp_path / "prompt-pool"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "manifest.json").write_text(
        '{\n'
        '  "adapter_names": ["pool_001", "pool_002"],\n'
        '  "base_model_name_or_path": "/models/base"\n'
        '}\n'
    )

    resolved = eval_math500_passk._resolve_checkpoint(checkpoint_dir, base_model_path="/models/explicit")

    assert resolved["checkpoint_kind"] == "prompt_pool"
    assert resolved["base_model_path"] == "/models/explicit"
    assert resolved["prompt_pool_checkpoint_path"] == str(checkpoint_dir)
    assert resolved["prompt_ids"] == ["pool_001", "pool_002"]
    assert resolved["ckpt"] == str(checkpoint_dir)


def test_resolve_checkpoint_accepts_explicit_prompt_pool_checkpoint(tmp_path):
    eval_math500_passk = load_eval_math500_passk_module()

    checkpoint_dir = tmp_path / "prompt-pool"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "manifest.json").write_text(
        '{\n'
        '  "adapter_names": ["pool_001", "pool_002"],\n'
        '  "base_model_name_or_path": "/models/base"\n'
        '}\n'
    )

    resolved = eval_math500_passk._resolve_checkpoint(
        base_model_path="/models/base",
        prompt_pool_checkpoint=checkpoint_dir,
        prompt_ids=["pool_002"],
    )

    assert resolved["checkpoint_kind"] == "prompt_pool"
    assert resolved["base_model_path"] == "/models/base"
    assert resolved["prompt_pool_checkpoint_path"] == str(checkpoint_dir)
    assert resolved["prompt_ids"] == ["pool_002"]
    assert resolved["ckpt"] == str(checkpoint_dir)


def test_resolve_checkpoint_accepts_base_model_path_without_ckpt():
    eval_math500_passk = load_eval_math500_passk_module()

    resolved = eval_math500_passk._resolve_checkpoint(base_model_path="/models/base")

    assert resolved["checkpoint_kind"] == "base"
    assert resolved["base_model_path"] == "/models/base"
    assert resolved["prompt_pool_checkpoint_path"] is None
    assert resolved["prompt_ids"] is None
    assert resolved["ckpt"] == "/models/base"


def test_run_eval_rejects_non_divisible_soft_prompt_rollout_count(tmp_path):
    eval_math500_passk = load_eval_math500_passk_module()

    args = eval_math500_passk.build_parser().parse_args(
        [
            "--ckpt",
            str(tmp_path / "unused"),
            "--output_dir",
            str(tmp_path / "out"),
            "--total_rollouts",
            "5",
        ]
    )
    resolved = {
        "checkpoint_kind": "prompt_pool",
        "base_model_path": "/models/base",
        "prompt_pool_checkpoint_path": str(tmp_path / "pool"),
        "prompt_ids": ["pool_001", "pool_002"],
    }

    try:
        eval_math500_passk._run_eval(args, task_examples=[], resolved_checkpoint=resolved)
    except ValueError as error:
        assert "divisible" in str(error)
    else:
        raise AssertionError("Expected non-divisible rollout count to raise ValueError")


def test_run_eval_enables_generation_progress_bar_for_base_eval(tmp_path, monkeypatch):
    eval_math500_passk = load_eval_math500_passk_module()

    captured = {}

    class FakeRunner:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def run_base_eval(self, task_examples):
            captured["task_examples"] = task_examples
            return {"mode": "base", "example_results": []}

    monkeypatch.setattr(eval_math500_passk, "SoftPromptPoolEvalRunner", FakeRunner)

    args = eval_math500_passk.build_parser().parse_args(
        [
            "--ckpt",
            str(tmp_path / "base-model"),
            "--output_dir",
            str(tmp_path / "out"),
        ]
    )
    resolved = {
        "checkpoint_kind": "base",
        "base_model_path": str(tmp_path / "base-model"),
        "prompt_pool_checkpoint_path": None,
        "prompt_ids": None,
    }

    result = eval_math500_passk._run_eval(args, task_examples=[{"example_id": "x"}], resolved_checkpoint=resolved)

    assert captured["kwargs"]["show_progress"] is True
    assert captured["kwargs"]["prompt_embedding_device"] == "cpu"
    assert result["mode"] == "base"


def test_run_eval_passes_prompt_embedding_device_for_soft_prompt_eval(tmp_path, monkeypatch):
    eval_math500_passk = load_eval_math500_passk_module()

    captured = {}

    class FakeRunner:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

        def run_prompt_pool_rollout_eval(self, task_examples, prompt_ids, rollouts_per_prompt):
            captured["prompt_ids"] = prompt_ids
            captured["rollouts_per_prompt"] = rollouts_per_prompt
            return {"mode": "prompt_pool_rollout", "example_results": []}

    monkeypatch.setattr(eval_math500_passk, "SoftPromptPoolEvalRunner", FakeRunner)

    args = eval_math500_passk.build_parser().parse_args(
        [
            "--ckpt",
            str(tmp_path / "prompt-pool"),
            "--base_model_path",
            "/models/base",
            "--output_dir",
            str(tmp_path / "out"),
            "--total_rollouts",
            "4",
            "--prompt_embedding_device",
            "cuda",
            "--vllm_rollout_chunk_size",
            "8",
        ]
    )
    resolved = {
        "checkpoint_kind": "prompt_pool",
        "base_model_path": "/models/base",
        "prompt_pool_checkpoint_path": str(tmp_path / "pool"),
        "prompt_ids": ["pool_001", "pool_002"],
    }

    result = eval_math500_passk._run_eval(args, task_examples=[{"example_id": "x"}], resolved_checkpoint=resolved)

    assert captured["kwargs"]["prompt_embedding_device"] == "cuda"
    assert captured["kwargs"]["vllm_rollout_chunk_size"] == 8
    assert captured["kwargs"]["show_progress"] is True
    assert captured["prompt_ids"] == ["pool_001", "pool_002"]
    assert captured["rollouts_per_prompt"] == 2
    assert result["mode"] == "prompt_pool_rollout"


def test_load_cached_summary_requires_summary_and_traces(tmp_path):
    eval_math500_passk = load_eval_math500_passk_module()
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "summary.json").write_text('{"accuracy": 1.0}\n')

    assert eval_math500_passk._load_cached_summary(output_dir) is None

    (output_dir / "traces.jsonl").write_text("{}\n")

    assert eval_math500_passk._load_cached_summary(output_dir) == {"accuracy": 1.0}
