import argparse
import importlib.util
import json
import time
from pathlib import Path


def _load_local_module(filename, module_name):
    module_path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


DEFAULT_PASS_K_VALUES = [1, 2, 4, 8, 16, 32, 64, 128]

_eval_tasks = _load_local_module("eval_tasks.py", "recipe.soft_prompt_pool.eval_tasks")
_eval_runner = _load_local_module("eval_runner.py", "recipe.soft_prompt_pool.eval_runner")
_eval_metrics = _load_local_module("eval_metrics.py", "recipe.soft_prompt_pool.eval_metrics")
_eval_report = _load_local_module("eval_report.py", "recipe.soft_prompt_pool.eval_report")

load_task = _eval_tasks.load_task
SoftPromptPoolEvalRunner = _eval_runner.SoftPromptPoolEvalRunner
aggregate_results = _eval_metrics.aggregate_results
save_summary_json = _eval_report.save_summary_json
save_example_traces_jsonl = _eval_report.save_example_traces_jsonl


def build_parser():
    parser = argparse.ArgumentParser(description="Generate math500 rollout traces for later pass@K analysis.")
    parser.add_argument("--ckpt")
    parser.add_argument("--base_model_path")
    parser.add_argument("--prompt_pool_checkpoint")
    parser.add_argument("--prompt_ids")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--backend", default="vllm", choices=["hf", "vllm"])
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--repetition_penalty", type=float, default=1.1)
    parser.add_argument("--total_rollouts", type=int, default=128)
    parser.add_argument("--prompt_embedding_device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--vllm_rollout_chunk_size", type=int)
    parser.add_argument("--use_cache", action="store_true")
    return parser


def _parse_prompt_ids(prompt_ids):
    if prompt_ids is None:
        return None
    parsed = [prompt_id.strip() for prompt_id in prompt_ids.split(",") if prompt_id.strip()]
    return parsed or None


def _read_prompt_pool_manifest(checkpoint_dir):
    checkpoint_dir = Path(checkpoint_dir)
    return json.loads((checkpoint_dir / "manifest.json").read_text())


def _resolve_checkpoint(ckpt_path=None, base_model_path=None, prompt_pool_checkpoint=None, prompt_ids=None):
    if prompt_pool_checkpoint is not None:
        if base_model_path is None:
            raise ValueError("--base_model_path is required with --prompt_pool_checkpoint.")
        checkpoint_path = Path(prompt_pool_checkpoint)
        manifest = _read_prompt_pool_manifest(checkpoint_path)
        return {
            "checkpoint_kind": "prompt_pool",
            "base_model_path": base_model_path,
            "prompt_pool_checkpoint_path": str(checkpoint_path),
            "prompt_ids": prompt_ids or manifest["adapter_names"],
            "ckpt": str(checkpoint_path),
        }

    if ckpt_path is None:
        if base_model_path is None:
            raise ValueError("Either --ckpt or --base_model_path is required.")
        return {
            "checkpoint_kind": "base",
            "base_model_path": base_model_path,
            "prompt_pool_checkpoint_path": None,
            "prompt_ids": None,
            "ckpt": base_model_path,
        }

    ckpt_path = Path(ckpt_path)
    manifest_path = ckpt_path / "manifest.json"
    if manifest_path.is_file():
        manifest = _read_prompt_pool_manifest(ckpt_path)
        if not base_model_path:
            raise ValueError("Soft prompt checkpoints require --base_model_path.")
        resolved_prompt_ids = prompt_ids or manifest["adapter_names"]
        return {
            "checkpoint_kind": "prompt_pool",
            "base_model_path": base_model_path,
            "prompt_pool_checkpoint_path": str(ckpt_path),
            "prompt_ids": resolved_prompt_ids,
            "ckpt": str(ckpt_path),
        }

    resolved_base_model_path = str(ckpt_path if base_model_path is None else base_model_path)
    return {
        "checkpoint_kind": "base",
        "base_model_path": resolved_base_model_path,
        "prompt_pool_checkpoint_path": None,
        "prompt_ids": None,
        "ckpt": str(ckpt_path),
    }


def _load_task_slice(split, start_index, limit):
    task_examples = load_task("math500", split=split)
    if start_index:
        task_examples = task_examples[start_index:]
    if limit is not None:
        task_examples = task_examples[:limit]
    return task_examples


def _build_metadata(args, resolved_checkpoint, result):
    prompt_ids = resolved_checkpoint["prompt_ids"]
    metadata = {
        "task": "math500",
        "mode": result["mode"],
        "checkpoint_kind": resolved_checkpoint["checkpoint_kind"],
        "ckpt": resolved_checkpoint["ckpt"],
        "base_model_path": resolved_checkpoint["base_model_path"],
        "prompt_pool_checkpoint_path": resolved_checkpoint["prompt_pool_checkpoint_path"],
        "backend": args.backend,
        "judge_backend": "lighteval_math_scorer",
        "start_index": args.start_index,
        "limit": args.limit,
        "pass_k_values": DEFAULT_PASS_K_VALUES,
        "generation_config": {
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "repetition_penalty": args.repetition_penalty,
            "total_rollouts": args.total_rollouts,
            "prompt_embedding_device": args.prompt_embedding_device,
            "vllm_rollout_chunk_size": args.vllm_rollout_chunk_size,
        },
        "num_rollouts_per_example": args.total_rollouts,
    }
    if prompt_ids is not None:
        metadata["prompt_ids"] = prompt_ids
        metadata["rollouts_per_prompt"] = args.total_rollouts // len(prompt_ids)
    return metadata


def _build_summary(args, resolved_checkpoint, result):
    aggregate_mode = "single_prompt" if result["mode"] == "prompt_pool_rollout" else "base"
    summary = aggregate_results(result["example_results"], mode=aggregate_mode)
    summary.update(_build_metadata(args, resolved_checkpoint, result))
    return summary


def _build_runner(args, resolved_checkpoint):
    return SoftPromptPoolEvalRunner(
        base_model_path=resolved_checkpoint["base_model_path"],
        prompt_pool_checkpoint_path=resolved_checkpoint["prompt_pool_checkpoint_path"],
        backend=args.backend,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        num_rollouts_per_example=args.total_rollouts,
        show_progress=True,
        prompt_embedding_device=args.prompt_embedding_device,
        vllm_rollout_chunk_size=args.vllm_rollout_chunk_size,
    )


def _run_eval(args, task_examples, resolved_checkpoint):
    runner = _build_runner(args, resolved_checkpoint)
    if resolved_checkpoint["checkpoint_kind"] == "prompt_pool":
        prompt_ids = resolved_checkpoint["prompt_ids"]
        if args.backend != "vllm":
            raise ValueError("Soft prompt pass@K generation currently requires the vllm backend.")
        if args.total_rollouts % len(prompt_ids) != 0:
            raise ValueError("--total_rollouts must be divisible by the number of prompt ids.")
        rollouts_per_prompt = args.total_rollouts // len(prompt_ids)
        return runner.run_prompt_pool_rollout_eval(
            task_examples,
            prompt_ids=prompt_ids,
            rollouts_per_prompt=rollouts_per_prompt,
        )

    return runner.run_base_eval(task_examples)


def _load_cached_summary(output_dir):
    summary_path = output_dir / "summary.json"
    traces_path = output_dir / "traces.jsonl"
    if not summary_path.exists() or not traces_path.exists():
        return None

    print(f"Using cached eval output from {output_dir}", flush=True)
    return json.loads(summary_path.read_text())


def main(argv=None):
    args = build_parser().parse_args(argv)
    resolved_checkpoint = _resolve_checkpoint(
        ckpt_path=args.ckpt,
        base_model_path=args.base_model_path,
        prompt_pool_checkpoint=args.prompt_pool_checkpoint,
        prompt_ids=_parse_prompt_ids(args.prompt_ids),
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.use_cache:
        cached_summary = _load_cached_summary(output_dir)
        if cached_summary is not None:
            return

    task_examples = _load_task_slice(args.split, args.start_index, args.limit)
    start_time = time.perf_counter()
    result = _run_eval(args, task_examples, resolved_checkpoint)
    duration_seconds = time.perf_counter() - start_time
    summary = _build_summary(args, resolved_checkpoint, result)
    summary["duration_seconds"] = duration_seconds
    summary["seconds_per_example"] = duration_seconds / len(task_examples) if task_examples else 0.0

    save_summary_json(output_dir / "summary.json", summary)
    save_example_traces_jsonl(output_dir / "traces.jsonl", result["example_results"])


if __name__ == "__main__":
    main()
