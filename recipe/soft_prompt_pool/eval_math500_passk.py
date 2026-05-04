import argparse
import importlib.util
import json
from pathlib import Path


def _load_local_module(filename, module_name):
    module_path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


DEFAULT_PASS_K_VALUES = [1, 2, 4, 8, 16, 32, 64, 128]


def build_parser():
    parser = argparse.ArgumentParser(description="Generate math500 rollout traces for later pass@K analysis.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--base_model_path")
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
    return parser


def _parse_prompt_ids(prompt_ids):
    if prompt_ids is None:
        return None
    parsed = [prompt_id.strip() for prompt_id in prompt_ids.split(",") if prompt_id.strip()]
    return parsed or None


def _read_prompt_pool_manifest(checkpoint_dir):
    checkpoint_dir = Path(checkpoint_dir)
    return json.loads((checkpoint_dir / "manifest.json").read_text())


def _resolve_checkpoint(ckpt_path, base_model_path=None, prompt_ids=None):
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
        }

    return {
        "checkpoint_kind": "base",
        "base_model_path": str(ckpt_path if base_model_path is None else base_model_path),
        "prompt_pool_checkpoint_path": None,
        "prompt_ids": None,
    }


def _load_task_slice(split, start_index, limit):
    eval_tasks = _load_local_module("eval_tasks.py", "recipe.soft_prompt_pool.eval_tasks")
    load_task = eval_tasks.load_task
    task_examples = load_task("math500", split=split)
    if start_index:
        task_examples = task_examples[start_index:]
    if limit is not None:
        task_examples = task_examples[:limit]
    return task_examples


def _build_summary(args, resolved_checkpoint, result):
    eval_metrics = _load_local_module("eval_metrics.py", "recipe.soft_prompt_pool.eval_metrics")
    aggregate_results = eval_metrics.aggregate_results
    aggregate_mode = "single_prompt" if result["mode"] == "prompt_pool_rollout" else "base"
    summary = aggregate_results(result["example_results"], mode=aggregate_mode)
    summary.update(
        {
            "task": "math500",
            "mode": result["mode"],
            "checkpoint_kind": resolved_checkpoint["checkpoint_kind"],
            "ckpt": args.ckpt,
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
    )
    if resolved_checkpoint["prompt_ids"] is not None:
        summary["prompt_ids"] = resolved_checkpoint["prompt_ids"]
        summary["rollouts_per_prompt"] = args.total_rollouts // len(resolved_checkpoint["prompt_ids"])
    return summary


def _run_eval(args, task_examples, resolved_checkpoint):
    if resolved_checkpoint["checkpoint_kind"] == "prompt_pool":
        prompt_ids = resolved_checkpoint["prompt_ids"]
        if args.backend != "vllm":
            raise ValueError("Soft prompt pass@K generation currently requires the vllm backend.")
        if args.total_rollouts % len(prompt_ids) != 0:
            raise ValueError("--total_rollouts must be divisible by the number of prompt ids.")
        rollouts_per_prompt = args.total_rollouts // len(prompt_ids)
        eval_runner = _load_local_module("eval_runner.py", "recipe.soft_prompt_pool.eval_runner")
        SoftPromptPoolEvalRunner = eval_runner.SoftPromptPoolEvalRunner
        runner = SoftPromptPoolEvalRunner(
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
        return runner.run_prompt_pool_rollout_eval(
            task_examples,
            prompt_ids=prompt_ids,
            rollouts_per_prompt=rollouts_per_prompt,
        )

    eval_runner = _load_local_module("eval_runner.py", "recipe.soft_prompt_pool.eval_runner")
    SoftPromptPoolEvalRunner = eval_runner.SoftPromptPoolEvalRunner
    runner = SoftPromptPoolEvalRunner(
        base_model_path=resolved_checkpoint["base_model_path"],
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
    return runner.run_base_eval(task_examples)


def main(argv=None):
    args = build_parser().parse_args(argv)
    resolved_checkpoint = _resolve_checkpoint(
        args.ckpt,
        base_model_path=args.base_model_path,
        prompt_ids=_parse_prompt_ids(args.prompt_ids),
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    task_examples = _load_task_slice(args.split, args.start_index, args.limit)
    result = _run_eval(args, task_examples, resolved_checkpoint)
    summary = _build_summary(args, resolved_checkpoint, result)

    eval_report = _load_local_module("eval_report.py", "recipe.soft_prompt_pool.eval_report")
    save_summary_json = eval_report.save_summary_json
    save_example_traces_jsonl = eval_report.save_example_traces_jsonl
    save_summary_json(output_dir / "summary.json", summary)
    save_example_traces_jsonl(output_dir / "traces.jsonl", result["example_results"])


if __name__ == "__main__":
    main()
