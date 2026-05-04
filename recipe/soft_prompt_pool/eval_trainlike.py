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
    parser = argparse.ArgumentParser(description="Run single-process training-like soft prompt pool evaluation.")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["gsm8k", "math500"],
        choices=["gsm8k", "math", "math500", "minerva_math", "amc", "aime24", "aime25", "gpqa", "ifeval"],
    )
    parser.add_argument("--base_model_path", required=True)
    parser.add_argument("--prompt_pool_checkpoint", required=True)
    parser.add_argument("--prompt_ids", default="pool_001,pool_002")
    parser.add_argument("--rollouts_per_prompt", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--repetition_penalty", type=float, default=1.1)
    parser.add_argument("--use_cache", action="store_true")
    return parser


def _parse_prompt_ids(prompt_ids):
    return [prompt_id.strip() for prompt_id in prompt_ids.split(",") if prompt_id.strip()]


def _load_task_slice(task_name, split, start_index, limit):
    task_examples = load_task(task_name, split=split)
    if start_index:
        task_examples = task_examples[start_index:]
    if limit is not None:
        task_examples = task_examples[:limit]
    return task_examples


def _build_metadata(args, task_name, prompt_ids):
    if task_name in {"amc", "gpqa"}:
        judge_backend = "custom_exact_match"
    elif task_name == "ifeval":
        judge_backend = "ifeval_instruction_registry"
    else:
        judge_backend = "lighteval_math_scorer"
    return {
        "task": task_name,
        "mode": "prompt_pool_rollout",
        "base_model_path": args.base_model_path,
        "prompt_pool_checkpoint_path": args.prompt_pool_checkpoint,
        "backend": "vllm",
        "judge_backend": judge_backend,
        "prompt_ids": prompt_ids,
        "rollouts_per_prompt": args.rollouts_per_prompt,
        "num_rollouts_per_example": len(prompt_ids) * args.rollouts_per_prompt,
        "start_index": args.start_index,
        "limit": args.limit,
        "generation_config": {
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "repetition_penalty": args.repetition_penalty,
            "rollouts_per_prompt": args.rollouts_per_prompt,
        },
    }


def _load_cached_summary(output_dir, task_name):
    task_output_dir = output_dir / task_name
    summary_path = task_output_dir / "summary.json"
    traces_path = task_output_dir / "traces.jsonl"
    if not summary_path.exists() or not traces_path.exists():
        return None

    print(f"Using cached eval output from {task_output_dir}", flush=True)
    return json.loads(summary_path.read_text())


def _run_task(runner, task_name, task_examples, args, prompt_ids, output_dir):
    start_time = time.perf_counter()
    result = runner.run_prompt_pool_rollout_eval(
        task_examples,
        prompt_ids=prompt_ids,
        rollouts_per_prompt=args.rollouts_per_prompt,
    )
    duration_seconds = time.perf_counter() - start_time
    summary = aggregate_results(result["example_results"], mode="single_prompt")
    summary.update(_build_metadata(args, task_name, prompt_ids))
    summary["duration_seconds"] = duration_seconds
    summary["seconds_per_example"] = duration_seconds / len(task_examples) if task_examples else 0.0
    save_summary_json(output_dir / task_name / "summary.json", summary)
    save_example_traces_jsonl(output_dir / task_name / "traces.jsonl", result["example_results"])
    return summary


def main(argv=None):
    args = build_parser().parse_args(argv)
    prompt_ids = _parse_prompt_ids(args.prompt_ids)
    if not prompt_ids:
        raise ValueError("--prompt_ids must contain at least one prompt id")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    runner = SoftPromptPoolEvalRunner(
        base_model_path=args.base_model_path,
        prompt_pool_checkpoint_path=args.prompt_pool_checkpoint,
        backend="vllm",
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        num_rollouts_per_example=len(prompt_ids) * args.rollouts_per_prompt,
    )

    summaries = []
    for task_name in args.tasks:
        if args.use_cache:
            cached_summary = _load_cached_summary(output_dir, task_name)
            if cached_summary is not None:
                summaries.append(cached_summary)
                continue

        print(f"Running {task_name} with {len(prompt_ids)} prompts x {args.rollouts_per_prompt} rollouts", flush=True)
        task_examples = _load_task_slice(task_name, args.split, args.start_index, args.limit)
        summaries.append(_run_task(runner, task_name, task_examples, args, prompt_ids, output_dir))

    combined_summary = {
        "tasks": args.tasks,
        "task_summaries": {summary["task"]: summary for summary in summaries},
    }
    (output_dir / "summary.json").write_text(json.dumps(combined_summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
