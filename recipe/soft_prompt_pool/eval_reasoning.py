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
compute_prompt_pool_summary = _eval_metrics.compute_prompt_pool_summary
save_summary_json = _eval_report.save_summary_json
save_example_traces_jsonl = _eval_report.save_example_traces_jsonl


def build_parser():
    parser = argparse.ArgumentParser(description="Run recipe-local soft prompt pool reasoning evaluation.")
    parser.add_argument(
        "--task",
        required=True,
        choices=["gsm8k", "math", "math500", "minerva_math", "amc", "aime24", "aime25", "gpqa", "ifeval"],
    )
    parser.add_argument("--mode", required=True, choices=["base", "single_prompt", "best_single", "selector", "oracle"])
    parser.add_argument("--base_model_path", required=True)
    parser.add_argument("--prompt_pool_checkpoint")
    parser.add_argument("--prompt_id")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--backend", default="hf", choices=["hf", "vllm"])
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--repetition_penalty", type=float, default=1.1)
    parser.add_argument("--num_rollouts_per_example", type=int, default=8)
    parser.add_argument("--selector", default="random")
    parser.add_argument("--precomputed_prompt_ids_jsonl")
    parser.add_argument("--use_cache", action="store_true")
    return parser


def _build_metadata(args):
    if args.task in {"amc", "gpqa"}:
        judge_backend = "custom_exact_match"
    elif args.task == "ifeval":
        judge_backend = "ifeval_instruction_registry"
    else:
        judge_backend = "lighteval_math_scorer"
    return {
        "task": args.task,
        "mode": args.mode,
        "base_model_path": args.base_model_path,
        "prompt_pool_checkpoint_path": args.prompt_pool_checkpoint,
        "backend": args.backend,
        "judge_backend": judge_backend,
        "selector": args.selector if args.mode == "selector" else None,
        "precomputed_prompt_ids_jsonl": args.precomputed_prompt_ids_jsonl,
        "start_index": args.start_index,
        "limit": args.limit,
        "generation_config": {
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "repetition_penalty": args.repetition_penalty,
            "num_rollouts_per_example": args.num_rollouts_per_example,
        },
    }


def _load_precomputed_prompt_ids(path):
    if path is None:
        return None

    prompt_ids = {}
    with Path(path).open() as handle:
        for line in handle:
            record = json.loads(line)
            prompt_ids[record["example_id"]] = record.get("oracle_prompt_id")
    return prompt_ids


def _dispatch_mode(runner, task_examples, args):
    if args.mode == "base":
        return runner.run_mode("base", task_examples=task_examples)
    if args.mode == "single_prompt":
        if args.prompt_id is None:
            raise ValueError("--prompt_id is required for single_prompt mode")
        return runner.run_single_prompt_eval(task_examples, prompt_id=args.prompt_id)
    if args.mode == "best_single":
        return runner.run_best_single_eval(task_examples)
    if args.mode == "selector":
        precomputed = _load_precomputed_prompt_ids(args.precomputed_prompt_ids_jsonl)
        return runner.run_selector_eval(task_examples, selector=args.selector, precomputed=precomputed)
    if args.mode == "oracle":
        return runner.run_oracle_eval(task_examples)
    raise ValueError(f"Unsupported mode: {args.mode}")


def _build_summary(result, args):
    metadata = _build_metadata(args)
    if args.mode in {"base", "single_prompt", "selector", "oracle"}:
        summary = aggregate_results(result.get("example_results", []), mode=args.mode)
        summary.update(metadata)
        return summary

    if args.mode == "best_single":
        summary = {
            "mode": "best_single",
            "best_prompt_id": result.get("best_prompt_id"),
            "best_accuracy": result.get("best_accuracy", 0.0),
        }
        summary.update(compute_prompt_pool_summary({"single_prompt": {"per_prompt_accuracy": {
            prompt_id: prompt_result.get("summary", {}).get("accuracy", 0.0)
            for prompt_id, prompt_result in result.get("per_prompt_results", {}).items()
        }}}))
        summary.update(metadata)
        return summary

    summary = dict(result)
    summary.update(metadata)
    return summary


def _extract_traces(result, args):
    if args.mode in {"base", "single_prompt", "selector", "oracle"}:
        return result.get("example_results", [])
    if args.mode == "best_single":
        traces = []
        for prompt_id, prompt_result in result.get("per_prompt_results", {}).items():
            traces.append({"prompt_id": prompt_id, "result": prompt_result})
        return traces
    return []


def _load_cached_summary(output_dir):
    summary_path = output_dir / "summary.json"
    traces_path = output_dir / "traces.jsonl"
    if not summary_path.exists() or not traces_path.exists():
        return None

    print(f"Using cached eval output from {output_dir}", flush=True)
    return json.loads(summary_path.read_text())


def main(argv=None):
    args = build_parser().parse_args(argv)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.use_cache:
        cached_summary = _load_cached_summary(output_dir)
        if cached_summary is not None:
            return

    task_examples = load_task(args.task, split=args.split)
    if args.start_index:
        task_examples = task_examples[args.start_index :]
    if args.limit is not None:
        task_examples = task_examples[: args.limit]
    runner = SoftPromptPoolEvalRunner(
        base_model_path=args.base_model_path,
        prompt_pool_checkpoint_path=args.prompt_pool_checkpoint,
        backend=args.backend,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        num_rollouts_per_example=args.num_rollouts_per_example,
    )
    start_time = time.perf_counter()
    result = _dispatch_mode(runner, task_examples, args)
    duration_seconds = time.perf_counter() - start_time

    summary = _build_summary(result, args)
    summary["duration_seconds"] = duration_seconds
    summary["seconds_per_example"] = duration_seconds / len(task_examples) if task_examples else 0.0
    traces = _extract_traces(result, args)

    save_summary_json(output_dir / "summary.json", summary)
    save_example_traces_jsonl(output_dir / "traces.jsonl", traces)


if __name__ == "__main__":
    main()
