import argparse
import json
from pathlib import Path


DEFAULT_PASS_K_VALUES = [1, 2, 4, 8, 16, 32, 64, 128]


def build_parser():
    parser = argparse.ArgumentParser(description="Compute pass@K and avg@K from saved rollout traces without regenerating outputs.")
    parser.add_argument("--traces_jsonl", required=True)
    parser.add_argument("--summary_json")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--pass_k_values", default="1,2,4,8,16,32,64,128")
    return parser


def _parse_pass_k_values(raw_values):
    values = []
    for raw_value in raw_values.split(","):
        raw_value = raw_value.strip()
        if not raw_value:
            continue
        value = int(raw_value)
        if value <= 0:
            raise ValueError("pass@K values must be positive integers.")
        values.append(value)
    if not values:
        raise ValueError("At least one pass@K value is required.")
    return sorted(set(values))


def _load_traces(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle]


def _compute_pass_at_k(example_results, pass_k_values):
    pass_at_k = {}
    num_examples = len(example_results)
    for k in pass_k_values:
        if num_examples == 0:
            pass_at_k[f"pass@{k}"] = 0.0
            continue
        num_correct = 0
        for result in example_results:
            rollout_results = result.get("rollout_results", [])
            if any(bool(rollout_result.get("is_correct", False)) for rollout_result in rollout_results[:k]):
                num_correct += 1
        pass_at_k[f"pass@{k}"] = num_correct / num_examples
    return pass_at_k


def _compute_avg_at_k(example_results, pass_k_values):
    avg_at_k = {}
    num_examples = len(example_results)
    for k in pass_k_values:
        if num_examples == 0:
            avg_at_k[f"avg@{k}"] = 0.0
            continue
        example_avgs = []
        for result in example_results:
            rollout_results = result.get("rollout_results", [])[:k]
            if rollout_results:
                example_avgs.append(
                    sum(bool(rollout_result.get("is_correct", False)) for rollout_result in rollout_results)
                    / len(rollout_results)
                )
            else:
                example_avgs.append(0.0)
        avg_at_k[f"avg@{k}"] = sum(example_avgs) / num_examples
    return avg_at_k


def _build_output(traces_path, summary_path, example_results, pass_k_values):
    output = {
        "traces_jsonl": str(traces_path),
        "summary_json": str(summary_path) if summary_path is not None else None,
        "num_examples": len(example_results),
        "pass_k_values": pass_k_values,
        "pass_k": _compute_pass_at_k(example_results, pass_k_values),
        "avg_k": _compute_avg_at_k(example_results, pass_k_values),
    }
    if summary_path is not None and Path(summary_path).is_file():
        source_summary = json.loads(Path(summary_path).read_text())
        for key in (
            "task",
            "mode",
            "checkpoint_kind",
            "ckpt",
            "base_model_path",
            "prompt_pool_checkpoint_path",
            "backend",
            "num_rollouts_per_example",
            "prompt_ids",
            "rollouts_per_prompt",
        ):
            if key in source_summary:
                output[key] = source_summary[key]
    return output


def main(argv=None):
    args = build_parser().parse_args(argv)
    pass_k_values = _parse_pass_k_values(args.pass_k_values)
    example_results = _load_traces(args.traces_jsonl)
    output = _build_output(args.traces_jsonl, args.summary_json, example_results, pass_k_values)

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
