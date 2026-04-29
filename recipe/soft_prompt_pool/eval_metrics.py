import importlib.util
from pathlib import Path


def _load_answer_extraction_module():
    module_path = Path(__file__).resolve().parent / "answer_extraction.py"
    spec = importlib.util.spec_from_file_location("recipe.soft_prompt_pool.answer_extraction", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_answer_extraction = _load_answer_extraction_module()
extract_final_answer = _answer_extraction.extract_final_answer
normalize_answer = _answer_extraction.normalize_answer
grade_with_lighteval = _answer_extraction.grade_with_lighteval


def grade_exact_match(prediction, gold):
    if prediction is None:
        return False

    normalized_prediction = prediction.strip().rstrip(".")
    normalized_gold = gold.strip().rstrip(".")
    return normalized_prediction == normalized_gold


def _normalize_for_grading(text):
    return text.strip().rstrip(".")


def score_example(task_name, prediction_text, gold_answer):
    predicted_answer = extract_final_answer(task_name, prediction_text)
    lighteval_score = grade_with_lighteval(task_name, prediction_text, gold_answer)
    if lighteval_score is not None:
        return {
            "is_correct": lighteval_score,
            "predicted_answer": predicted_answer,
            "gold_answer": _normalize_for_grading(gold_answer),
            "is_parse_failed": predicted_answer is None,
            "judge_backend": "lighteval_math_scorer",
        }

    normalized_prediction = normalize_answer(task_name, predicted_answer) if predicted_answer is not None else ""
    normalized_gold = normalize_answer(task_name, gold_answer)

    return {
        "is_correct": grade_exact_match(normalized_prediction or None, normalized_gold),
        "predicted_answer": predicted_answer,
        "gold_answer": _normalize_for_grading(gold_answer),
        "is_parse_failed": predicted_answer is None,
        "judge_backend": "custom_exact_match",
    }


def _mean(values):
    if not values:
        return 0.0
    return sum(values) / len(values)


def _stderr(values):
    if len(values) < 2:
        return 0.0

    mean = _mean(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return (variance / len(values)) ** 0.5


def _std(values):
    if len(values) < 2:
        return 0.0

    mean = _mean(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return variance**0.5


def _compute_per_prompt_accuracy(example_results, prompt_key):
    per_prompt_results = {}
    for result in example_results:
        nested_results = result.get("rollout_results")
        if nested_results is not None:
            for nested_result in nested_results:
                prompt_id = nested_result.get(prompt_key)
                if prompt_id is None:
                    continue
                per_prompt_results.setdefault(prompt_id, []).append(bool(nested_result["is_correct"]))
            continue

        prompt_id = result.get(prompt_key)
        if prompt_id is None:
            continue
        per_prompt_results.setdefault(prompt_id, []).append(bool(result["is_correct"]))
    return {prompt_id: _mean(prompt_results) for prompt_id, prompt_results in per_prompt_results.items()}


def _count_prompt_ids(prompt_ids):
    counts = {}
    for prompt_id in prompt_ids:
        if prompt_id is None:
            continue
        counts[prompt_id] = counts.get(prompt_id, 0) + 1
    return counts


def _flatten_nested_results(example_results, field_name):
    flattened_results = []
    for result in example_results:
        flattened_results.extend(result.get(field_name, []))
    return flattened_results


def aggregate_results(example_results, mode):
    num_examples = len(example_results)

    if mode == "oracle":
        oracle_result_rows = _flatten_nested_results(example_results, "oracle_results")
        parse_fail_rate = _mean([bool(result.get("is_parse_failed", False)) for result in oracle_result_rows])
        avg_output_tokens = _mean([result.get("output_tokens", 0) for result in oracle_result_rows])
        oracle_correct = []
        oracle_avg_correct = []
        oracle_prompt_ids = []
        oracle_tie_count = 0
        winning_prompt_counts = {}
        for result in example_results:
            prompt_results = result.get("oracle_results", [])
            oracle_correct.append(any(prompt_result.get("is_correct", False) for prompt_result in prompt_results))
            oracle_avg_correct.append(_mean([bool(prompt_result.get("is_correct", False)) for prompt_result in prompt_results]))
            oracle_prompt_ids.append(result.get("oracle_prompt_id"))
            winning_prompt_ids = result.get("oracle_winning_prompt_ids", [])
            if len(winning_prompt_ids) > 1:
                oracle_tie_count += 1
            for prompt_id in winning_prompt_ids:
                winning_prompt_counts[prompt_id] = winning_prompt_counts.get(prompt_id, 0) + 1
        num_correct = sum(oracle_correct)
        return {
            "mode": mode,
            "num_examples": num_examples,
            "num_correct": num_correct,
            "accuracy": _mean(oracle_correct),
            "pass": _mean(oracle_correct),
            "avg": _mean(oracle_avg_correct),
            "pass_stderr": _stderr([float(value) for value in oracle_correct]),
            "avg_stderr": _stderr(oracle_avg_correct),
            "pass_std": _std([float(value) for value in oracle_correct]),
            "avg_std": _std(oracle_avg_correct),
            "parse_fail_rate": parse_fail_rate,
            "avg_output_tokens": avg_output_tokens,
            "oracle_prompt_distribution": _count_prompt_ids(oracle_prompt_ids),
            "oracle_winning_prompt_counts": winning_prompt_counts,
            "oracle_tie_count": oracle_tie_count,
        }

    rollout_result_rows = _flatten_nested_results(example_results, "rollout_results")
    metric_rows = rollout_result_rows if rollout_result_rows else example_results
    parse_fail_rate = _mean([bool(result.get("is_parse_failed", False)) for result in metric_rows])
    avg_output_tokens = _mean([result.get("output_tokens", 0) for result in metric_rows])
    pass_correct = [bool(result.get("pass_is_correct", result["is_correct"])) for result in example_results]
    avg_correct = [_mean([bool(rollout_result.get("is_correct", False)) for rollout_result in result["rollout_results"]])
                   if result.get("rollout_results") is not None
                   else float(bool(result["is_correct"]))
                   for result in example_results]
    num_correct = sum(pass_correct)
    summary = {
        "mode": mode,
        "num_examples": num_examples,
        "num_correct": num_correct,
        "accuracy": _mean(pass_correct),
        "pass": _mean(pass_correct),
        "avg": _mean(avg_correct),
        "pass_stderr": _stderr([float(value) for value in pass_correct]),
        "avg_stderr": _stderr(avg_correct),
        "pass_std": _std([float(value) for value in pass_correct]),
        "avg_std": _std(avg_correct),
        "parse_fail_rate": parse_fail_rate,
        "avg_output_tokens": avg_output_tokens,
    }

    if mode == "single_prompt":
        summary["per_prompt_accuracy"] = _compute_per_prompt_accuracy(example_results, "prompt_id")
    elif mode == "selector":
        summary["per_prompt_accuracy"] = _compute_per_prompt_accuracy(example_results, "selected_prompt")

    return summary


def compute_prompt_pool_summary(mode_to_summary):
    single_prompt_summary = mode_to_summary.get("single_prompt", {})
    per_prompt_accuracy = single_prompt_summary.get("per_prompt_accuracy", {})
    best_single_accuracy = max(per_prompt_accuracy.values()) if per_prompt_accuracy else 0.0

    selector_accuracy = mode_to_summary.get("selector", {}).get("accuracy", 0.0)
    oracle_accuracy = mode_to_summary.get("oracle", {}).get("accuracy", 0.0)

    return {
        "best_single_accuracy": best_single_accuracy,
        "selector_oracle_gap": round(oracle_accuracy - selector_accuracy, 10),
    }
