import importlib.util
import json
import math
from pathlib import Path


def load_module(path_str, module_name):
    module_path = Path(__file__).resolve().parents[2] / path_str
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_answer_extraction_module():
    return load_module("recipe/soft_prompt_pool/answer_extraction.py", "tests_recipe.soft_prompt_pool.answer_extraction")


def load_eval_metrics_module():
    return load_module("recipe/soft_prompt_pool/eval_metrics.py", "tests_recipe.soft_prompt_pool.eval_metrics")


def load_gsm8k_regression_cases():
    fixture_path = Path(__file__).resolve().parent / "fixtures" / "gsm8k_regression_cases.json"
    return json.loads(fixture_path.read_text())


def test_grade_exact_match_accepts_identical_normalized_answers():
    eval_metrics = load_eval_metrics_module()

    assert eval_metrics.grade_exact_match("42", "42")


def test_grade_exact_match_marks_unparseable_predictions_incorrect():
    eval_metrics = load_eval_metrics_module()

    assert not eval_metrics.grade_exact_match(None, "42")


def test_grade_exact_match_treats_42_and_42_period_as_equal():
    eval_metrics = load_eval_metrics_module()

    assert eval_metrics.grade_exact_match("42.", "42")


def test_score_example_marks_parse_failures(monkeypatch):
    answer_extraction = load_answer_extraction_module()
    eval_metrics = load_eval_metrics_module()

    monkeypatch.setattr(answer_extraction, "extract_final_answer", lambda task_name, text: None)
    monkeypatch.setattr(answer_extraction, "normalize_answer", lambda task_name, text: "")
    monkeypatch.setattr(eval_metrics, "extract_final_answer", answer_extraction.extract_final_answer)
    monkeypatch.setattr(eval_metrics, "normalize_answer", answer_extraction.normalize_answer)

    result = eval_metrics.score_example("gsm8k", "nonsense output", "42")

    assert result["is_correct"] is False
    assert result["predicted_answer"] is None
    assert result["gold_answer"] == "42"
    assert result["is_parse_failed"] is True


def test_score_example_accepts_benchmark_aligned_extraction_output(monkeypatch):
    answer_extraction = load_answer_extraction_module()
    eval_metrics = load_eval_metrics_module()

    monkeypatch.setattr(answer_extraction, "extract_final_answer", lambda task_name, text: "42")
    monkeypatch.setattr(answer_extraction, "normalize_answer", lambda task_name, text: text.strip().rstrip("."))
    monkeypatch.setattr(eval_metrics, "extract_final_answer", answer_extraction.extract_final_answer)
    monkeypatch.setattr(eval_metrics, "normalize_answer", answer_extraction.normalize_answer)

    result = eval_metrics.score_example("gsm8k", "benchmark parser output", "42")

    assert result["is_correct"] is True
    assert result["predicted_answer"] == "42"
    assert result["gold_answer"] == "42"
    assert result["is_parse_failed"] is False


def test_score_example_grades_gsm8k_benchmark_style_response_correctly():
    eval_metrics = load_eval_metrics_module()

    result = eval_metrics.score_example(
        "gsm8k",
        "Reasoning steps...\nThe answer is 1,234.",
        "1,234",
    )

    assert result["is_correct"] is True
    assert result["predicted_answer"] == "1,234"
    assert result["is_parse_failed"] is False


def test_score_example_grades_math_benchmark_style_response_correctly():
    eval_metrics = load_eval_metrics_module()

    result = eval_metrics.score_example(
        "math",
        "Final Answer: The final answer is $24$. I hope it is correct.",
        "$24$",
    )

    assert result["is_correct"] is True
    assert result["predicted_answer"] == "$24$"
    assert result["is_parse_failed"] is False


def test_score_example_grades_amc_answer_letter_correctly():
    eval_metrics = load_eval_metrics_module()

    result = eval_metrics.score_example(
        "amc",
        "Reasoning steps...\nAnswer: E",
        "E",
    )

    assert result["is_correct"] is True
    assert result["predicted_answer"] == "E"
    assert result["is_parse_failed"] is False


def test_score_example_grades_gpqa_answer_letter_correctly():
    eval_metrics = load_eval_metrics_module()

    result = eval_metrics.score_example(
        "gpqa",
        "Reasoning steps...\nAnswer: C",
        "C",
    )

    assert result["is_correct"] is True
    assert result["predicted_answer"] == "C"
    assert result["is_parse_failed"] is False


def test_score_example_marks_gpqa_wrong_letter_incorrect():
    eval_metrics = load_eval_metrics_module()

    result = eval_metrics.score_example(
        "gpqa",
        "Reasoning steps...\nAnswer: A",
        "C",
    )

    assert result["is_correct"] is False
    assert result["predicted_answer"] == "A"
    assert result["is_parse_failed"] is False


def test_score_example_marks_gpqa_unstructured_text_as_parse_failure():
    eval_metrics = load_eval_metrics_module()

    result = eval_metrics.score_example(
        "gpqa",
        "This response never states a final answer clearly.",
        "C",
    )

    assert result["is_correct"] is False
    assert result["predicted_answer"] is None
    assert result["is_parse_failed"] is True


def test_score_example_surfaces_parse_failures_explicitly_for_unstructured_text():
    eval_metrics = load_eval_metrics_module()

    result = eval_metrics.score_example(
        "math",
        "This response never states a final answer clearly.",
        "\\boxed{17}",
    )

    assert result["is_correct"] is False
    assert result["predicted_answer"] is None
    assert result["is_parse_failed"] is True


def test_metrics_layer_consumes_extracted_answers_without_task_specific_patches(monkeypatch):
    answer_extraction = load_answer_extraction_module()
    eval_metrics = load_eval_metrics_module()

    monkeypatch.setattr(answer_extraction, "extract_final_answer", lambda task_name, text: "$24$")
    monkeypatch.setattr(eval_metrics, "extract_final_answer", answer_extraction.extract_final_answer)

    result = eval_metrics.score_example("math", "unused", "$24$.")

    assert result["is_correct"] is True
    assert result["gold_answer"] == "$24$"


def test_score_example_delegates_ifeval_to_task_side_scorer(monkeypatch):
    eval_metrics = load_eval_metrics_module()
    captured = {}

    def fake_score_ifeval_response(prompt, response, instruction_id_list, kwargs_list):
        captured["prompt"] = prompt
        captured["response"] = response
        captured["instruction_id_list"] = instruction_id_list
        captured["kwargs_list"] = kwargs_list
        return {
            "is_correct": 1,
            "predicted_answer": response,
            "gold_answer": "",
            "is_parse_failed": False,
            "judge_backend": "ifeval_test_backend",
            "prompt_level_strict_acc": 1,
            "inst_level_strict_acc": [True],
            "prompt_level_loose_acc": 1,
            "inst_level_loose_acc": [True],
            "num_instructions": 1,
        }

    monkeypatch.setattr(eval_metrics, "score_ifeval_response", fake_score_ifeval_response)

    example = {
        "question": "Write exactly three words about cats.",
        "metadata": {
            "instruction_id_list": ["length_constraints:number_words"],
            "kwargs": [{"relation": "equal to", "num_words": 3}],
        },
    }
    result = eval_metrics.score_example("ifeval", "cats are great", "", example=example)

    assert captured == {
        "prompt": "Write exactly three words about cats.",
        "response": "cats are great",
        "instruction_id_list": ["length_constraints:number_words"],
        "kwargs_list": [{"relation": "equal to", "num_words": 3}],
    }
    assert result["judge_backend"] == "ifeval_test_backend"
    assert result["prompt_level_strict_acc"] == 1


def test_aggregate_results_base_mode():
    eval_metrics = load_eval_metrics_module()

    example_results = [
        {
            "is_correct": True,
            "pass_is_correct": True,
            "rollout_results": [
                {"is_correct": True, "is_parse_failed": False, "output_tokens": 5},
                {"is_correct": False, "is_parse_failed": True, "output_tokens": 7},
            ],
        },
        {
            "is_correct": True,
            "pass_is_correct": True,
            "rollout_results": [
                {"is_correct": True, "is_parse_failed": False, "output_tokens": 6},
                {"is_correct": True, "is_parse_failed": False, "output_tokens": 8},
            ],
        },
        {
            "is_correct": False,
            "pass_is_correct": False,
            "rollout_results": [
                {"is_correct": False, "is_parse_failed": False, "output_tokens": 4},
                {"is_correct": False, "is_parse_failed": False, "output_tokens": 6},
            ],
        },
    ]

    summary = eval_metrics.aggregate_results(example_results, mode="base")

    assert summary["mode"] == "base"
    assert summary["num_examples"] == 3
    assert summary["num_correct"] == 2
    assert summary["accuracy"] == 2 / 3
    assert summary["pass"] == 2 / 3
    assert summary["avg"] == 3 / 6
    assert math.isclose(summary["pass_stderr"], 1 / 3)
    assert math.isclose(summary["avg_stderr"], math.sqrt(1 / 12))
    assert math.isclose(summary["pass_std"], math.sqrt(1 / 3))
    assert math.isclose(summary["avg_std"], 0.5)
    assert summary["parse_fail_rate"] == 1 / 6
    assert summary["avg_output_tokens"] == 6.0


def test_aggregate_results_base_mode_for_ifeval_rollouts():
    eval_metrics = load_eval_metrics_module()

    example_results = [
        {
            "is_correct": True,
            "pass_is_correct": True,
            "rollout_results": [
                {
                    "is_correct": 1,
                    "is_parse_failed": False,
                    "output_tokens": 5,
                    "prompt_level_strict_acc": 1,
                    "inst_level_strict_acc": [True, False],
                    "prompt_level_loose_acc": 1,
                    "inst_level_loose_acc": [True, True],
                },
                {
                    "is_correct": 0,
                    "is_parse_failed": False,
                    "output_tokens": 7,
                    "prompt_level_strict_acc": 0,
                    "inst_level_strict_acc": [False, False],
                    "prompt_level_loose_acc": 1,
                    "inst_level_loose_acc": [True, True],
                },
            ],
        },
        {
            "is_correct": False,
            "pass_is_correct": False,
            "rollout_results": [
                {
                    "is_correct": 0,
                    "is_parse_failed": False,
                    "output_tokens": 6,
                    "prompt_level_strict_acc": 0,
                    "inst_level_strict_acc": [False, True],
                    "prompt_level_loose_acc": 0,
                    "inst_level_loose_acc": [False, True],
                }
            ],
        },
    ]

    summary = eval_metrics.aggregate_results(example_results, mode="base")

    assert summary["prompt_level_strict_acc"] == 1 / 3
    assert summary["inst_level_strict_acc"] == 2 / 6
    assert summary["prompt_level_loose_acc"] == 2 / 3
    assert summary["inst_level_loose_acc"] == 5 / 6


def test_aggregate_results_single_prompt_mode_tracks_prompt_accuracy():
    eval_metrics = load_eval_metrics_module()

    example_results = [
        {"is_correct": True, "is_parse_failed": False, "prompt_id": "pool_001", "output_tokens": 4},
        {"is_correct": False, "is_parse_failed": False, "prompt_id": "pool_001", "output_tokens": 5},
        {"is_correct": True, "is_parse_failed": False, "prompt_id": "pool_002", "output_tokens": 6},
    ]

    summary = eval_metrics.aggregate_results(example_results, mode="single_prompt")

    assert summary["per_prompt_accuracy"] == {"pool_001": 0.5, "pool_002": 1.0}


def test_aggregate_results_selector_mode_tracks_prompt_accuracy():
    eval_metrics = load_eval_metrics_module()

    example_results = [
        {
            "is_correct": True,
            "pass_is_correct": True,
            "rollout_results": [
                {"is_correct": True, "is_parse_failed": False, "selected_prompt": "pool_001", "output_tokens": 4},
                {"is_correct": False, "is_parse_failed": False, "selected_prompt": "pool_002", "output_tokens": 5},
            ],
        },
        {
            "is_correct": False,
            "pass_is_correct": False,
            "rollout_results": [
                {"is_correct": False, "is_parse_failed": True, "selected_prompt": "pool_002", "output_tokens": 8},
                {"is_correct": False, "is_parse_failed": False, "selected_prompt": "pool_001", "output_tokens": 6},
            ],
        },
    ]

    summary = eval_metrics.aggregate_results(example_results, mode="selector")

    assert summary["accuracy"] == 0.5
    assert summary["pass"] == 0.5
    assert summary["avg"] == 0.25
    assert summary["pass_stderr"] == 0.5
    assert summary["avg_stderr"] == 0.25
    assert math.isclose(summary["pass_std"], math.sqrt(0.5))
    assert math.isclose(summary["avg_std"], math.sqrt(0.125))
    assert summary["per_prompt_accuracy"] == {"pool_001": 0.5, "pool_002": 0.0}


def test_aggregate_results_oracle_mode_counts_any_correct_prompt():
    eval_metrics = load_eval_metrics_module()

    example_results = [
        {
            "oracle_results": [
                {"prompt_id": "pool_001", "is_correct": False},
                {"prompt_id": "pool_002", "is_correct": True},
            ],
            "oracle_winning_prompt_ids": ["pool_002"],
            "oracle_prompt_id": "pool_002",
            "is_parse_failed": False,
            "output_tokens": 10,
        },
        {
            "oracle_results": [
                {"prompt_id": "pool_001", "is_correct": False},
                {"prompt_id": "pool_002", "is_correct": False},
            ],
            "oracle_winning_prompt_ids": [],
            "oracle_prompt_id": None,
            "is_parse_failed": True,
            "output_tokens": 12,
        },
        {
            "oracle_results": [
                {"prompt_id": "pool_001", "is_correct": True},
                {"prompt_id": "pool_002", "is_correct": True},
            ],
            "oracle_winning_prompt_ids": ["pool_001", "pool_002"],
            "oracle_prompt_id": "pool_001",
            "is_parse_failed": False,
            "output_tokens": 11,
        },
    ]

    summary = eval_metrics.aggregate_results(example_results, mode="oracle")

    assert summary["num_examples"] == 3
    assert summary["num_correct"] == 2
    assert summary["accuracy"] == 2 / 3
    assert summary["pass"] == 2 / 3
    assert summary["avg"] == 0.5
    assert math.isclose(summary["pass_stderr"], 1 / 3)
    assert math.isclose(summary["avg_stderr"], math.sqrt(1 / 12))
    assert math.isclose(summary["pass_std"], math.sqrt(1 / 3))
    assert math.isclose(summary["avg_std"], 0.5)
    assert summary["oracle_prompt_distribution"] == {"pool_001": 1, "pool_002": 1}
    assert summary["oracle_winning_prompt_counts"] == {"pool_001": 1, "pool_002": 2}
    assert summary["oracle_tie_count"] == 1


def test_compute_prompt_pool_summary_reports_best_single_and_selector_oracle_gap():
    eval_metrics = load_eval_metrics_module()

    mode_to_summary = {
        "selector": {"accuracy": 0.6},
        "oracle": {"accuracy": 0.9},
        "single_prompt": {"per_prompt_accuracy": {"pool_001": 0.55, "pool_002": 0.7}},
        "base": {"accuracy": 0.5},
    }

    summary = eval_metrics.compute_prompt_pool_summary(mode_to_summary)

    assert summary["best_single_accuracy"] == 0.7
    assert summary["selector_oracle_gap"] == 0.3


def test_save_summary_json_writes_summary_with_metadata(tmp_path):
    report_module = load_module("recipe/soft_prompt_pool/eval_report.py", "tests_recipe.soft_prompt_pool.eval_report")

    path = tmp_path / "summary.json"
    summary = {
        "task": "gsm8k",
        "mode": "base",
        "base_model_path": "Qwen/Qwen2.5-1.5B-Instruct",
        "prompt_pool_checkpoint_path": "/tmp/pool",
        "generation_config": {"max_new_tokens": 256},
        "accuracy": 0.75,
    }

    report_module.save_summary_json(path, summary)

    saved = path.read_text()
    assert '"task": "gsm8k"' in saved
    assert '"mode": "base"' in saved
    assert '"base_model_path": "Qwen/Qwen2.5-1.5B-Instruct"' in saved
    assert '"prompt_pool_checkpoint_path": "/tmp/pool"' in saved
    assert '"generation_config"' in saved
    assert '"timestamp"' in saved


def test_save_example_traces_jsonl_writes_one_json_record_per_line(tmp_path):
    report_module = load_module("recipe/soft_prompt_pool/eval_report.py", "tests_recipe.soft_prompt_pool.eval_report")

    path = tmp_path / "traces.jsonl"
    traces = [
        {"example_id": "ex-1", "is_correct": True},
        {"example_id": "ex-2", "is_correct": False},
    ]

    report_module.save_example_traces_jsonl(path, traces)

    lines = path.read_text().splitlines()
    assert len(lines) == 2
    assert '"example_id": "ex-1"' in lines[0]
    assert '"example_id": "ex-2"' in lines[1]


def test_gsm8k_regression_cases_grade_expected_results():
    eval_metrics = load_eval_metrics_module()

    for case in load_gsm8k_regression_cases():
        result = eval_metrics.score_example(case["task_name"], case["prediction_text"], case["gold_answer"])
        assert result["predicted_answer"] == case["expected_extracted_answer"], case["name"]
        assert result["is_correct"] is case["expected_is_correct"], case["name"]
        assert result["is_parse_failed"] is case["expected_is_parse_failed"], case["name"]
