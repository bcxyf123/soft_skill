import importlib.util
from pathlib import Path


def load_analyze_passk_module():
    module_path = Path(__file__).resolve().parents[2] / "recipe" / "soft_prompt_pool" / "analyze_passk.py"
    spec = importlib.util.spec_from_file_location("tests_recipe.soft_prompt_pool.analyze_passk", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_parse_pass_k_values_sorts_and_deduplicates():
    analyze_passk = load_analyze_passk_module()

    assert analyze_passk._parse_pass_k_values("8,1,4,4,2") == [1, 2, 4, 8]


def test_compute_pass_at_k_uses_saved_rollout_order():
    analyze_passk = load_analyze_passk_module()

    example_results = [
        {
            "example_id": "math500-test-0",
            "rollout_results": [
                {"is_correct": False},
                {"is_correct": True},
                {"is_correct": False},
            ],
        },
        {
            "example_id": "math500-test-1",
            "rollout_results": [
                {"is_correct": False},
                {"is_correct": False},
                {"is_correct": True},
            ],
        },
    ]

    pass_at_k = analyze_passk._compute_pass_at_k(example_results, [1, 2, 3])

    assert pass_at_k == {
        "pass@1": 0.0,
        "pass@2": 0.5,
        "pass@3": 1.0,
    }


def test_compute_avg_at_k_uses_first_k_rollouts():
    analyze_passk = load_analyze_passk_module()

    example_results = [
        {
            "example_id": "math500-test-0",
            "rollout_results": [
                {"is_correct": False},
                {"is_correct": True},
                {"is_correct": True},
            ],
        },
        {
            "example_id": "math500-test-1",
            "rollout_results": [
                {"is_correct": True},
                {"is_correct": False},
                {"is_correct": False},
            ],
        },
    ]

    avg_at_k = analyze_passk._compute_avg_at_k(example_results, [1, 2, 3])

    assert avg_at_k == {
        "avg@1": 0.5,
        "avg@2": 0.5,
        "avg@3": 0.5,
    }


def test_compute_avg_at_k_handles_short_or_missing_rollouts():
    analyze_passk = load_analyze_passk_module()

    example_results = [
        {"example_id": "math500-test-0", "rollout_results": [{"is_correct": True}]},
        {"example_id": "math500-test-1", "rollout_results": []},
        {"example_id": "math500-test-2"},
    ]

    avg_at_k = analyze_passk._compute_avg_at_k(example_results, [2])

    assert avg_at_k == {"avg@2": 1 / 3}
