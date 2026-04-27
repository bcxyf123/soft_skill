import importlib.util
from pathlib import Path

from datasets import Dataset


def load_eval_tasks_module():
    module_path = Path(__file__).resolve().parents[2] / "recipe" / "soft_prompt_pool" / "eval_tasks.py"
    spec = importlib.util.spec_from_file_location("tests_recipe.soft_prompt_pool.eval_tasks", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_load_task_gsm8k_returns_normalized_examples(monkeypatch):
    eval_tasks = load_eval_tasks_module()
    raw_dataset = Dataset.from_dict(
        {
            "question": ["If Alice has 2 apples and buys 3 more, how many apples does she have?"],
            "answer": ["She has 5 apples. #### 5"],
        }
    )

    monkeypatch.setattr(eval_tasks, "load_dataset", lambda *args, **kwargs: raw_dataset)

    examples = eval_tasks.load_task("gsm8k", split="test")

    assert len(examples) == 1
    assert examples[0] == {
        "example_id": "gsm8k-test-0",
        "question": "If Alice has 2 apples and buys 3 more, how many apples does she have?",
        "gold_answer": "5",
        "metadata": {},
    }


def test_load_task_math_returns_normalized_examples(monkeypatch):
    eval_tasks = load_eval_tasks_module()
    raw_dataset = Dataset.from_dict(
        {
            "problem": ["Compute 2 + 3."],
            "solution": ["We compute 2 + 3 = 5. \\boxed{5}"],
            "level": ["Level 1"],
            "type": ["Algebra"],
        }
    )

    monkeypatch.setattr(eval_tasks, "load_dataset", lambda *args, **kwargs: raw_dataset)

    examples = eval_tasks.load_task("math", split="test")

    assert len(examples) == 1
    assert examples[0] == {
        "example_id": "math-test-0",
        "question": "Compute 2 + 3.",
        "gold_answer": "5",
        "metadata": {"level": "Level 1", "type": "Algebra"},
    }


def test_load_task_math500_returns_normalized_examples(monkeypatch):
    eval_tasks = load_eval_tasks_module()
    raw_dataset = Dataset.from_dict(
        {
            "problem": ["Compute 12 + 12."],
            "answer": ["\\boxed{24}"],
            "solution": ["We add and get \\boxed{24}."],
            "subject": ["Algebra"],
            "level": [1],
            "unique_id": ["test/algebra/0.json"],
        }
    )

    monkeypatch.setattr(eval_tasks, "load_dataset", lambda *args, **kwargs: raw_dataset)

    examples = eval_tasks.load_task("math500", split="test")

    assert len(examples) == 1
    assert examples[0] == {
        "example_id": "math500-test-0",
        "question": "Compute 12 + 12.",
        "gold_answer": "24",
        "metadata": {"level": 1, "subject": "Algebra", "unique_id": "test/algebra/0.json"},
    }


def test_load_task_examples_have_required_fields(monkeypatch):
    eval_tasks = load_eval_tasks_module()
    raw_dataset = Dataset.from_dict(
        {
            "question": ["What is 7 minus 4?"],
            "answer": ["The answer is 3. #### 3"],
        }
    )

    monkeypatch.setattr(eval_tasks, "load_dataset", lambda *args, **kwargs: raw_dataset)

    example = eval_tasks.load_task("gsm8k", split="test")[0]

    assert set(example) == {"example_id", "question", "gold_answer", "metadata"}
    assert isinstance(example["example_id"], str)
    assert isinstance(example["question"], str)
    assert isinstance(example["gold_answer"], str)
    assert isinstance(example["metadata"], dict)


def test_load_task_limit_returns_exactly_requested_examples(monkeypatch):
    eval_tasks = load_eval_tasks_module()
    raw_dataset = Dataset.from_dict(
        {
            "question": [f"Question {index}" for index in range(20)],
            "answer": [f"Work #### {index}" for index in range(20)],
        }
    )

    monkeypatch.setattr(eval_tasks, "load_dataset", lambda *args, **kwargs: raw_dataset)

    examples = eval_tasks.load_task("gsm8k", split="test", limit=10)

    assert len(examples) == 10
    assert [example["example_id"] for example in examples] == [f"gsm8k-test-{index}" for index in range(10)]


def test_load_task_preserves_ordering_across_repeated_loads(monkeypatch):
    eval_tasks = load_eval_tasks_module()
    raw_dataset = Dataset.from_dict(
        {
            "question": ["first", "second", "third"],
            "answer": ["A #### 1", "B #### 2", "C #### 3"],
        }
    )

    monkeypatch.setattr(eval_tasks, "load_dataset", lambda *args, **kwargs: raw_dataset)

    first_load = eval_tasks.load_task("gsm8k", split="test")
    second_load = eval_tasks.load_task("gsm8k", split="test")

    assert [example["question"] for example in first_load] == ["first", "second", "third"]
    assert first_load == second_load


def test_load_task_does_not_shuffle_test_data(monkeypatch):
    eval_tasks = load_eval_tasks_module()
    raw_dataset = Dataset.from_dict(
        {
            "problem": ["problem-1", "problem-2", "problem-3"],
            "solution": ["\\boxed{1}", "\\boxed{2}", "\\boxed{3}"],
            "level": ["L1", "L2", "L3"],
            "type": ["Algebra", "Geometry", "Number Theory"],
        }
    )

    monkeypatch.setattr(eval_tasks, "load_dataset", lambda *args, **kwargs: raw_dataset)

    examples = eval_tasks.load_task("math", split="test")

    assert [example["question"] for example in examples] == ["problem-1", "problem-2", "problem-3"]
