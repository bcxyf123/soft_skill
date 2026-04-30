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


def test_load_task_minerva_math_returns_normalized_examples(monkeypatch):
    eval_tasks = load_eval_tasks_module()
    raw_dataset = Dataset.from_dict(
        {
            "problem": ["Evaluate 6 \\cdot 7."],
            "solution": ["The product is \\boxed{42}."],
            "type": ["algebra"],
            "idx": [17],
        }
    )
    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return raw_dataset

    monkeypatch.setattr(eval_tasks, "load_dataset", fake_load_dataset)

    examples = eval_tasks.load_task("minerva_math", split="test")

    assert calls == [(("svc-huggingface/minerva-math",), {"split": "test"})]
    assert len(examples) == 1
    assert examples[0] == {
        "example_id": "minerva_math-test-0",
        "question": "Evaluate 6 \\cdot 7.",
        "gold_answer": "42",
        "metadata": {"type": "algebra", "idx": 17},
    }


def test_load_task_amc_returns_normalized_multiple_choice_examples(monkeypatch):
    eval_tasks = load_eval_tasks_module()
    raw_dataset = Dataset.from_dict(
        {
            "question": ["Problem text\n\n\\textbf{(A)}\\ 1 \\qquad \\textbf{(B)}\\ 2 \\qquad \\textbf{(C)}\\ 3 \\qquad \\textbf{(D)}\\ 4 \\qquad \\textbf{(E)}\\ 5"],
            "answer": ["C"],
            "difficulty": [3],
            "problem_id": ["2001A-P1"],
        }
    )
    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return raw_dataset

    monkeypatch.setattr(eval_tasks, "load_dataset", fake_load_dataset)

    examples = eval_tasks.load_task("amc", split="test")

    assert calls == [(("edev2000/amc12-full",), {"split": "train"})]
    assert len(examples) == 1
    assert examples[0] == {
        "example_id": "amc-test-0",
        "question": (
            "Answer the following multiple choice question. The last line of your response should be of the following "
            "format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCDE. Think step by step before answering.\n\n"
            "Problem text\n\n\\textbf{(A)}\\ 1 \\qquad \\textbf{(B)}\\ 2 \\qquad \\textbf{(C)}\\ 3 \\qquad \\textbf{(D)}\\ 4 \\qquad \\textbf{(E)}\\ 5"
        ),
        "gold_answer": "C",
        "metadata": {"subset": "amc12-full", "difficulty": 3, "problem_id": "2001A-P1"},
    }


def test_load_task_aime24_returns_normalized_examples(monkeypatch):
    eval_tasks = load_eval_tasks_module()
    raw_dataset = Dataset.from_dict(
        {
            "problem": ["Find x."],
            "solution": ["The answer is \\boxed{113}."],
            "id": [61],
            "url": ["https://example.com/aime24/61"],
        }
    )
    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return raw_dataset

    monkeypatch.setattr(eval_tasks, "load_dataset", fake_load_dataset)

    examples = eval_tasks.load_task("aime24", split="test")

    assert calls == [(("math-ai/aime24",), {"split": "test"})]
    assert len(examples) == 1
    assert examples[0] == {
        "example_id": "aime24-test-0",
        "question": "Find x.",
        "gold_answer": "113",
        "metadata": {"subset": "aime24", "id": 61, "url": "https://example.com/aime24/61"},
    }


def test_load_task_aime25_returns_normalized_examples(monkeypatch):
    eval_tasks = load_eval_tasks_module()
    raw_dataset = Dataset.from_dict(
        {
            "problem": ["Find y."],
            "answer": ["588"],
            "id": ["1"],
        }
    )
    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return raw_dataset

    monkeypatch.setattr(eval_tasks, "load_dataset", fake_load_dataset)

    examples = eval_tasks.load_task("aime25", split="test")

    assert calls == [(("math-ai/aime25",), {"split": "test"})]
    assert len(examples) == 1
    assert examples[0] == {
        "example_id": "aime25-test-0",
        "question": "Find y.",
        "gold_answer": "588",
        "metadata": {"subset": "aime25", "id": "1"},
    }


def test_load_task_gpqa_returns_deterministic_multiple_choice_examples(monkeypatch):
    eval_tasks = load_eval_tasks_module()
    raw_dataset = Dataset.from_dict(
        {
            "Question": ["Which option is correct?"],
            "Correct Answer": ["Correct choice"],
            "Incorrect Answer 1": ["Wrong one"],
            "Incorrect Answer 2": ["Wrong two"],
            "Incorrect Answer 3": ["Wrong three"],
            "High-level domain": ["Physics"],
            "Subdomain": ["Mechanics"],
        }
    )
    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return raw_dataset

    monkeypatch.setattr(eval_tasks, "load_dataset", fake_load_dataset)

    examples = eval_tasks.load_task("gpqa", split="test")

    assert calls == [(("Idavidrein/gpqa", "gpqa_diamond"), {"split": "train", "token": True})]
    assert len(examples) == 1
    assert examples[0]["example_id"] == "gpqa-test-0"
    assert examples[0]["gold_answer"] in {"A", "B", "C", "D"}
    assert "Answer the following multiple choice question." in examples[0]["question"]
    assert "A)" in examples[0]["question"]
    assert "D)" in examples[0]["question"]
    assert examples[0]["metadata"]["choices"][examples[0]["gold_answer"]] == "Correct choice"
    assert examples[0]["metadata"]["high_level_domain"] == "Physics"
    assert examples[0]["metadata"]["subdomain"] == "Mechanics"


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


def test_load_task_ifeval_returns_prompt_and_instruction_metadata(monkeypatch):
    eval_tasks = load_eval_tasks_module()
    raw_dataset = Dataset.from_dict(
        {
            "prompt": ["Write exactly three words about cats."],
            "instruction_id_list": [["length_constraints:number_words"]],
            "kwargs": [[{"relation": "equal to", "num_words": 3}]],
        }
    )
    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return raw_dataset

    monkeypatch.setattr(eval_tasks, "load_dataset", fake_load_dataset)

    examples = eval_tasks.load_task("ifeval", split="test")

    assert calls == [(("google/IFEval",), {"split": "train"})]
    assert len(examples) == 1
    assert examples[0] == {
        "example_id": "ifeval-test-0",
        "task_name": "ifeval",
        "question": "Write exactly three words about cats.",
        "gold_answer": "",
        "metadata": {
            "instruction_id_list": ["length_constraints:number_words"],
            "kwargs": [{"relation": "equal to", "num_words": 3}],
        },
    }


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
