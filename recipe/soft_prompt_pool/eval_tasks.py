import importlib

from datasets import load_dataset


def _extract_boxed_answer(text):
    marker = "\\boxed{"
    if marker not in text:
        return text.strip()

    start = text.rfind(marker)
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1].strip()

    return text[start:].strip()


def _load_lm_eval_object(module_name, object_name):
    try:
        module = importlib.import_module(module_name)
    except Exception:
        return None
    return getattr(module, object_name, None)


def _normalize_math_gold_answer(text):
    last_boxed_only_string = _load_lm_eval_object("lm_eval.tasks.hendrycks_math.utils", "last_boxed_only_string")
    remove_boxed = _load_lm_eval_object("lm_eval.tasks.hendrycks_math.utils", "remove_boxed")
    if last_boxed_only_string is not None and remove_boxed is not None:
        boxed = last_boxed_only_string(text)
        if boxed not in {None, "[invalidanswer]"}:
            unboxed = remove_boxed(boxed)
            if unboxed != "[invalidanswer]":
                return unboxed.strip()
    return _extract_boxed_answer(text)


def normalize_gsm8k_example(raw_example, index, split):
    answer = raw_example["answer"]
    if "####" in answer:
        answer = answer.split("####")[-1].strip()
    else:
        answer = answer.strip()

    return {
        "example_id": f"gsm8k-{split}-{index}",
        "question": raw_example["question"],
        "gold_answer": answer,
        "metadata": {},
    }


def normalize_math_example(raw_example, index, split):
    metadata = {}
    if "level" in raw_example and raw_example["level"] is not None:
        metadata["level"] = raw_example["level"]
    if "type" in raw_example and raw_example["type"] is not None:
        metadata["type"] = raw_example["type"]

    return {
        "example_id": f"math-{split}-{index}",
        "question": raw_example["problem"],
        "gold_answer": _normalize_math_gold_answer(raw_example["solution"]),
        "metadata": metadata,
    }


def normalize_math500_example(raw_example, index, split):
    metadata = {}
    if "level" in raw_example and raw_example["level"] is not None:
        metadata["level"] = raw_example["level"]
    if "subject" in raw_example and raw_example["subject"] is not None:
        metadata["subject"] = raw_example["subject"]
    if "unique_id" in raw_example and raw_example["unique_id"] is not None:
        metadata["unique_id"] = raw_example["unique_id"]

    return {
        "example_id": f"math500-{split}-{index}",
        "question": raw_example["problem"],
        "gold_answer": _normalize_math_gold_answer(raw_example["answer"]),
        "metadata": metadata,
    }


def load_task(task_name, split="test", limit=None):
    if task_name == "gsm8k":
        dataset = load_dataset("openai/gsm8k", "main", split=split)
        examples = [normalize_gsm8k_example(raw_example, index, split) for index, raw_example in enumerate(dataset)]
    elif task_name == "math":
        dataset = load_dataset("hendrycks/competition_math", split=split)
        examples = [normalize_math_example(raw_example, index, split) for index, raw_example in enumerate(dataset)]
    elif task_name == "math500":
        dataset = load_dataset("HuggingFaceH4/MATH-500", split=split)
        examples = [normalize_math500_example(raw_example, index, split) for index, raw_example in enumerate(dataset)]
    else:
        raise ValueError(f"Unsupported task name: {task_name}")

    if limit is not None:
        examples = examples[:limit]

    return examples
