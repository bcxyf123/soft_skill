import importlib
import random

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
    boxed = _extract_boxed_answer(text)
    if boxed.startswith("\\boxed{") and boxed.endswith("}"):
        return boxed[len("\\boxed{") : -1].strip()
    return boxed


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


def normalize_minerva_math_example(raw_example, index, split):
    metadata = {}
    if "type" in raw_example and raw_example["type"] is not None:
        metadata["type"] = raw_example["type"]
    if "idx" in raw_example and raw_example["idx"] is not None:
        metadata["idx"] = raw_example["idx"]

    return {
        "example_id": f"minerva_math-{split}-{index}",
        "question": raw_example["problem"],
        "gold_answer": _normalize_math_gold_answer(raw_example["solution"]),
        "metadata": metadata,
    }


def normalize_amc_example(raw_example, index, split):
    metadata = {"subset": "amc12-full"}
    if "difficulty" in raw_example and raw_example["difficulty"] is not None:
        metadata["difficulty"] = raw_example["difficulty"]
    if "problem_id" in raw_example and raw_example["problem_id"] is not None:
        metadata["problem_id"] = raw_example["problem_id"]

    instruction = (
        "Answer the following multiple choice question. The last line of your response should be of the following "
        "format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCDE. Think step by step before answering."
    )
    return {
        "example_id": f"amc-{split}-{index}",
        "question": f"{instruction}\n\n{raw_example['question'].strip()}",
        "gold_answer": raw_example["answer"].strip(),
        "metadata": metadata,
    }


def normalize_aime24_example(raw_example, index, split):
    metadata = {"subset": "aime24"}
    if "id" in raw_example and raw_example["id"] is not None:
        metadata["id"] = raw_example["id"]
    if "url" in raw_example and raw_example["url"] is not None:
        metadata["url"] = raw_example["url"]

    return {
        "example_id": f"aime24-{split}-{index}",
        "question": raw_example["problem"],
        "gold_answer": _normalize_math_gold_answer(raw_example["solution"]),
        "metadata": metadata,
    }


def normalize_aime25_example(raw_example, index, split):
    metadata = {"subset": "aime25"}
    if "id" in raw_example and raw_example["id"] is not None:
        metadata["id"] = raw_example["id"]

    return {
        "example_id": f"aime25-{split}-{index}",
        "question": raw_example["problem"],
        "gold_answer": _normalize_math_gold_answer(raw_example["answer"]),
        "metadata": metadata,
    }


def normalize_gpqa_example(raw_example, index, split):
    gold_index = random.Random(index).randrange(4)
    choices = [
        raw_example["Incorrect Answer 1"].strip(),
        raw_example["Incorrect Answer 2"].strip(),
        raw_example["Incorrect Answer 3"].strip(),
    ]
    choices.insert(gold_index, raw_example["Correct Answer"].strip())
    labels = ["A", "B", "C", "D"]
    choice_text = "\n".join(f"{label}) {choice}" for label, choice in zip(labels, choices))
    instruction = (
        "Answer the following multiple choice question. The last line of your response should be of the following "
        "format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering."
    )
    metadata = {
        "choices": dict(zip(labels, choices)),
        "subset": "gpqa_diamond",
    }
    if "High-level domain" in raw_example and raw_example["High-level domain"] is not None:
        metadata["high_level_domain"] = raw_example["High-level domain"]
    if "Subdomain" in raw_example and raw_example["Subdomain"] is not None:
        metadata["subdomain"] = raw_example["Subdomain"]

    return {
        "example_id": f"gpqa-{split}-{index}",
        "question": f"{instruction}\n\n{raw_example['Question'].strip()}\n\n{choice_text}",
        "gold_answer": labels[gold_index],
        "metadata": metadata,
    }


def normalize_ifeval_example(raw_example, index, split):
    metadata = {
        "instruction_id_list": list(raw_example["instruction_id_list"]),
        "kwargs": list(raw_example["kwargs"]),
    }
    return {
        "example_id": f"ifeval-{split}-{index}",
        "task_name": "ifeval",
        "question": raw_example["prompt"],
        "gold_answer": "",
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
    elif task_name == "minerva_math":
        dataset = load_dataset("svc-huggingface/minerva-math", split=split)
        examples = [
            normalize_minerva_math_example(raw_example, index, split) for index, raw_example in enumerate(dataset)
        ]
    elif task_name == "amc":
        dataset_split = "train" if split == "test" else split
        dataset = load_dataset("edev2000/amc12-full", split=dataset_split)
        examples = [normalize_amc_example(raw_example, index, split) for index, raw_example in enumerate(dataset)]
    elif task_name == "aime24":
        dataset = load_dataset("math-ai/aime24", split=split)
        examples = [normalize_aime24_example(raw_example, index, split) for index, raw_example in enumerate(dataset)]
    elif task_name == "aime25":
        dataset = load_dataset("math-ai/aime25", split=split)
        examples = [normalize_aime25_example(raw_example, index, split) for index, raw_example in enumerate(dataset)]
    elif task_name == "gpqa":
        dataset_split = "train" if split == "test" else split
        dataset = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split=dataset_split, token=True)
        examples = [normalize_gpqa_example(raw_example, index, split) for index, raw_example in enumerate(dataset)]
    elif task_name == "ifeval":
        dataset_split = "train" if split == "test" else split
        dataset = load_dataset("google/IFEval", split=dataset_split)
        examples = [normalize_ifeval_example(raw_example, index, split) for index, raw_example in enumerate(dataset)]
    else:
        raise ValueError(f"Unsupported task name: {task_name}")

    if limit is not None:
        examples = examples[:limit]

    return examples
