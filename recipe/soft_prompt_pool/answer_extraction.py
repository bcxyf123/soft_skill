import functools
import importlib
import re


GSM8K_STRICT_ANSWER_PATTERN = r"The answer is (\-?[0-9\.\,]+)\."
GSM8K_FLEXIBLE_ANSWER_PATTERN = r"(-?[$0-9.,]{2,})|(-?[0-9]+)"
MATH_FINAL_ANSWER_PATTERN = re.compile(
    r"Final Answer: The final answer is(.*?). I hope it is correct\.",
    re.IGNORECASE | re.DOTALL,
)


def _extract_last_boxed(text):
    marker = "\\boxed{"
    if marker not in text:
        return None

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



@functools.lru_cache(maxsize=1)
def _load_lighteval_math_objects():
    try:
        metrics_module = importlib.import_module("lighteval.metrics.metrics")
    except Exception:
        return None

    required_names = [
        "ExprExtractionConfig",
        "Language",
        "LatexExtractionConfig",
        "extract_target_from_pred",
        "get_extraction_regexes_inspect",
    ]
    objects = {name: getattr(metrics_module, name, None) for name in required_names}
    if any(value is None for value in objects.values()):
        return None
    return objects


@functools.lru_cache(maxsize=2)
def _get_lighteval_extraction_regexes(include_latex):
    objects = _load_lighteval_math_objects()
    if objects is None:
        return None

    ExprExtractionConfig = objects["ExprExtractionConfig"]
    Language = objects["Language"]
    LatexExtractionConfig = objects["LatexExtractionConfig"]
    get_extraction_regexes_inspect = objects["get_extraction_regexes_inspect"]

    target_types = [ExprExtractionConfig()]
    if include_latex:
        target_types.append(LatexExtractionConfig(boxed_match_priority=0))
    return get_extraction_regexes_inspect(tuple(target_types), Language.ENGLISH, len_choices=1)


def _extract_lighteval_targets(text, include_latex):
    objects = _load_lighteval_math_objects()
    regexes = _get_lighteval_extraction_regexes(include_latex)
    if objects is None or regexes is None:
        return None

    extract_target_from_pred = objects["extract_target_from_pred"]
    return extract_target_from_pred(
        text,
        regexes,
        fallback_mode="first_match",
        extraction_mode="first_match",
        timeout_seconds=5,
    )


def grade_with_lighteval(task_name, prediction_text, gold_answer):
    if task_name not in {"gsm8k", "math", "math500", "minerva_math", "aime24", "aime25"}:
        return None

    extracted_predictions = _extract_lighteval_targets(prediction_text, include_latex=True)
    extracted_gold = _extract_lighteval_targets(gold_answer, include_latex=False)
    if extracted_predictions is None or extracted_gold is None:
        return None
    return bool(extracted_predictions == extracted_gold)


def _extract_first_lighteval_target(text, include_latex=True):
    extracted = _extract_lighteval_targets(text, include_latex=include_latex)
    if not extracted:
        return None
    return str(extracted[0])


def _extract_boxed_content(text):
    last_boxed_only_string = _load_lm_eval_object("lm_eval.tasks.hendrycks_math.utils", "last_boxed_only_string")
    remove_boxed = _load_lm_eval_object("lm_eval.tasks.hendrycks_math.utils", "remove_boxed")
    if last_boxed_only_string is not None and remove_boxed is not None:
        boxed = last_boxed_only_string(text)
        if boxed not in {None, "[invalidanswer]"}:
            unboxed = remove_boxed(boxed)
            if unboxed != "[invalidanswer]":
                return unboxed.strip()

    boxed = _extract_last_boxed(text)
    if boxed is None:
        return None

    inner = re.match(r"\\boxed\{(.*)\}$", boxed, re.DOTALL)
    if inner is not None:
        return inner.group(1).strip()
    return boxed.strip()


def _extract_gsm8k_numeric_answer(text):
    boxed = _extract_boxed_content(text)
    candidate = boxed if boxed is not None else text

    matches = re.findall(r"-?\$?\d[\d,]*(?:\.\d+)?", candidate)
    if not matches:
        return None
    return matches[-1].replace("$", "").replace(",", "")


def _extract_gsm8k_with_lm_eval(text):
    regex_filter_cls = _load_lm_eval_object("lm_eval.filters.extraction", "RegexFilter")
    if regex_filter_cls is not None:
        strict_filter = regex_filter_cls(regex_pattern=GSM8K_STRICT_ANSWER_PATTERN, fallback="[invalid]")
        strict_match = strict_filter.apply([[text]], [{}])[0][0]
        if strict_match != "[invalid]":
            return strict_match

        hash_filter = regex_filter_cls(regex_pattern=r"#{3,4}\s*(\-?\$?[0-9\.\,]+)", fallback="[invalid]")
        hash_match = hash_filter.apply([[text]], [{}])[0][0]
        if hash_match != "[invalid]":
            return hash_match.replace("$", "").replace(",", "")

    numeric_answer = _extract_gsm8k_numeric_answer(text)
    if numeric_answer is not None:
        return numeric_answer

    # Let local task fallback handle fraction-style answers such as `3/5`.
    if re.search(r"Final answer:\s*[-+]?\d+\s*/\s*\d+", text, re.IGNORECASE):
        return None

    if regex_filter_cls is not None:
        flexible_filter = regex_filter_cls(
            regex_pattern=GSM8K_FLEXIBLE_ANSWER_PATTERN,
            group_select=-1,
            fallback="[invalid]",
        )
        flexible_match = flexible_filter.apply([[text]], [{}])[0][0]
        if flexible_match != "[invalid]":
            return flexible_match.replace("$", "").replace(",", "")

    lighteval_target = _extract_first_lighteval_target(text)
    if lighteval_target is not None:
        numeric_answer = _extract_gsm8k_numeric_answer(lighteval_target)
        return numeric_answer if numeric_answer is not None else lighteval_target

    return None

def _extract_math_with_lm_eval(text):
    lighteval_target = _extract_first_lighteval_target(text)
    if lighteval_target is not None:
        return lighteval_target

    boxed = _extract_last_boxed(text)
    if boxed is not None:
        return boxed

    last_boxed_only_string = _load_lm_eval_object("lm_eval.tasks.hendrycks_math.utils", "last_boxed_only_string")
    if last_boxed_only_string is not None:
        boxed = last_boxed_only_string(text)
        if boxed is not None:
            return boxed.strip()

    get_unnormalized_answer = _load_lm_eval_object("lm_eval.tasks.leaderboard.math.utils", "get_unnormalized_answer")
    if get_unnormalized_answer is not None:
        answer = get_unnormalized_answer(text)
        if answer != "[invalidanswer]":
            return answer.strip()

    final_answer_match = MATH_FINAL_ANSWER_PATTERN.search(text)
    if final_answer_match:
        return final_answer_match.group(1).strip()

    return None


LM_EVAL_EXTRACTORS = {
    "gsm8k": _extract_gsm8k_with_lm_eval,
    "math": _extract_math_with_lm_eval,
    "math500": _extract_math_with_lm_eval,
    "minerva_math": _extract_math_with_lm_eval,
    "aime24": _extract_math_with_lm_eval,
    "aime25": _extract_math_with_lm_eval,
}


def _extract_multiple_choice_answer(text, labels):
    label_pattern = "".join(labels)
    answer_matches = re.findall(rf"answer\s*:\s*\$?\s*([{label_pattern}])\b", text, re.IGNORECASE)
    if answer_matches:
        return answer_matches[-1].upper()

    choice_matches = re.findall(rf"(?:^|\n)\s*(?:\(?([{label_pattern}])\)?(?:[.)])?)\s*$", text, re.IGNORECASE)
    if choice_matches:
        return choice_matches[-1].upper()

    trailing_matches = re.findall(rf"\b([{label_pattern}])\b", text.strip()[-80:])
    if trailing_matches:
        return trailing_matches[-1].upper()

    return None


def _extract_amc_answer(text):
    return _extract_multiple_choice_answer(text, "ABCDE")


def _extract_gpqa_answer(text):
    return _extract_multiple_choice_answer(text, "ABCD")


def _looks_like_reasoning_trace(text):
    lowered = text.lower()
    return any(marker in lowered for marker in ("the answer is", "final answer", "####", "\n", "\\boxed"))


def _normalize_gsm8k_answer(text):
    candidate = extract_final_answer("gsm8k", text) if _looks_like_reasoning_trace(text) else text
    if candidate is None:
        return ""
    return candidate.strip().rstrip(".").strip("$")


def _normalize_math_answer(text):
    normalize_final_answer = _load_lm_eval_object("lm_eval.tasks.leaderboard.math.utils", "normalize_final_answer")
    candidate = extract_final_answer("math", text) if _looks_like_reasoning_trace(text) else text
    if candidate is None:
        return ""
    if normalize_final_answer is not None:
        return normalize_final_answer(candidate).strip()

    unboxed = _extract_boxed_content(candidate)
    if unboxed is not None:
        return unboxed.strip().rstrip(".")
    return candidate.strip().rstrip(".")


def _normalize_gpqa_answer(text):
    candidate = _extract_gpqa_answer(text)
    if candidate is None:
        return ""
    return candidate


def _normalize_amc_answer(text):
    candidate = _extract_amc_answer(text)
    if candidate is None:
        return ""
    return candidate


LM_EVAL_NORMALIZERS = {
    "gsm8k": _normalize_gsm8k_answer,
    "math": _normalize_math_answer,
    "math500": _normalize_math_answer,
    "minerva_math": _normalize_math_answer,
    "aime24": _normalize_math_answer,
    "aime25": _normalize_math_answer,
    "amc": _normalize_amc_answer,
    "gpqa": _normalize_gpqa_answer,
}


def _extract_with_benchmark_logic(task_name, text):
    extractor = LM_EVAL_EXTRACTORS.get(task_name)
    if extractor is None:
        return None
    return extractor(text)


def _extract_gsm8k_fallback(text):
    numeric_answer = _extract_gsm8k_numeric_answer(text)
    if numeric_answer is not None:
        return numeric_answer

    for pattern in (
        r"#{3,4}\s*(.+)$",
        r"Final answer:\s*(.+)$",
        r"The answer is\s*(.+?)(?:[.\n]|$)",
    ):
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(1).strip().rstrip(".")

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        return lines[-1].rstrip(".")
    return None


def _extract_math_fallback(text):
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        return boxed

    final_answer_match = re.search(r"Final answer:\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
    if final_answer_match:
        return final_answer_match.group(1).strip().rstrip(".")

    return None


def extract_final_answer(task_name, text):
    extracted = _extract_with_benchmark_logic(task_name, text)
    if extracted is not None:
        return extracted

    if task_name == "gsm8k":
        return _extract_gsm8k_fallback(text)
    if task_name in {"math", "math500", "minerva_math", "aime24", "aime25"}:
        return _extract_math_fallback(text)
    if task_name == "amc":
        return _extract_amc_answer(text)
    if task_name == "gpqa":
        return _extract_gpqa_answer(text)
    return _extract_gsm8k_fallback(text)


def normalize_answer(task_name, text):
    normalizer = LM_EVAL_NORMALIZERS.get(task_name)
    if normalizer is not None:
        return normalizer(text)

    extracted = extract_final_answer(task_name, text)
    if extracted is None:
        return ""
    return extracted.strip().rstrip(".")
