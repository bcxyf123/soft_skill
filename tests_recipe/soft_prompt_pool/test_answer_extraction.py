import importlib.util
import json
from pathlib import Path

from lm_eval.filters.extraction import RegexFilter
from lm_eval.tasks.hendrycks_math.utils import last_boxed_only_string
from lm_eval.tasks.leaderboard.math.utils import get_unnormalized_answer


def load_answer_extraction_module():
    module_path = Path(__file__).resolve().parents[2] / "recipe" / "soft_prompt_pool" / "answer_extraction.py"
    spec = importlib.util.spec_from_file_location("tests_recipe.soft_prompt_pool.answer_extraction", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_gsm8k_regression_cases():
    fixture_path = Path(__file__).resolve().parent / "fixtures" / "gsm8k_regression_cases.json"
    return json.loads(fixture_path.read_text())


def test_extract_final_answer_reuses_benchmark_logic_for_gsm8k(monkeypatch):
    answer_extraction = load_answer_extraction_module()

    monkeypatch.setattr(
        answer_extraction,
        "_extract_with_benchmark_logic",
        lambda task_name, text: "42" if task_name == "gsm8k" else None,
    )

    assert answer_extraction.extract_final_answer("gsm8k", "The answer is 42.") == "42"


def test_extract_final_answer_reuses_benchmark_logic_for_math(monkeypatch):
    answer_extraction = load_answer_extraction_module()

    monkeypatch.setattr(
        answer_extraction,
        "_extract_with_benchmark_logic",
        lambda task_name, text: "\\boxed{17}" if task_name == "math" else None,
    )

    assert answer_extraction.extract_final_answer("math", "We conclude \\boxed{17}.") == "\\boxed{17}"


def test_extract_final_answer_reuses_benchmark_logic_for_math500(monkeypatch):
    answer_extraction = load_answer_extraction_module()

    monkeypatch.setattr(
        answer_extraction,
        "_extract_with_benchmark_logic",
        lambda task_name, text: "\\boxed{29}" if task_name == "math500" else None,
    )

    assert answer_extraction.extract_final_answer("math500", "We conclude \\boxed{29}.") == "\\boxed{29}"


def test_extract_final_answer_reuses_benchmark_logic_for_minerva_math(monkeypatch):
    answer_extraction = load_answer_extraction_module()

    monkeypatch.setattr(
        answer_extraction,
        "_extract_with_benchmark_logic",
        lambda task_name, text: "\\boxed{31}" if task_name == "minerva_math" else None,
    )

    assert answer_extraction.extract_final_answer("minerva_math", "We conclude \\boxed{31}.") == "\\boxed{31}"


def test_extract_final_answer_reuses_benchmark_logic_for_aime24(monkeypatch):
    answer_extraction = load_answer_extraction_module()

    monkeypatch.setattr(
        answer_extraction,
        "_extract_with_benchmark_logic",
        lambda task_name, text: "\\boxed{41}" if task_name == "aime24" else None,
    )

    assert answer_extraction.extract_final_answer("aime24", "We conclude \\boxed{41}.") == "\\boxed{41}"


def test_extract_final_answer_reuses_benchmark_logic_for_aime25(monkeypatch):
    answer_extraction = load_answer_extraction_module()

    monkeypatch.setattr(
        answer_extraction,
        "_extract_with_benchmark_logic",
        lambda task_name, text: "\\boxed{43}" if task_name == "aime25" else None,
    )

    assert answer_extraction.extract_final_answer("aime25", "We conclude \\boxed{43}.") == "\\boxed{43}"


def test_extract_final_answer_falls_back_to_local_parsing_when_benchmark_logic_missing(monkeypatch):
    answer_extraction = load_answer_extraction_module()

    monkeypatch.setattr(answer_extraction, "_extract_with_benchmark_logic", lambda task_name, text: None)

    assert answer_extraction.extract_final_answer("gsm8k", "The answer is 42.") == "42"
    assert answer_extraction.extract_final_answer("gsm8k", "Final answer: 3/5") == "3/5"
    assert answer_extraction.extract_final_answer("math", "After simplification, \\boxed{17}") == "\\boxed{17}"
    assert answer_extraction.extract_final_answer("minerva_math", "After simplification, \\boxed{19}") == "\\boxed{19}"
    assert answer_extraction.extract_final_answer("aime24", "After simplification, \\boxed{23}") == "\\boxed{23}"
    assert answer_extraction.extract_final_answer("aime25", "After simplification, \\boxed{29}") == "\\boxed{29}"


def test_extract_final_answer_handles_multiline_chain_of_thought(monkeypatch):
    answer_extraction = load_answer_extraction_module()

    monkeypatch.setattr(answer_extraction, "_extract_with_benchmark_logic", lambda task_name, text: None)

    text = "We compute step by step.\nThe result is consistent.\nFinal answer: 144"

    assert answer_extraction.extract_final_answer("gsm8k", text) == "144"


def test_normalize_answer_strips_whitespace(monkeypatch):
    answer_extraction = load_answer_extraction_module()

    monkeypatch.setattr(answer_extraction, "_extract_with_benchmark_logic", lambda task_name, text: None)

    assert answer_extraction.normalize_answer("gsm8k", " 42 \n") == "42"
    assert answer_extraction.normalize_answer("math", " \\boxed{17} ") == "17"


def test_gsm8k_benchmark_aligned_extraction_prefers_strict_pattern_over_generic_fallback():
    answer_extraction = load_answer_extraction_module()

    text = "We compute 5 + 7 = 12. Therefore, The answer is 12."

    assert answer_extraction.extract_final_answer("gsm8k", text) == "12"


def test_math_benchmark_aligned_extraction_prefers_boxed_answer_when_available():
    answer_extraction = load_answer_extraction_module()

    text = "We try several cases and discard 3. The final result is \\boxed{17}."

    assert answer_extraction.extract_final_answer("math", text) == "\\boxed{17}"


def test_local_fallback_only_activates_when_benchmark_specific_logic_is_unavailable(monkeypatch):
    answer_extraction = load_answer_extraction_module()

    monkeypatch.setitem(answer_extraction.LM_EVAL_EXTRACTORS, "gsm8k", lambda text: None)
    monkeypatch.setitem(answer_extraction.LM_EVAL_EXTRACTORS, "math", lambda text: None)

    assert answer_extraction.extract_final_answer("gsm8k", "Final answer: 3/5") == "3/5"
    assert answer_extraction.extract_final_answer("math", "After simplification, \\boxed{11}") == "\\boxed{11}"


def test_gsm8k_benchmark_aligned_extraction_handles_hash_marker_style_output():
    answer_extraction = load_answer_extraction_module()

    text = "Reasoning steps...\n#### 1,234"

    assert answer_extraction.extract_final_answer("gsm8k", text) == "1,234"


def test_gsm8k_benchmark_aligned_extraction_handles_boxed_output():
    answer_extraction = load_answer_extraction_module()

    text = "We compute carefully and conclude \\boxed{42}."

    assert answer_extraction.extract_final_answer("gsm8k", text) == "42"


def test_gsm8k_extraction_prefers_boxed_number_over_display_math_wrapper():
    answer_extraction = load_answer_extraction_module()

    text = "Final answer:\n\\[\n\\boxed{18}\n\\]"

    assert answer_extraction.extract_final_answer("gsm8k", text) == "18"


def test_gsm8k_normalization_extracts_number_from_boxed_prose_answer():
    answer_extraction = load_answer_extraction_module()

    text = "Thus, Janet makes $\\boxed{\\$18}$ every day at the market."

    assert answer_extraction.normalize_answer("gsm8k", text) == "18"


def test_gsm8k_normalization_extracts_number_from_currency_prose_answer():
    answer_extraction = load_answer_extraction_module()

    text = "Josh made a profit of **$70,000**."

    assert answer_extraction.normalize_answer("gsm8k", text) == "70000"


def test_gsm8k_normalization_preserves_fraction_answer():
    answer_extraction = load_answer_extraction_module()

    assert answer_extraction.normalize_answer("gsm8k", "Final answer: 3/5") == "3/5"
    assert answer_extraction.normalize_answer("gsm8k", "3/5") == "3/5"


def test_math_benchmark_aligned_extraction_handles_final_answer_style_output():
    answer_extraction = load_answer_extraction_module()

    text = "Final Answer: The final answer is $24$. I hope it is correct."

    assert answer_extraction.extract_final_answer("math", text) == "$24$"


def test_normalize_answer_aligns_math_boxed_and_final_answer_formats():
    answer_extraction = load_answer_extraction_module()

    assert answer_extraction.normalize_answer("math", "\\boxed{24}") == "24"
    assert answer_extraction.normalize_answer("math", "Final Answer: The final answer is $24$. I hope it is correct.") == "24"


def test_normalize_answer_aligns_math500_boxed_and_plain_formats():
    answer_extraction = load_answer_extraction_module()

    assert answer_extraction.normalize_answer("math500", "\\boxed{24}") == "24"
    assert answer_extraction.normalize_answer("math500", "24") == "24"


def test_normalize_answer_aligns_minerva_math_boxed_and_plain_formats():
    answer_extraction = load_answer_extraction_module()

    assert answer_extraction.normalize_answer("minerva_math", "\\boxed{24}") == "24"
    assert answer_extraction.normalize_answer("minerva_math", "24") == "24"


def test_normalize_answer_aligns_aime_boxed_and_plain_formats():
    answer_extraction = load_answer_extraction_module()

    assert answer_extraction.normalize_answer("aime24", "\\boxed{31}") == "31"
    assert answer_extraction.normalize_answer("aime25", "43") == "43"


def test_extract_final_answer_handles_amc_answer_letters():
    answer_extraction = load_answer_extraction_module()

    assert answer_extraction.extract_final_answer("amc", "Reasoning steps...\nAnswer: E") == "E"
    assert answer_extraction.extract_final_answer("amc", "Reasoning steps...\n(B)") == "B"
    assert answer_extraction.normalize_answer("amc", "answer: $d") == "D"


def test_extract_final_answer_handles_gpqa_answer_letters():
    answer_extraction = load_answer_extraction_module()

    assert answer_extraction.extract_final_answer("gpqa", "Reasoning steps...\nAnswer: C") == "C"
    assert answer_extraction.extract_final_answer("gpqa", "Reasoning steps...\n(D)") == "D"
    assert answer_extraction.normalize_answer("gpqa", "answer: $b") == "B"


def test_normalize_answer_unboxes_math500_without_lm_eval_backend(monkeypatch):
    answer_extraction = load_answer_extraction_module()

    monkeypatch.setattr(answer_extraction, "_load_lm_eval_object", lambda module_name, object_name: None)

    assert answer_extraction.normalize_answer("math500", "\\boxed{24}") == "24"


def test_benchmark_logic_dispatches_through_lm_eval_extractor_registry(monkeypatch):
    answer_extraction = load_answer_extraction_module()

    monkeypatch.setitem(answer_extraction.LM_EVAL_EXTRACTORS, "gsm8k", lambda text: "17")

    assert answer_extraction.extract_final_answer("gsm8k", "unused") == "17"


def test_lm_eval_backend_imports_and_judges_constructed_responses():
    gsm8k_filter = RegexFilter(regex_pattern=r"The answer is (\-?[0-9\.\,]+)\.", fallback="[invalid]")
    gsm8k_strict = gsm8k_filter.apply([["Reasoning... The answer is 42."]], [{}])[0][0]
    gsm8k_invalid = gsm8k_filter.apply([["Reasoning without final answer."]], [{}])[0][0]

    math_boxed = last_boxed_only_string("Work shown here. Final result: \\boxed{17}")
    math_final = get_unnormalized_answer("Final Answer: The final answer is $24$. I hope it is correct.")

    assert gsm8k_strict == "42"
    assert gsm8k_invalid == "[invalid]"
    assert math_boxed == "\\boxed{17}"
    assert math_final == "$24$"


def test_gsm8k_regression_cases_extract_expected_answers():
    answer_extraction = load_answer_extraction_module()

    for case in load_gsm8k_regression_cases():
        assert (
            answer_extraction.extract_final_answer(case["task_name"], case["prediction_text"])
            == case["expected_extracted_answer"]
        ), case["name"]
