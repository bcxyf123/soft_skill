from recipe.soft_prompt_pool.answer_extraction import extract_final_answer, normalize_answer
from recipe.soft_prompt_pool.eval_metrics import score_example


def test_gsm8k_extracts_boxed_numeric_answer_from_sentence():
    prediction = r"So, Janet makes \(\boxed{18}\) dollars every day at the farmers' market"

    assert extract_final_answer("gsm8k", prediction) == "18"
    assert normalize_answer("gsm8k", prediction) == "18"
    assert score_example("gsm8k", prediction, "18")["is_correct"]


def test_gsm8k_extracts_hash_answer_with_currency():
    prediction = "Reasoning...\n### $1,234"

    assert extract_final_answer("gsm8k", prediction) == "1234"
    assert normalize_answer("gsm8k", prediction) == "1234"
    assert score_example("gsm8k", prediction, "1234")["is_correct"]
