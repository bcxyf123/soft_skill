import importlib
import sys
import types
from functools import lru_cache


def _try_import(module_name):
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def _ensure_lighteval_langdetect_fallback():
    existing = _try_import("langdetect")
    if existing is not None:
        fallback = existing
    else:
        class LangDetectException(Exception):
            pass

        def detect(text: str) -> str:
            if not text or not text.strip():
                raise LangDetectException("empty text")
            return "en"

        fallback = types.SimpleNamespace(
            detect=detect,
            LangDetectException=LangDetectException,
        )
        sys.modules["langdetect"] = fallback

    instructions_module = sys.modules.get("lighteval.tasks.tasks.ifeval.instructions")
    if instructions_module is not None and not hasattr(instructions_module, "langdetect"):
        instructions_module.langdetect = fallback


def _preprocess_response(response: str) -> list[str]:
    lines = response.split("\n")
    response_remove_first = "\n".join(lines[1:]).strip()
    response_remove_last = "\n".join(lines[:-1]).strip()
    response_remove_both = "\n".join(lines[1:-1]).strip()
    revised_response = response.replace("*", "")
    revised_response_remove_first = response_remove_first.replace("*", "")
    revised_response_remove_last = response_remove_last.replace("*", "")
    revised_response_remove_both = response_remove_both.replace("*", "")
    return [
        response,
        revised_response,
        response_remove_first,
        response_remove_last,
        response_remove_both,
        revised_response_remove_first,
        revised_response_remove_last,
        revised_response_remove_both,
    ]


@lru_cache(maxsize=1)
def _load_ifeval_registry():
    _ensure_lighteval_langdetect_fallback()
    lm_eval_modules = [
        "lm_eval.tasks.ifeval.instructions_registry",
        "lm_eval.tasks.ifeval.utils",
    ]
    for module_name in lm_eval_modules:
        module = _try_import(module_name)
        if module is not None and hasattr(module, "INSTRUCTION_DICT"):
            return getattr(module, "INSTRUCTION_DICT"), "lm_eval_ifeval"

    lighteval_module = _try_import("lighteval.tasks.tasks.ifeval.instructions_registry")
    if lighteval_module is not None and hasattr(lighteval_module, "INSTRUCTION_DICT"):
        return getattr(lighteval_module, "INSTRUCTION_DICT"), "lighteval_ifeval"

    raise ImportError(
        "IFEval task-side scoring requires lm-evaluation-harness or lighteval IFEval instruction modules."
    )


def _build_instruction(instruction_id, prompt, kwargs):
    instruction_dict, _ = _load_ifeval_registry()
    instruction_cls = instruction_dict[instruction_id]
    instruction = instruction_cls(instruction_id)
    task_kwargs = {key: value for key, value in kwargs.items() if value is not None}
    instruction.build_description(**task_kwargs)
    args = instruction.get_instruction_args()
    if args and "prompt" in args:
        instruction.build_description(prompt=prompt)
    return instruction


def score_ifeval_response(prompt: str, response: str, instruction_id_list, kwargs_list):
    _ensure_lighteval_langdetect_fallback()
    instructions_module = _try_import("lighteval.tasks.tasks.ifeval.instructions")
    langdetect_module = _try_import("langdetect")
    if instructions_module is not None and langdetect_module is not None:
        instructions_module.langdetect = langdetect_module

    strict_results = []
    loose_results = []
    candidate_responses = _preprocess_response(response)

    for instruction_id, kwargs in zip(instruction_id_list, kwargs_list, strict=True):
        instruction = _build_instruction(instruction_id, prompt=prompt, kwargs=kwargs)

        strict_following = bool(response.strip()) and instruction.check_following(response)
        strict_results.append(strict_following)

        loose_following = False
        for candidate in candidate_responses:
            if candidate.strip() and instruction.check_following(candidate):
                loose_following = True
                break
        loose_results.append(loose_following)

    _, backend_name = _load_ifeval_registry()
    return {
        "is_correct": int(all(strict_results)),
        "predicted_answer": response,
        "gold_answer": "",
        "is_parse_failed": False,
        "judge_backend": backend_name,
        "prompt_level_strict_acc": int(all(strict_results)),
        "inst_level_strict_acc": strict_results,
        "prompt_level_loose_acc": int(all(loose_results)),
        "inst_level_loose_acc": loose_results,
        "num_instructions": len(instruction_id_list),
    }
