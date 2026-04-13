from dataclasses import dataclass


DEFAULT_PREFIX_POOL = {
    1: "Reasoning Strategy: Introduce variables explicitly, write down the governing equations or identities, and solve through exact symbolic manipulation. Prefer precise derivation over heuristic guessing.",
    2: "Reasoning Strategy: Partition the problem into exhaustive, mutually exclusive cases. Solve each case carefully, rule out impossible ones, and combine the valid conclusions.",
    3: "Reasoning Strategy: Transform the problem into an equivalent but simpler form. Use substitution, reparameterization, factorization, or an alternative representation if it exposes the structure.",
    4: "Reasoning Strategy: Look for an invariant, symmetry, conserved quantity, or monotonic property. Re-express the problem around that structure before solving.",
    5: "Reasoning Strategy: Examine small, boundary, or special cases to discover a pattern or conjecture. Then generalize it and verify it rigorously for the full problem.",
    6: "Reasoning Strategy: List the strongest constraints first and use them to eliminate impossible values, configurations, or structures before detailed computation.",
    7: "Reasoning Strategy: Construct the required object, value, or configuration explicitly when possible, and then prove that the construction satisfies all conditions.",
    8: "Reasoning Strategy: Focus on an extreme case, maximal or minimal element, or assume the opposite of the target claim and derive a contradiction to force the solution.",
}


@dataclass
class SoftPromptPoolModelConfig:
    base_model_name_or_path: str
    tokenizer_name_or_path: str | None = None
    prompt_tuning_num_virtual_tokens: int = 20
    prompt_tuning_init: str = "RANDOM"
    prompt_tuning_init_text: str | None = None
    prompt_tuning_tokenizer_name_or_path: str | None = None
    prompt_tuning_task_type: str = "CAUSAL_LM"


@dataclass
class SoftPromptPoolConfig:
    pool_size: int = 4
    adapter_name_prefix: str = "pool"
    selection_policy: str = "random"


@dataclass
class SoftPromptPoolSFTConfig:
    max_length: int = 1024
    learning_rate: float = 1e-3


@dataclass
class SoftPromptPoolGRPOConfig:
    beta: float = 0.0
    sync_ref_model: bool = False
    use_vllm: bool = False
