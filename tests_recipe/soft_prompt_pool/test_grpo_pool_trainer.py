from recipe.soft_prompt_pool.config import DEFAULT_PREFIX_POOL, SoftPromptPoolModelConfig
from recipe.soft_prompt_pool.grpo_pool_trainer import (
    CoinFlipNetwork,
    build_grouped_rollout_adapter_ids,
    compute_diver_intrinsic_rewards,
    compute_merci_intrinsic_rewards,
    compute_q_phi_intrinsic_rewards,
    compute_q_phi_loss,
    sample_random_adapter_ids,
)
from recipe.soft_prompt_pool.main_grpo import build_grpo_config, build_parser
from recipe.soft_prompt_pool.main_grpo_prefix_pool import (
    configure_sequence_classifier_padding,
    expand_dataset_with_prefixes,
    freeze_q_phi_backbone,
    main,
    select_default_prefix_pool,
)
from recipe.soft_prompt_pool.peft_factory import build_prompt_tuning_configs_from_pool


class DummySamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class DummyModel:
    def __init__(self, training):
        self.training = training


class DummyAccelerator:
    def __init__(self, model):
        torch = __import__("torch")
        self.model = model
        self.device = torch.device("cpu")

    def unwrap_model(self, model):
        return self.model


class DummyPeftModel:
    active_adapter = "base"

    def set_adapter(self, adapter_name):
        self.active_adapter = adapter_name


class DummyQPhiModel:
    def __init__(self):
        torch = __import__("torch")
        self.weight = torch.nn.Parameter(torch.tensor([1.0]))

    def parameters(self):
        return iter([self.weight])

    def __call__(self, **inputs):
        torch = __import__("torch")
        assert sorted(inputs) == ["attention_mask", "input_ids"]
        return type("Output", (), {"logits": torch.tensor([[0.0, 1.0]])})()


class DummyCallableQPhiModel:
    def __init__(self):
        torch = __import__("torch")
        self.weight = torch.nn.Parameter(torch.tensor([1.0]))

    def parameters(self):
        return iter([self.weight])

    def to(self, device):
        torch = __import__("torch")
        self.weight = torch.nn.Parameter(self.weight.to(device))
        return self

    def __call__(self, **kwargs):
        torch = __import__("torch")
        return type("Output", (), {"logits": torch.tensor([[3.0, 0.0], [0.0, 3.0]])})()


class DummyCallableCFNModel:
    def __init__(self):
        torch = __import__("torch")
        self.weight = torch.nn.Parameter(torch.tensor([1.0]))

    def parameters(self):
        return iter([self.weight])

    def to(self, device):
        torch = __import__("torch")
        self.weight = torch.nn.Parameter(self.weight.to(device))
        return self

    def __call__(self, **kwargs):
        torch = __import__("torch")
        return type("Output", (), {"rewards": torch.tensor([0.25, 1.0, 4.0])})()


class DummyBF16HiddenStateModel:
    def __init__(self):
        torch = __import__("torch")
        self.weight = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.bfloat16))

    def parameters(self):
        return iter([self.weight])

    def __call__(self, **kwargs):
        torch = __import__("torch")
        hidden_state = torch.ones((1, 2, 3), dtype=torch.bfloat16)
        return type("Output", (), {"hidden_states": [hidden_state]})()


class DummyQPhiTokenizer:
    def __call__(self, **kwargs):
        torch = __import__("torch")
        assert kwargs["text"] == ["promptcompletion"]
        return {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.tensor([[1, 1]]),
        }


class DummyTokenizerWithoutPad:
    pad_token = None
    eos_token = "<eos>"
    pad_token_id = 7


class DummySequenceClassifier:
    def __init__(self):
        self.config = type("Config", (), {"pad_token_id": None})()


class DummyQPhiBackboneClassifier:
    def __init__(self):
        torch = __import__("torch")
        self.parameters_by_name = {
            "model.embed_tokens.weight": torch.nn.Parameter(torch.tensor([1.0])),
            "model.layers.0.weight": torch.nn.Parameter(torch.tensor([1.0])),
            "score.weight": torch.nn.Parameter(torch.tensor([1.0])),
        }

    def named_parameters(self):
        return self.parameters_by_name.items()


def test_build_grouped_rollout_adapter_ids_preserves_soft_prompt_groups():
    adapter_ids = build_grouped_rollout_adapter_ids([0, 0, 0, 0, 1, 1, 1, 1], num_generations=4)

    assert adapter_ids.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]


def test_sample_random_adapter_ids_uses_uniform_prior_shape_and_range():
    generator = __import__("torch").Generator().manual_seed(0)
    adapter_ids = sample_random_adapter_ids(batch_size=128, pool_size=4, generator=generator)

    assert adapter_ids.shape == (128,)
    assert adapter_ids.min().item() >= 0
    assert adapter_ids.max().item() < 4


def test_sample_random_adapter_ids_rejects_empty_pool():
    try:
        sample_random_adapter_ids(batch_size=2, pool_size=0)
    except ValueError as error:
        assert "pool_size" in str(error)
    else:
        raise AssertionError("Expected empty soft-prompt pool to fail.")


def test_compute_q_phi_intrinsic_rewards_normalizes_true_adapter_mutual_information():
    torch = __import__("torch")
    logits = torch.tensor([[4.0, 1.0, 0.0], [0.0, 2.0, 5.0]])
    adapter_ids = torch.tensor([0, 2])

    rewards = compute_q_phi_intrinsic_rewards(logits, adapter_ids)
    log_pool_size = torch.log(torch.tensor(3.0))
    expected = (torch.log_softmax(logits, dim=-1)[torch.arange(2), adapter_ids] + log_pool_size) / log_pool_size

    assert torch.allclose(rewards, expected)


def test_compute_q_phi_intrinsic_rewards_clamps_negative_mutual_information():
    torch = __import__("torch")
    logits = torch.tensor([[0.0, 4.0]])
    adapter_ids = torch.tensor([0])

    rewards = compute_q_phi_intrinsic_rewards(logits, adapter_ids)

    assert torch.allclose(rewards, torch.tensor([0.0]))


def test_compute_q_phi_intrinsic_rewards_detaches_policy_reward():
    torch = __import__("torch")
    logits = torch.tensor([[1.0, 3.0]], requires_grad=True)
    adapter_ids = torch.tensor([1])

    rewards = compute_q_phi_intrinsic_rewards(logits, adapter_ids)

    assert rewards.requires_grad is False


def test_compute_q_phi_loss_trains_classifier_against_adapter_ids():
    torch = __import__("torch")
    logits = torch.tensor([[3.0, 0.0], [0.0, 3.0]], requires_grad=True)
    adapter_ids = torch.tensor([0, 1])

    loss = compute_q_phi_loss(logits, adapter_ids)
    loss.backward()

    assert loss.item() < 0.1
    assert logits.grad is not None


def test_compute_diver_intrinsic_rewards_scores_unique_completions_higher():
    torch = __import__("torch")

    rewards = compute_diver_intrinsic_rewards(
        ["alpha beta", "alpha beta", "gamma delta"],
        num_generations=3,
    )

    assert torch.allclose(rewards[0], rewards[1])
    assert rewards[2] > rewards[0]


def test_compute_diver_intrinsic_rewards_rejects_incomplete_groups():
    try:
        compute_diver_intrinsic_rewards(["a", "b", "c"], num_generations=2)
    except ValueError as error:
        assert "divisible" in str(error)
    else:
        raise AssertionError("Expected incomplete DIVER rollout group to fail.")


def test_compute_merci_intrinsic_rewards_averages_completion_token_bonus():
    torch = __import__("torch")
    cfn_outputs = torch.tensor(
        [
            [
                [0.0, 0.0],
                [1.0, 1.0],
                [2.0, 2.0],
            ]
        ]
    )
    attention_mask = torch.tensor([[1, 1, 1]])

    rewards = compute_merci_intrinsic_rewards(cfn_outputs, attention_mask, [[11, 12]])

    assert torch.allclose(rewards, torch.tensor([torch.sqrt(torch.tensor(2.5))]))


def test_coin_flip_network_casts_hidden_states_to_head_dtype():
    torch = __import__("torch")
    model = CoinFlipNetwork(DummyBF16HiddenStateModel(), hidden_size=3, output_dim=2)

    output = model(input_ids=torch.tensor([[1, 2]]), attention_mask=torch.tensor([[1, 1]]))

    assert output.dtype == model.trainable_head.weight.dtype
    assert output.shape == (1, 2, 2)


def test_compute_q_phi_logits_tokenizes_without_reentering_generation_prepare_inputs():
    from recipe.soft_prompt_pool.grpo_pool_trainer import SoftPromptPoolGRPOTrainer

    trainer = object.__new__(SoftPromptPoolGRPOTrainer)
    trainer.q_phi_model = DummyQPhiModel()
    trainer.q_phi_processing_class = DummyQPhiTokenizer()
    trainer.accelerator = DummyAccelerator(None)

    logits = trainer._compute_q_phi_logits([{"adapter_id": 0}], ["prompt"], ["completion"])

    torch = __import__("torch")
    assert torch.allclose(logits, torch.tensor([[0.0, 1.0]]))


def test_configure_sequence_classifier_padding_sets_model_pad_token_id():
    tokenizer = DummyTokenizerWithoutPad()
    model = DummySequenceClassifier()

    configure_sequence_classifier_padding(tokenizer, model)

    assert tokenizer.pad_token == "<eos>"
    assert model.config.pad_token_id == 7


def test_freeze_q_phi_backbone_trains_sequence_classification_head_only():
    model = DummyQPhiBackboneClassifier()

    freeze_q_phi_backbone(model)

    assert model.parameters_by_name["score.weight"].requires_grad
    assert not model.parameters_by_name["model.embed_tokens.weight"].requires_grad
    assert not model.parameters_by_name["model.layers.0.weight"].requires_grad


def test_calculate_rewards_keeps_task_reward_column_separate_from_q_phi_intrinsic(monkeypatch):
    from recipe.soft_prompt_pool.grpo_pool_trainer import SoftPromptPoolGRPOTrainer
    from trl.trainer.grpo_trainer import GRPOTrainer

    def fake_calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        torch = __import__("torch")
        return torch.tensor([[1.0, 0.0], [0.0, 0.0]])

    monkeypatch.setattr(GRPOTrainer, "_calculate_rewards", fake_calculate_rewards)
    torch = __import__("torch")
    collections = __import__("collections")
    trainer = object.__new__(SoftPromptPoolGRPOTrainer)
    trainer.intrinsic_reward_weight = 0.1
    trainer.intrinsic_reward_method = "q_phi"
    trainer.intrinsic_reward_success_only = False
    trainer.q_phi_model = DummyCallableQPhiModel()
    trainer.q_phi_processing_class = None
    trainer.q_phi_optimizer = None
    trainer.model = DummyModel(training=True)
    trainer.reward_weights = torch.tensor([1.0, 0.1])
    trainer.accelerator = DummyAccelerator(None)
    trainer._metrics = {"train": collections.defaultdict(list)}

    rewards = trainer._calculate_rewards(
        [{"adapter_id": 0}, {"adapter_id": 1}],
        ["p0", "p1"],
        ["c0", "c1"],
        [[1], [2]],
    )

    assert torch.allclose(rewards[:, 0], torch.tensor([1.0, 0.0]))
    log_pool_size = torch.log(torch.tensor(2.0))
    expected_intrinsic = (
        torch.log_softmax(torch.tensor([[3.0, 0.0], [0.0, 3.0]]), dim=-1)[[0, 1], [0, 1]] + log_pool_size
    ) / log_pool_size
    assert torch.allclose(rewards[:, 1], expected_intrinsic)


def test_calculate_rewards_masks_q_phi_intrinsic_for_failed_samples(monkeypatch):
    from recipe.soft_prompt_pool.grpo_pool_trainer import SoftPromptPoolGRPOTrainer
    from trl.trainer.grpo_trainer import GRPOTrainer

    def fake_calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        torch = __import__("torch")
        return torch.tensor([[1.0, 0.0], [0.0, 0.0]])

    monkeypatch.setattr(GRPOTrainer, "_calculate_rewards", fake_calculate_rewards)
    torch = __import__("torch")
    collections = __import__("collections")
    trainer = object.__new__(SoftPromptPoolGRPOTrainer)
    trainer.intrinsic_reward_weight = 0.1
    trainer.intrinsic_reward_method = "q_phi"
    trainer.intrinsic_reward_success_only = True
    trainer.q_phi_model = DummyCallableQPhiModel()
    trainer.q_phi_processing_class = None
    trainer.q_phi_optimizer = None
    trainer.model = DummyModel(training=True)
    trainer.reward_weights = torch.tensor([1.0, 0.1])
    trainer.accelerator = DummyAccelerator(None)
    trainer._metrics = {"train": collections.defaultdict(list)}

    rewards = trainer._calculate_rewards(
        [{"adapter_id": 0}, {"adapter_id": 1}],
        ["p0", "p1"],
        ["c0", "c1"],
        [[1], [2]],
    )

    log_pool_size = torch.log(torch.tensor(2.0))
    expected_intrinsic = (
        torch.log_softmax(torch.tensor([[3.0, 0.0], [0.0, 3.0]]), dim=-1)[[0, 1], [0, 1]] + log_pool_size
    ) / log_pool_size
    assert torch.allclose(rewards[:, 0], torch.tensor([1.0, 0.0]))
    assert torch.allclose(rewards[:, 1], torch.tensor([expected_intrinsic[0], 0.0]))


def test_calculate_rewards_keeps_eval_reward_task_only(monkeypatch):
    from recipe.soft_prompt_pool.grpo_pool_trainer import SoftPromptPoolGRPOTrainer
    from trl.trainer.grpo_trainer import GRPOTrainer

    def fake_calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        torch = __import__("torch")
        return torch.tensor([[1.0, 0.0], [0.0, 0.0]])

    monkeypatch.setattr(GRPOTrainer, "_calculate_rewards", fake_calculate_rewards)
    torch = __import__("torch")
    collections = __import__("collections")
    trainer = object.__new__(SoftPromptPoolGRPOTrainer)
    trainer.intrinsic_reward_weight = 0.1
    trainer.intrinsic_reward_method = "q_phi"
    trainer.intrinsic_reward_success_only = False
    trainer.q_phi_model = DummyCallableQPhiModel()
    trainer.q_phi_processing_class = None
    trainer.q_phi_optimizer = None
    trainer.model = DummyModel(training=False)
    trainer.reward_weights = torch.tensor([1.0, 0.1])
    trainer._metrics = {"eval": collections.defaultdict(list)}

    rewards = trainer._calculate_rewards(
        [{"adapter_id": 0}, {"adapter_id": 1}],
        ["p0", "p1"],
        ["c0", "c1"],
        [[1], [2]],
    )

    assert torch.allclose(rewards[:, 0], torch.tensor([1.0, 0.0]))
    assert torch.allclose(rewards[:, 1], torch.tensor([0.0, 0.0]))
    assert "rewards/q_phi_intrinsic_raw/mean" not in trainer._metrics["eval"]


def test_calculate_rewards_adds_diver_intrinsic_without_q_phi_model(monkeypatch):
    from recipe.soft_prompt_pool.grpo_pool_trainer import SoftPromptPoolGRPOTrainer
    from trl.trainer.grpo_trainer import GRPOTrainer

    def fake_calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        torch = __import__("torch")
        return torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])

    monkeypatch.setattr(GRPOTrainer, "_calculate_rewards", fake_calculate_rewards)
    torch = __import__("torch")
    collections = __import__("collections")
    trainer = object.__new__(SoftPromptPoolGRPOTrainer)
    trainer.intrinsic_reward_weight = 0.1
    trainer.intrinsic_reward_method = "diver"
    trainer.intrinsic_reward_success_only = False
    trainer.model = DummyModel(training=True)
    trainer.num_generations = 3
    trainer.num_generations_eval = 3
    trainer.reward_weights = torch.tensor([1.0, 0.1])
    trainer._metrics = {"train": collections.defaultdict(list)}

    rewards = trainer._calculate_rewards(
        [{"adapter_id": 0}, {"adapter_id": 0}, {"adapter_id": 0}],
        ["p0", "p0", "p0"],
        ["alpha beta", "alpha beta", "gamma delta"],
        [[1], [2], [3]],
    )

    assert torch.allclose(rewards[:, 0], torch.tensor([1.0, 1.0, 1.0]))
    assert torch.allclose(rewards[0, 1], rewards[1, 1])
    assert rewards[2, 1] > rewards[0, 1]
    assert trainer._metrics["train"]["rewards/diver_intrinsic_raw/mean"]


def test_calculate_rewards_skips_diver_intrinsic_for_single_eval_rollout(monkeypatch):
    from recipe.soft_prompt_pool.grpo_pool_trainer import SoftPromptPoolGRPOTrainer
    from trl.trainer.grpo_trainer import GRPOTrainer

    def fake_calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        torch = __import__("torch")
        return torch.tensor([[1.0, 0.0], [0.0, 0.0]])

    monkeypatch.setattr(GRPOTrainer, "_calculate_rewards", fake_calculate_rewards)
    torch = __import__("torch")
    collections = __import__("collections")
    trainer = object.__new__(SoftPromptPoolGRPOTrainer)
    trainer.intrinsic_reward_weight = 0.1
    trainer.intrinsic_reward_method = "diver"
    trainer.intrinsic_reward_success_only = False
    trainer.model = DummyModel(training=False)
    trainer.num_generations = 4
    trainer.num_generations_eval = 1
    trainer.reward_weights = torch.tensor([1.0, 0.1])
    trainer._metrics = {"eval": collections.defaultdict(list)}

    rewards = trainer._calculate_rewards(
        [{"adapter_id": 0}, {"adapter_id": 1}],
        ["p0", "p1"],
        ["alpha beta", "gamma delta"],
        [[1], [2]],
    )

    assert torch.allclose(rewards[:, 0], torch.tensor([1.0, 0.0]))
    assert torch.allclose(rewards[:, 1], torch.tensor([0.0, 0.0]))
    assert "rewards/diver_intrinsic_raw/mean" not in trainer._metrics["eval"]


def test_calculate_rewards_adds_merci_intrinsic_without_bonus_normalization(monkeypatch):
    from recipe.soft_prompt_pool.grpo_pool_trainer import SoftPromptPoolGRPOTrainer
    from trl.trainer.grpo_trainer import GRPOTrainer

    def fake_calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        torch = __import__("torch")
        return torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])

    monkeypatch.setattr(GRPOTrainer, "_calculate_rewards", fake_calculate_rewards)
    torch = __import__("torch")
    collections = __import__("collections")
    trainer = object.__new__(SoftPromptPoolGRPOTrainer)
    trainer.intrinsic_reward_weight = 0.1
    trainer.intrinsic_reward_method = "merci"
    trainer.intrinsic_reward_success_only = False
    trainer.cfn_model = DummyCallableCFNModel()
    trainer.cfn_processing_class = None
    trainer.model = DummyModel(training=True)
    trainer.reward_weights = torch.tensor([1.0, 0.1])
    trainer.accelerator = type("Accelerator", (), {"device": torch.device("cpu")})()
    trainer._metrics = {"train": collections.defaultdict(list)}

    rewards = trainer._calculate_rewards(
        [{"adapter_id": 0}, {"adapter_id": 0}, {"adapter_id": 0}],
        ["p0", "p0", "p0"],
        ["c0", "c1", "c2"],
        [[1], [2], [3]],
    )

    assert torch.allclose(rewards[:, 0], torch.tensor([1.0, 1.0, 0.0]))
    assert torch.allclose(rewards[:, 1], torch.tensor([0.25, 1.0, 4.0]))
    assert trainer._metrics["train"]["rewards/merci_intrinsic_raw/mean"]


def test_generate_single_turn_skips_empty_adapter_buckets_from_random_prior(monkeypatch):
    from recipe.soft_prompt_pool.grpo_pool_trainer import SoftPromptPoolGRPOTrainer
    from trl.trainer.grpo_trainer import GRPOTrainer

    calls = []

    def fake_generate_single_turn(self, prompt_ids, images, multimodal_fields):
        calls.append(prompt_ids)
        return [[101] for _ in prompt_ids], None

    monkeypatch.setattr(GRPOTrainer, "_generate_single_turn", fake_generate_single_turn)
    torch = __import__("torch")
    trainer = object.__new__(SoftPromptPoolGRPOTrainer)
    trainer.use_vllm_prompt_embeds = False
    trainer.pool_adapter_names = ["pool_001", "pool_002"]
    trainer.accelerator = DummyAccelerator(DummyPeftModel())
    trainer.model = object()
    trainer._generation_adapter_ids = torch.tensor([0, 0])

    completion_ids, logprobs = trainer._generate_single_turn([[1], [2]], None, {})

    assert calls == [[[1], [2]]]
    assert completion_ids == [[101], [101]]
    assert logprobs is None


def test_build_grouped_rollout_adapter_ids_allows_single_eval_rollout():
    adapter_ids = build_grouped_rollout_adapter_ids([0, 1], num_generations=1)

    assert adapter_ids.tolist() == [0, 1]


def test_build_grouped_rollout_adapter_ids_requires_complete_groups():
    try:
        build_grouped_rollout_adapter_ids([0, 0, 0, 1, 1], num_generations=4)
    except ValueError as error:
        assert "divisible" in str(error)
    else:
        raise AssertionError("Expected incomplete rollout groups to fail.")


def test_build_grouped_rollout_adapter_ids_requires_one_adapter_per_group():
    try:
        build_grouped_rollout_adapter_ids([0, 0, 1, 1], num_generations=4)
    except ValueError as error:
        assert "one soft-prompt adapter" in str(error)
    else:
        raise AssertionError("Expected mixed-adapter GRPO groups to fail.")


def test_select_default_prefix_pool_uses_first_two_prefixes():
    prefix_pool = select_default_prefix_pool(2)

    assert list(prefix_pool) == [1, 2]


def test_prefix_pool_configs_build_one_adapter_per_default_prefix():
    model_config = SoftPromptPoolModelConfig(
        base_model_name_or_path="dummy-model",
        tokenizer_name_or_path="dummy-tokenizer",
        prompt_tuning_num_virtual_tokens=4,
        prompt_tuning_tokenizer_name_or_path="dummy-tokenizer",
    )

    peft_configs = build_prompt_tuning_configs_from_pool(model_config, DEFAULT_PREFIX_POOL)

    assert sorted(peft_configs) == [f"pool_{index:03d}" for index in range(1, 9)]
    assert len(peft_configs) == 8


def test_expand_dataset_with_prefixes_creates_soft_prompt_prompt_rows():
    dataset = [{"prompt": "p0", "solution": "s0"}]
    expanded = expand_dataset_with_prefixes(dataset, ["pool_001", "pool_002"])

    assert len(expanded) == 2
    assert expanded[0]["adapter_id"] == 0
    assert expanded[0]["prefix_adapter"] == "pool_001"
    assert expanded[1]["adapter_id"] == 1
    assert expanded[1]["prefix_adapter"] == "pool_002"


def test_prefix_pool_main_rejects_single_prefix_mode():
    try:
        main(
            [
                "--model-name-or-path",
                "dummy-model",
                "--output-dir",
                "/tmp/soft-skill-grpo-pool-test",
                "--prefix-id",
                "1",
            ]
        )
    except ValueError as error:
        assert "uses all prefixes" in str(error)
    else:
        raise AssertionError("Expected prefix-pool GRPO to reject --prefix-id.")


def test_prefix_pool_main_rejects_nonzero_beta():
    try:
        main(
            [
                "--model-name-or-path",
                "dummy-model",
                "--output-dir",
                "/tmp/soft-skill-grpo-pool-test",
                "--num-generations",
                "4",
                "--beta",
                "0.01",
            ]
        )
    except ValueError as error:
        assert "beta 0.0" in str(error)
    else:
        raise AssertionError("Expected prefix-pool GRPO to reject nonzero beta.")


def test_prefix_pool_main_allows_diver_intrinsic_without_q_phi_model(monkeypatch):
    import recipe.soft_prompt_pool.main_grpo_prefix_pool as main_grpo_prefix_pool

    captured = {}

    def fake_load_dataset(*args, **kwargs):
        from datasets import Dataset

        return Dataset.from_list([{"problem": "Compute 1 + 1.", "solution": "\\boxed{2}"}])

    class DummyTokenizer:
        pad_token = "<pad>"
        eos_token = "<eos>"
        padding_side = "left"
        truncation_side = "left"

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

    class DummyCausalLM:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

    class DummyTrainer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def evaluate(self):
            pass

        def train(self, resume_from_checkpoint=None):
            raise AssertionError("initial eval only should skip training.")

    monkeypatch.setattr(main_grpo_prefix_pool, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(main_grpo_prefix_pool.AutoTokenizer, "from_pretrained", DummyTokenizer.from_pretrained)
    monkeypatch.setattr(main_grpo_prefix_pool.AutoModelForCausalLM, "from_pretrained", DummyCausalLM.from_pretrained)
    monkeypatch.setattr(main_grpo_prefix_pool, "initialize_prompt_pool_from_configs", lambda model, configs: model)
    monkeypatch.setattr(main_grpo_prefix_pool, "SoftPromptPoolGRPOTrainer", DummyTrainer)

    main(
        [
            "--model-name-or-path",
            "dummy-model",
            "--output-dir",
            "/tmp/soft-skill-grpo-pool-test",
            "--num-generations",
            "4",
            "--gradient-accumulation-steps",
            "4",
            "--intrinsic-reward-method",
            "diver",
            "--intrinsic-reward-weight",
            "0.1",
            "--initial-eval-only",
        ]
    )

    assert captured["intrinsic_reward_method"] == "diver"
    assert captured["intrinsic_reward_weight"] == 0.1
    assert captured["q_phi_model"] is None


def test_prefix_pool_main_rejects_merci_intrinsic_without_cfn_model():
    try:
        main(
            [
                "--model-name-or-path",
                "dummy-model",
                "--output-dir",
                "/tmp/soft-skill-grpo-pool-test",
                "--num-generations",
                "4",
                "--intrinsic-reward-method",
                "merci",
                "--intrinsic-reward-weight",
                "0.1",
            ]
        )
    except ValueError as error:
        assert "--cfn-model-name-or-path" in str(error)
    else:
        raise AssertionError("Expected MERCI intrinsic reward to require a CFN model path.")


def test_grpo_config_allows_non_four_generations_for_random_soft_prompt_prior():
    args = build_parser().parse_args(
        [
            "--model-name-or-path",
            "dummy-model",
            "--output-dir",
            "/tmp/soft-skill-grpo-test",
            "--num-generations",
            "8",
        ]
    )
    config = build_grpo_config(args)

    assert config.num_generations == 8


def test_grpo_config_accepts_one_eval_generation():
    args = build_parser().parse_args(
        [
            "--model-name-or-path",
            "dummy-model",
            "--output-dir",
            "/tmp/soft-skill-grpo-test",
            "--num-generations",
            "4",
            "--num-generations-eval",
            "1",
        ]
    )
    config = build_grpo_config(args)

    assert config.num_generations == 4
    assert config.num_generations_eval == 1


def test_parser_accepts_q_phi_intrinsic_reward_arguments():
    args = build_parser().parse_args(
        [
            "--model-name-or-path",
            "dummy-model",
            "--output-dir",
            "/tmp/soft-skill-grpo-test",
            "--q-phi-model-name-or-path",
            "dummy-q-phi",
            "--intrinsic-reward-weight",
            "0.1",
            "--intrinsic-reward-success-only",
        ]
    )

    assert args.q_phi_model_name_or_path == "dummy-q-phi"
    assert args.intrinsic_reward_method == "q_phi"
    assert args.intrinsic_reward_weight == 0.1
    assert args.intrinsic_reward_success_only is True


def test_parser_accepts_diver_intrinsic_reward_method():
    args = build_parser().parse_args(
        [
            "--model-name-or-path",
            "dummy-model",
            "--output-dir",
            "/tmp/soft-skill-grpo-test",
            "--intrinsic-reward-method",
            "diver",
            "--intrinsic-reward-weight",
            "0.1",
        ]
    )

    assert args.intrinsic_reward_method == "diver"
    assert args.intrinsic_reward_weight == 0.1


def test_parser_accepts_merci_intrinsic_reward_method():
    args = build_parser().parse_args(
        [
            "--model-name-or-path",
            "dummy-model",
            "--output-dir",
            "/tmp/soft-skill-grpo-test",
            "--intrinsic-reward-method",
            "merci",
            "--intrinsic-reward-weight",
            "0.1",
            "--cfn-model-name-or-path",
            "dummy-cfn",
            "--cfn-output-dim",
            "64",
        ]
    )

    assert args.intrinsic_reward_method == "merci"
    assert args.intrinsic_reward_weight == 0.1
    assert args.cfn_model_name_or_path == "dummy-cfn"
    assert args.cfn_output_dim == 64


def test_parser_accepts_success_only_intrinsic_reward_alias():
    args = build_parser().parse_args(
        [
            "--model-name-or-path",
            "dummy-model",
            "--output-dir",
            "/tmp/soft-skill-grpo-test",
            "--intrinsic-reward-only-on-success",
        ]
    )

    assert args.intrinsic_reward_success_only is True


def test_parser_freezes_q_phi_by_default():
    args = build_parser().parse_args(
        [
            "--model-name-or-path",
            "dummy-model",
            "--output-dir",
            "/tmp/soft-skill-grpo-test",
        ]
    )

    assert args.q_phi_learning_rate == 0.0


def test_vllm_eval_sampling_uses_deterministic_single_rollout():
    from recipe.soft_prompt_pool.grpo_pool_trainer import SoftPromptPoolGRPOTrainer

    trainer = object.__new__(SoftPromptPoolGRPOTrainer)
    trainer.model = DummyModel(training=False)
    trainer.max_completion_length = 2048
    trainer.max_completion_length_eval = 1024
    trainer.temperature = 1.0
    trainer.top_p = 0.9
    trainer.top_k = 50
    trainer.vllm_sampling_params_cls = DummySamplingParams

    sampling_params = trainer._build_vllm_sampling_params()

    assert sampling_params.kwargs == {
        "n": 1,
        "max_tokens": 1024,
        "temperature": 0,
        "top_p": 1.0,
        "top_k": -1,
    }
