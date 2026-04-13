import hashlib
import random

from .pool_utils import select_adapter_ids


def ensure_adapter_ids(dataset, pool_size, selection_policy, step=0, seed=0):
    if "adapter_id" in dataset.column_names:
        return dataset

    adapter_ids = select_adapter_ids(
        batch_size=len(dataset),
        step=step,
        policy=selection_policy,
        stats={"pool_size": pool_size, "seed": seed},
    )
    return dataset.add_column("adapter_id", adapter_ids)


def prepare_math_lighteval_dataset(dataset):
    dataset = dataset.filter(lambda example: bool(example["problem"]) and bool(example["solution"]))
    dataset = dataset.map(lambda example: {"prompt": example["problem"], "completion": example["solution"]})
    dataset = dataset.remove_columns(["problem", "solution"])
    return dataset.select_columns(["prompt", "completion", "level", "type"])


def assign_dataset_adapter_ids(dataset, pool_size, assignment_policy, seed=0):
    if "adapter_id" in dataset.column_names:
        return dataset

    if assignment_policy == "hash":
        adapter_ids = [
            int(hashlib.sha256(example["prompt"].encode("utf-8")).hexdigest(), 16) % pool_size + 1
            for example in dataset
        ]
    elif assignment_policy == "random":
        rng = random.Random(seed)
        adapter_ids = [rng.randrange(pool_size) + 1 for _ in range(len(dataset))]
    else:
        raise ValueError(f"Unsupported assignment policy: {assignment_policy}")

    return dataset.add_column("adapter_id", adapter_ids)
