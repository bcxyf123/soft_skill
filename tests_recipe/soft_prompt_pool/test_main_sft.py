import json

from recipe.soft_prompt_pool.main_sft import build_parser, load_prefix_pool_json


def test_load_prefix_pool_json_accepts_mapping(tmp_path):
    pool_path = tmp_path / "prefix_pool.json"
    pool_path.write_text(json.dumps({"1": "Strategy one.", "2": "Strategy two."}))

    prefix_pool = load_prefix_pool_json(pool_path)

    assert prefix_pool == {1: "Strategy one.", 2: "Strategy two."}


def test_load_prefix_pool_json_accepts_list(tmp_path):
    pool_path = tmp_path / "prefix_pool.json"
    pool_path.write_text(json.dumps(["Strategy one.", "Strategy two."]))

    prefix_pool = load_prefix_pool_json(pool_path)

    assert prefix_pool == {1: "Strategy one.", 2: "Strategy two."}


def test_parser_accepts_prefix_pool_arguments():
    args = build_parser().parse_args(
        [
            "--model-name-or-path",
            "dummy-model",
            "--output-dir",
            "/tmp/soft-skill-sft-test",
            "--prefix-pool-json",
            "/tmp/prefix_pool.json",
        ]
    )

    assert args.prefix_pool_json == "/tmp/prefix_pool.json"
    assert args.prompt_pool_checkpoint is None
