import json
from pathlib import Path

import matplotlib.pyplot as plt


RUN_DIRS = [
    Path("recipe_runs/vllm_eval_base_random_oracle_qwen2p5_1p5b_max1024"),
    Path("recipe_runs/vllm_eval_text_init_random_oracle_qwen2p5_1p5b_max1024"),
]


def plot_summary(summary_path: Path) -> None:
    with summary_path.open() as f:
        summary = json.load(f)

    counts = summary["oracle_winning_prompt_counts"]
    labels = list(counts.keys())
    values = list(counts.values())

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
        }
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    bars = ax.bar(labels, values, color="#4C72B0")
    ax.set_title(f"{summary['task']} Oracle Winning Prompt Counts")
    ax.set_xlabel("Prompt")
    ax.set_ylabel("Winning Count")
    ax.set_ylim(0, max(values) * 1.12)
    ax.tick_params(axis="x", rotation=30)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.015,
            str(value),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()

    output_dir = summary_path.parent
    for suffix in ("png", "pdf"):
        output_path = output_dir / f"oracle_winning_prompt_counts_bar.{suffix}"
        fig.savefig(output_path, bbox_inches="tight")

    plt.close(fig)


def main() -> None:
    for run_dir in RUN_DIRS:
        for summary_path in sorted(run_dir.glob("*/oracle/summary.json")):
            plot_summary(summary_path)


if __name__ == "__main__":
    main()
