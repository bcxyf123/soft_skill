import json
from datetime import datetime, timezone
from pathlib import Path


def save_summary_json(path, summary):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = dict(summary)
    payload.setdefault("timestamp", datetime.now(timezone.utc).isoformat())

    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def save_example_traces_jsonl(path, traces):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w") as handle:
        for trace in traces:
            handle.write(json.dumps(trace, sort_keys=True) + "\n")


def build_stage_comparison_summary(stage_summaries):
    if not stage_summaries:
        return {"task": None, "stages": {}, "stage_order": [], "best_stage": None}

    stage_order = []
    stages = {}
    for summary in stage_summaries:
        stage = summary["stage"]
        stage_order.append(stage)
        stages[stage] = summary

    best_stage = max(stage_summaries, key=lambda summary: summary.get("accuracy", 0.0))["stage"]

    return {
        "task": stage_summaries[0].get("task"),
        "stages": stages,
        "stage_order": stage_order,
        "best_stage": best_stage,
    }
