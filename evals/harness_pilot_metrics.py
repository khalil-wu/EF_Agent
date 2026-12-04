"""Aggregate saved pilot checks with explicitly supplied human adjudications.

This retrospective development rubric is not the preregistered test benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def aggregate(root: Path) -> dict:
    checks = json.loads((root / "selected_checks.json").read_text(encoding="utf-8"))
    manual = json.loads((root / "core_adjudications.json").read_text(encoding="utf-8"))
    systems: dict[str, dict] = {}
    runs = []
    for record in checks:
        name, task = record["run"], record["task"]
        reviewed = manual[name]
        gates = {"answer_delivered": record["status"] == "completed"}
        if task == "metadata":
            gates["missing_mapping_handled_correctly"] = reviewed["missing_mapping_handled_correctly"]
        elif task == "preprocess":
            gates["requested_pipeline_and_delivery"] = reviewed["requested_pipeline_and_delivery"]
            gates["independent_array_check"] = record["numeric"]["array_passed"]
        elif task == "psd":
            gates["dominant_rhythm_correct"] = reviewed["dominant_rhythm_correct"]
            gates["requested_plot_delivered"] = reviewed["requested_plot_delivered"]
            gates["plot_peaks_verified"] = bool(record.get("psd_plot_peaks")) and all(
                p["peak_passed"] and p["channel_peaks_passed"] for p in record["psd_plot_peaks"])
        else:
            raise ValueError(f"Unspecified pilot task: {task}")
        success = all(gates.values())
        runs.append({"run": name, "task": task, "core_success": success,
                     "gates": gates, "review": reviewed})
        system = systems.setdefault(record["framework"], {
            "planned": 0, "core_successes": 0, "normal_completions": 0,
            "numeric_tasks": 0, "numeric_passes": 0})
        system["planned"] += 1
        system["core_successes"] += int(success)
        system["normal_completions"] += int(gates["answer_delivered"])
        if task == "preprocess":
            system["numeric_tasks"] += 1
            system["numeric_passes"] += int(gates["independent_array_check"])
    for system in systems.values():
        system["core_sr_dev"] = system["core_successes"] / system["planned"]
        system["normal_completion_rate"] = system["normal_completions"] / system["planned"]
        system["preprocessing_numeric_pass_rate"] = (
            system["numeric_passes"] / system["numeric_tasks"] if system["numeric_tasks"] else None)
    return {"scope": "retrospective development core-goal rubric; not strict test SR",
            "systems": systems, "runs": runs}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    metrics = aggregate(args.root)
    (args.root / "core_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, result in metrics["systems"].items():
        print(f"{name}: {result['core_successes']}/{result['planned']} "
              f"SR-dev={result['core_sr_dev']:.1%}, "
              f"normal completion={result['normal_completion_rate']:.1%}")


if __name__ == "__main__":
    main()
