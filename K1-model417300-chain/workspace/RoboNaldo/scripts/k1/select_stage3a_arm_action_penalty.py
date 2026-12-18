"""Choose a less saturated arm policy only when its shooting stays strong."""

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from watch_training import write_json


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "logs/k1_training/stage3a_arm_action_penalty_20261211T012309Z.status.json"
SOURCE = ROOT / "logs/rsl_rl/k1_flat/2026-12-10_09-56-41_k1_stage3a_joint_cleanup_5000/model_412300.pt"
BASE_DIAG = ROOT / "logs/k1_validation/stage3a_joint_cleanup_20261210T095630Z/model_412300.diagnostics.npz"
OUT = ROOT / "outputs/stage3a_arm_action_penalty_20261211/selection.status.json"


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def arm_metrics(path):
    with np.load(path) as data:
        names = [str(value) for value in data["joint_names"]]
        ids = [i for i, name in enumerate(names) if "Shoulder" in name or "Elbow" in name]
        actual = data["actual"][..., ids]
        reference = data["reference"][..., ids]
        lower = data["position_limits"][:, ids, 0][None]
        upper = data["position_limits"][:, ids, 1][None]
        active = data["active"]
        error = np.abs(actual - reference)[active]
        near_limit = ((actual - lower) < 0.05) | ((upper - actual) < 0.05)
        return float(error.mean()), float(near_limit[active].mean())


def main():
    baseline_error, baseline_saturation = arm_metrics(BASE_DIAG)
    while True:
        run = read(RUN)
        evaluations = []
        for item in run.get("evaluations", []):
            if item.get("status") != "evaluated":
                continue
            checkpoint = Path(item["checkpoint"])
            diagnostics = Path(item["report"]).with_suffix(".diagnostics.npz")
            if not checkpoint.is_file() or not diagnostics.is_file():
                continue
            error, saturation = arm_metrics(diagnostics)
            ball = item.get("ball_task", {})
            row = {"checkpoint": str(checkpoint),
                   "arm_joint_mae_rad": error, "arm_limit_rate": saturation,
                   "registered_contact_rate": ball.get("registered_contact_rate"),
                   "goal_success_rate": ball.get("goal_success_rate")}
            row["qualified"] = (
                row["registered_contact_rate"] is not None
                and row["goal_success_rate"] is not None
                and row["registered_contact_rate"] >= 0.80
                and row["goal_success_rate"] >= 0.70
                and error <= baseline_error * 0.85
                and saturation <= baseline_saturation * 0.75
            )
            evaluations.append(row)
        qualified = [row for row in evaluations if row["qualified"]]
        selected = min(qualified, key=lambda row: (row["arm_limit_rate"], row["arm_joint_mae_rad"],
                                                   -row["goal_success_rate"])) if qualified else None
        status = run.get("status")
        output = {
            "status": "complete" if status in {"complete", "complete_with_evaluation_error"} else
                      "training_stopped_early" if status == "training_stopped_early" else "monitoring",
            "source_checkpoint": str(SOURCE),
            "baseline_arm_joint_mae_rad": baseline_error,
            "baseline_arm_limit_rate": baseline_saturation,
            "selected_checkpoint": selected["checkpoint"] if selected else str(SOURCE),
            "selection_reason": "qualified_arm_improvement" if selected else "source_retained",
            "minimum_contact_rate": 0.80, "minimum_goal_success_rate": 0.70,
            "minimum_arm_error_reduction": 0.15, "minimum_arm_limit_reduction": 0.25,
            "evaluations": evaluations,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_json(OUT, output)
        if output["status"] != "monitoring":
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
