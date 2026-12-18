"""Track joint-cleanup evaluations and retain the source if shooting regresses."""

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from watch_training import write_json


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "logs/k1_training/stage3a_joint_cleanup_20261210T095630Z.status.json"
SOURCE = ROOT / "logs/rsl_rl/k1_flat/2026-12-04_10-29-09_k1_stage3a_original_velocity_full_40000/model_409300.pt"
BASE_DIAG = ROOT / "logs/k1_validation/stage3a_original_velocity_full_20261204T102857Z/model_409300.diagnostics.npz"
OUT = ROOT / "outputs/stage3a_joint_cleanup_20261210/selection.status.json"


def load(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def arm_error(path):
    with np.load(path) as data:
        names = [str(name) for name in data["joint_names"]]
        ids = [i for i, name in enumerate(names) if "Shoulder" in name or "Elbow" in name]
        delta = np.abs(data["actual"][..., ids] - data["reference"][..., ids])
        return float(delta[data["active"]].mean())


def main():
    baseline_arm = arm_error(BASE_DIAG)
    last = None
    while True:
        run = load(RUN)
        evaluations = []
        for item in run.get("evaluations", []):
            if item.get("status") != "evaluated":
                continue
            checkpoint = Path(item["checkpoint"])
            diagnostics = Path(item["report"]).with_suffix(".diagnostics.npz")
            if not checkpoint.is_file() or not diagnostics.is_file():
                continue
            metrics = item.get("ball_task", {})
            row = {
                "checkpoint": str(checkpoint),
                "registered_contact_rate": metrics.get("registered_contact_rate"),
                "goal_success_rate": metrics.get("goal_success_rate"),
                "arm_joint_mae_rad": arm_error(diagnostics),
            }
            row["qualified"] = (
                row["registered_contact_rate"] is not None
                and row["goal_success_rate"] is not None
                and row["registered_contact_rate"] >= 0.80
                and row["goal_success_rate"] >= 0.65
                and row["arm_joint_mae_rad"] <= baseline_arm * 0.8
            )
            evaluations.append(row)
        qualified = [row for row in evaluations if row["qualified"]]
        selected = min(qualified, key=lambda row: (row["arm_joint_mae_rad"], -row["goal_success_rate"])) if qualified else None
        state = {
            "status": "complete" if run.get("status") in {"complete", "complete_with_evaluation_error"} else "monitoring",
            "source_checkpoint": str(SOURCE), "baseline_arm_joint_mae_rad": baseline_arm,
            "minimum_contact_rate": 0.80, "minimum_goal_success_rate": 0.65,
            "minimum_arm_error_reduction": 0.20,
            "selected_checkpoint": selected["checkpoint"] if selected else str(SOURCE),
            "selection_reason": "qualified_joint_improvement" if selected else "source_retained",
            "evaluations": evaluations,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        encoded = json.dumps(state, ensure_ascii=False, sort_keys=True)
        if encoded != last:
            write_json(OUT, state)
            last = encoded
        if state["status"] == "complete" or run.get("status") == "training_stopped_early":
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
