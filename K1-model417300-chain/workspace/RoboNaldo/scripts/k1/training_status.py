"""Read live training iterations for the browser without touching the trainer."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time

from watch_training import process_running, read_progress

ROOT = Path(__file__).resolve().parents[2]
TRAINING_RECORD = ROOT / "logs/k1_training/current_run.json"
MONITOR_STATUS = ROOT / "logs/k1_training/status.json"


def read_training_status(record_path=TRAINING_RECORD, monitor_path=MONITOR_STATUS):
    """Report new PPO updates in this run, separately from checkpoint index labels."""
    try:
        record = json.loads(record_path.read_text())
        segment_total = int(record["max_iterations"])
        prior_updates = int(record.get("completed_updates_before_run", 0))
        total = int(record.get("total_update_target", segment_total + prior_updates))
        pid = int(record["pid"])
        if total < 1:
            raise ValueError("Invalid iteration target")
        resume = re.fullmatch(r"model_(\d+)\.pt", record.get("resume_checkpoint") or "")
        if record.get("resume_run") and resume is None:
            raise ValueError("The starting iteration label is unknown")
        start = int(resume[1]) if resume else 0
        directory, iteration, tail = read_progress(record)
        try:
            monitor = json.loads(monitor_path.read_text())
            if monitor.get("training_pid") != pid:
                monitor = {}
        except (OSError, ValueError):
            monitor = {}
        if iteration is None:
            iteration = monitor.get("latest_iteration_label")
        segment_completed = max(0, min(segment_total, int(iteration) - start + 1)) if iteration is not None else 0
        completed = min(total, prior_updates + segment_completed)
        running = process_running(pid)
        if running:
            status = "training" if iteration is not None else "starting"
        elif completed >= total:
            status = ("evaluating" if monitor.get("status") == "training_complete_evaluating"
                      else "complete")
        elif total > prior_updates + segment_total and completed >= prior_updates + segment_total:
            status = "handoff"
        else:
            status = "stopped"
        eta = re.findall(r"ETA:\s*(\d+:\d+:\d+)", tail)
        log_age = max(0.0, time.time() - Path(record["log"]).stat().st_mtime)
        return {"available": True, "status": status, "running": running,
                "stage": record.get("stage", "tracking"),
                "curriculum_stage": record.get("curriculum_stage", "1a"),
                "stage_label": record.get("stage_label"),
                "completed_new_updates": completed, "requested_new_updates": total,
                "percent": round(100.0 * completed / total, 2),
                "latest_iteration_label": iteration,
                "run_name": directory.name if directory else record.get("run_name"),
                "eta": eta[-1] if eta and running and total == prior_updates + segment_total else None,
                "waiting_for_update": running and log_age > 30,
                "sampled_at_utc": datetime.now(timezone.utc).isoformat()}
    except (OSError, ValueError, KeyError, TypeError):
        return {"available": False, "status": "unavailable"}
