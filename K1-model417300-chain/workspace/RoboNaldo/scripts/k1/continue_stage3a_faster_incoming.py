"""Continue completed stage 3a with a faster incoming ball."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

from watch_training import write_json


ROOT = Path(__file__).resolve().parents[2]
PYTHON = "/workspace/miniforge3/envs/robonaldo/bin/python"
BASE = ROOT / "outputs/stage3a_dynamic_ball_curriculum_20261201"
SOURCE_STATUS = ROOT / "logs/k1_training/stage3a_curriculum_5_full_1m_moving_only_20261202T112842Z.status.json"
CONFIG = BASE / "full_1m_faster_incoming.yaml"
STATUS = BASE / "faster_incoming.status.json"
PORT = 8811


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def update(state, **values):
    state.update(values, updated_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(STATUS, state)


def cuda_ready():
    probe = subprocess.run([PYTHON, "-c", "import torch; print(torch.cuda.is_available() and torch.cuda.device_count() >= 3)"],
                           cwd=ROOT, capture_output=True, text=True, timeout=30)
    return probe.returncode == 0 and probe.stdout.strip() == "True"


def main():
    state = {"status": "waiting_for_source_and_gpu", "source_training_status": str(SOURCE_STATUS),
             "config": str(CONFIG), "new_updates": 5000,
             "incoming_y_speed_mps": [0.20, 0.50],
             "previous_incoming_y_speed_mps": [0.05, 0.25]}
    update(state)
    while True:
        source_state = read(SOURCE_STATUS)
        if source_state.get("status") in {"complete", "complete_with_evaluation_error"}:
            source = Path(source_state["run_directory"]) / "model_371295.pt"
            if source.is_file() and cuda_ready():
                break
        if source_state.get("status") == "training_stopped_early":
            update(state, status="source_stopped_early")
            return
        time.sleep(60)
    old_viewer = 449998
    try:
        cmdline = Path(f"/proc/{old_viewer}/cmdline").read_bytes()
        if b"scripts/k1/viewer.py" in cmdline and b"8810" in cmdline:
            os.kill(old_viewer, signal.SIGTERM)
    except FileNotFoundError:
        pass
    command = [PYTHON, "-u", "scripts/k1/launch_stage3_slow_ball_10000.py",
               "--checkpoint", str(source), "--yaml", str(CONFIG),
               "--iterations", "5000", "--eval_every", "1000", "--port", str(PORT),
               "--tag", "stage3a_faster_incoming", "--curriculum_stage", "3a",
               "--label", "3a · 1.7米加速来球（5000轮）",
               "--viewer_device", "cuda:2", "--train_device", "cuda:1",
               "--eval_device", "cuda:0", "--eval_asset_root", str(BASE / "nucleus"),
               "--objective", "Increase pre-kick incoming ball speed from 0.05-0.25 to 0.20-0.50 m/s while retaining contact and goal-line accuracy"]
    env = {key: value for key, value in os.environ.items()
           if key.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}
    started = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    print(started.stdout, flush=True)
    if started.returncode:
        update(state, status="launch_failed", error=started.stderr[-3000:])
        return
    match = re.search(r"record=(\S+)", started.stdout)
    if match is None:
        update(state, status="launch_failed", error="Launcher did not return a training record")
        return
    record = Path(match.group(1))
    update(state, status="training", source_checkpoint=str(source),
           training_record=str(record), viewer_id=read(record).get("viewer_id"))
    status_path = record.with_suffix(".status.json")
    while True:
        progress = read(status_path)
        evaluations = [row for row in progress.get("evaluations", []) if row.get("status") == "evaluated"]
        done = int(progress.get("segment_completed_new_updates", 0))
        update(state, completed_new_updates=done)
        if done >= 3000 and len(evaluations) >= 3:
            recent = evaluations[-3:]
            contact = max(row.get("ball_task", {}).get("registered_contact_rate", 0.0) for row in recent)
            if contact < 0.50:
                try:
                    os.kill(read(record)["pid"], signal.SIGINT)
                except ProcessLookupError:
                    pass
                update(state, status="contact_gate_failed", reason=f"Registered contact dropped to {contact:.3f}")
                return
        if progress.get("status") in {"complete", "complete_with_evaluation_error"}:
            final = Path(progress["run_directory"]) / "model_376294.pt"
            update(state, status="complete", final_checkpoint=str(final))
            return
        if progress.get("status") == "training_stopped_early":
            update(state, status="training_stopped_early")
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
