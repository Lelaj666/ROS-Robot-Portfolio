"""Continue stage 3a through faster incoming balls to the original velocity distribution."""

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
SOURCE_STATUS = BASE / "faster_incoming.status.json"
STATUS = BASE / "original_velocity.status.json"
PHASES = (
    ("bridge", 10000, 8812, "original_velocity_bridge.yaml", "3a · 加速来球过渡（10000轮）"),
    ("full", 40000, 8813, "original_velocity_full.yaml", "3a · 原版来球速度与方向（40000轮）"),
)


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save(state, **updates):
    state.update(updates, updated_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(STATUS, state)


def cuda_ready():
    try:
        result = subprocess.run(
            [PYTHON, "-c", "import torch; print(torch.cuda.is_available() and torch.cuda.device_count() >= 3)"],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        return result.returncode == 0 and result.stdout.strip() == "True"
    except subprocess.TimeoutExpired:
        return False


def stop_viewer(port):
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if b"scripts/k1/viewer.py" in args and b"--port" in args:
                index = args.index(b"--port")
                if index + 1 < len(args) and args[index + 1] == str(port).encode():
                    os.kill(int(proc.name), signal.SIGTERM)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass


def main():
    state = {
        "status": "waiting_for_faster_incoming", "source_status": str(SOURCE_STATUS),
        "requested_new_updates": sum(phase[1] for phase in PHASES),
        "completed_new_updates": 0, "phases": [],
    }
    save(state)
    while True:
        source_state = read(SOURCE_STATUS)
        if source_state.get("status") == "complete":
            source = Path(source_state["final_checkpoint"])
            if source.is_file() and cuda_ready():
                break
        if source_state.get("status") in {"contact_gate_failed", "training_stopped_early", "launch_failed"}:
            save(state, status="source_failed", source_error=source_state.get("status"))
            return
        time.sleep(60)

    environment = {key: value for key, value in os.environ.items()
                   if key.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}
    previous_port = 8811
    completed = 0
    for name, updates, port, config_name, label in PHASES:
        config = BASE / config_name
        if not config.is_file():
            save(state, status="config_missing", missing_config=str(config))
            return
        stop_viewer(previous_port)
        command = [
            PYTHON, "-u", "scripts/k1/launch_stage3_slow_ball_10000.py",
            "--checkpoint", str(source), "--yaml", str(config),
            "--iterations", str(updates), "--eval_every", "1000",
            "--port", str(port), "--tag", f"stage3a_original_velocity_{name}",
            "--curriculum_stage", "3a", "--label", label,
            "--viewer_device", "cuda:2", "--train_device", "cuda:1",
            "--eval_device", "cuda:0", "--eval_asset_root", str(BASE / "nucleus"),
            "--prior_updates", str(completed), "--total_updates", str(completed + updates),
            "--objective", "Increase pre-kick incoming ball speed and lateral direction to the original Stage 3 distribution while preserving shooting and contact",
        ]
        launched = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True)
        print(launched.stdout, flush=True)
        match = re.search(r"record=(\S+)", launched.stdout)
        if launched.returncode or match is None:
            save(state, status="launch_failed", failed_phase=name,
                 error=(launched.stderr or launched.stdout)[-3000:])
            return
        record = Path(match.group(1))
        phase = {"name": name, "updates": updates, "config": str(config),
                 "record": str(record), "viewer_port": port,
                 "viewer_id": read(record).get("viewer_id")}
        state["phases"].append(phase)
        save(state, status="training", active_phase=name, active_record=str(record),
             source_checkpoint=str(source))
        while True:
            progress = read(record.with_suffix(".status.json"))
            done = int(progress.get("segment_completed_new_updates", 0))
            save(state, completed_new_updates=completed + done)
            if progress.get("status") in {"complete", "complete_with_evaluation_error"}:
                evaluations = [row for row in progress.get("evaluations", [])
                               if row.get("status") == "evaluated"]
                phase["final_contact_rate"] = (evaluations[-1].get("ball_task", {}).get("registered_contact_rate")
                                               if evaluations else None)
                if name == "bridge" and evaluations:
                    recent_contact = max(
                        row.get("ball_task", {}).get("registered_contact_rate", 0.0)
                        for row in evaluations[-3:]
                    )
                    if recent_contact < 0.40:
                        save(state, status="contact_gate_failed", failed_phase=name,
                             reason=f"Recent registered contact rate {recent_contact:.3f} < 0.40")
                        return
                final_number = int(source.stem.split("_")[-1]) + updates - 1
                checkpoint = Path(progress["run_directory"]) / f"model_{final_number}.pt"
                if not checkpoint.is_file():
                    save(state, status="checkpoint_missing", expected_checkpoint=str(checkpoint))
                    return
                phase["final_checkpoint"] = str(checkpoint)
                source = checkpoint
                completed += updates
                save(state, completed_new_updates=completed)
                break
            if progress.get("status") == "training_stopped_early":
                save(state, status="training_stopped_early", failed_phase=name)
                return
            time.sleep(30)
        previous_port = port
    save(state, status="complete", active_phase=None, final_checkpoint=str(source))


if __name__ == "__main__":
    main()
