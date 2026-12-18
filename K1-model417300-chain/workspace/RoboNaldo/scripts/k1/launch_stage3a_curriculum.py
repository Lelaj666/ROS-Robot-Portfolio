"""Continue K1 stage 3a with gated, near-to-far moving-ball segments."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

import yaml

from watch_training import write_json


ROOT = Path(__file__).resolve().parents[2]
PYTHON = "/workspace/miniforge3/envs/robonaldo/bin/python"
SOURCE = ROOT / "logs/rsl_rl/k1_flat/2026-11-26_02-10-53_k1_static_ball_jitter_stability_50000_50000/model_271300.pt"
BASE = SOURCE.parent / "params/task_params.yaml"
OUT = ROOT / "outputs/stage3a_dynamic_ball_curriculum_20261201"
STATUS = OUT / "curriculum.status.json"
ASSET_ROOT = OUT / "nucleus"

# (name, new updates, spawn y, max initial ball speed, static share, adapt, min contact)
PHASES = (
    ("near_slow", 5000, 0.70, 0.03, 0.60, False, 0.10),
    ("near_moving", 10000, 0.90, 0.05, 0.40, True, 0.07),
    ("middle_moving", 15000, 1.15, 0.08, 0.25, True, 0.05),
    ("far_moving", 25000, 1.40, 0.12, 0.20, True, 0.03),
    ("full_1m", 45000, 1.70, 0.15, 0.20, True, 0.0),
)


def make_yaml(name, y, speed, static_share, adapt):
    params = yaml.safe_load(BASE.read_text())
    params["ball_init_state_pos"][1] = y
    params["init_vel_range"] = speed
    params["static_ball_probability"] = static_share
    params["init_pos_range"] = 0.12
    params["adapt_motion_flag"] = adapt
    # Keep the reference walking toward the ball before its kick frame. With
    # jump_flag, the motion clock waits at frame zero for an incoming ball.
    params["jump_flag"] = False
    params["critical_frame_adaptive_sampling"] = False
    params["critical_frame_sampling_window"] = 0
    if adapt:
        params["lambda_factor"] = 0.7
        params["motion_weight"] = 0.7
        params["termination_overrides"]["ee_body_pos"]["threshold"] = {
            "left_ankle_roll_link": 0.65,
            "right_ankle_roll_link": 0.65,
            "left_wrist_yaw_link": 0.55,
            "right_wrist_yaw_link": 0.55,
        }
        params["ee_termination_reward_threshold"] = 0.65
        goal = params["reward_overrides"]["goal"]
        goal["robot_feet_ball_distance"] = {"weight": 4.0, "params": {"std": 0.8}}
        goal["robot_com_ball_distance"] = {"weight": 3.0, "params": {"std": 0.8}}
        goal["robot_head_torso_ball_distance"] = {"weight": 2.0, "params": {"std": 0.8}}
        goal["cmd_velocity_tracking"] = {"weight": 2.0, "params": {"max_vel": 0.7, "std": 0.5}}
    path = OUT / f"{name}.yaml"
    path.write_text(yaml.safe_dump(params, sort_keys=False))
    return path


def read_status(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def best_recent_contact(evaluations):
    recent = [item for item in evaluations if item.get("status") == "evaluated"][-3:]
    return max((item.get("ball_task", {}).get("registered_contact_rate", 0.0) for item in recent), default=0.0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = SOURCE
    completed = 0
    state = {"status": "starting", "source": str(SOURCE), "requested_new_updates": 100000,
             "completed_new_updates": 0, "phases": [], "started_at_utc": datetime.now(timezone.utc).isoformat()}
    write_json(STATUS, state)
    env = {key: value for key, value in os.environ.items()
           if key.lower() not in {"http_proxy", "https_proxy", "all_proxy"}}
    previous_viewer_pid = None
    for number, (name, updates, y, speed, static_share, adapt, min_contact) in enumerate(PHASES, 1):
        config = make_yaml(name, y, speed, static_share, adapt)
        tag = f"stage3a_curriculum_{number}_{name}"
        port = 8805 + number
        command = [PYTHON, "-u", "scripts/k1/launch_stage3_slow_ball_10000.py",
                   "--checkpoint", str(source), "--yaml", str(config),
                   "--iterations", str(updates), "--eval_every", "1000",
                   "--port", str(port), "--tag", tag, "--curriculum_stage", "3a",
                   "--label", f"3a · 动态球由近到远 {number}/5（{y:.2f}米）",
                   "--viewer_device", "cuda:2", "--train_device", "cuda:1",
                   "--eval_device", "cuda:0", "--eval_asset_root", str(ASSET_ROOT),
                   "--prior_updates", str(completed),
                   "--total_updates", str(completed + updates),
                   "--objective", "Maintain foot contact and loft while increasing moving-ball distance"]
        started = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
        print(started.stdout, flush=True)
        if started.returncode:
            state.update(status="launch_failed", failed_phase=name, error=started.stderr[-3000:])
            write_json(STATUS, state)
            return
        record_match = re.search(r"record=(\S+)", started.stdout)
        viewer_match = re.search(r"VIEWER_READY pid=(\d+)", started.stdout)
        if not record_match or not viewer_match:
            state.update(status="launch_failed", failed_phase=name, error="Launcher did not report record and viewer")
            write_json(STATUS, state)
            return
        record = Path(record_match.group(1))
        viewer_pid = int(viewer_match.group(1))
        if previous_viewer_pid is not None:
            try:
                os.kill(previous_viewer_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        previous_viewer_pid = viewer_pid
        phase = {"name": name, "updates": updates, "spawn_y_m": y,
                 "ball_speed_range_mps": [-speed, speed], "static_share": static_share,
                 "config": str(config), "record": str(record), "viewer_port": port,
                 "viewer_id": json.loads(record.read_text())["viewer_id"]}
        state["phases"].append(phase)
        state.update(status="training", active_phase=name, active_record=str(record))
        write_json(STATUS, state)
        status_path = record.with_suffix(".status.json")
        while True:
            progress = read_status(status_path)
            phase_done = int(progress.get("segment_completed_new_updates", 0))
            state["completed_new_updates"] = completed + phase_done
            state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(STATUS, state)
            evaluations = progress.get("evaluations", [])
            if phase_done >= 3000 and len(evaluations) >= 3 and best_recent_contact(evaluations) == 0.0:
                training_pid = json.loads(record.read_text())["pid"]
                try:
                    os.kill(training_pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
                state.update(status="contact_gate_failed", failed_phase=name,
                             reason="No registered foot-ball contact in the last three 64-episode evaluations")
                write_json(STATUS, state)
                return
            if progress.get("status") in {"complete", "complete_with_evaluation_error"}:
                contact = best_recent_contact(evaluations)
                phase["final_contact_rate"] = contact
                if contact < min_contact:
                    state.update(status="contact_gate_failed", failed_phase=name,
                                 reason=f"Recent registered contact rate {contact:.3f} < {min_contact:.3f}")
                    write_json(STATUS, state)
                    return
                checkpoint = Path(progress["run_directory"]) / f"model_{int(source.stem.split('_')[-1]) + updates - 1}.pt"
                if not checkpoint.is_file():
                    state.update(status="checkpoint_missing", failed_phase=name, expected_checkpoint=str(checkpoint))
                    write_json(STATUS, state)
                    return
                phase["final_checkpoint"] = str(checkpoint)
                source = checkpoint
                completed += updates
                state["completed_new_updates"] = completed
                write_json(STATUS, state)
                break
            if progress.get("status") == "training_stopped_early":
                state.update(status="training_stopped_early", failed_phase=name)
                write_json(STATUS, state)
                return
            time.sleep(30)
    state.update(status="complete", final_checkpoint=str(source), active_phase=None)
    write_json(STATUS, state)


if __name__ == "__main__":
    main()
