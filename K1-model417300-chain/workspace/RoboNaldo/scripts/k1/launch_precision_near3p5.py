"""Launch the 3.5 m neighborhood aerial-accuracy training branch."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from urllib.request import urlopen

from watch_training import process_running, read_progress, write_json

ROOT = Path(__file__).resolve().parents[2]
PYTHON = "/workspace/miniforge3/envs/robonaldo/bin/python"
SOURCE = ROOT / "logs/rsl_rl/k1_flat/2026-11-12_08-03-31_k1_stage2b_fixed_3p5m_continue_3000/model_108800.pt"
MOTION = ROOT / "motions/k1_right_kick_natural_arm_swing_v3.npz"
YAML = ROOT / "source/whole_body_tracking/whole_body_tracking/tasks/tracking/yaml/k1_right_kick/task_legs_params_loft_precision_near3p5.yaml"
VIEWS = ROOT / "scripts/k1/viewer_views.json"
PORT = 8779


def spawn(command, log):
    env = os.environ.copy()
    for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(name, None)
    with log.open("w") as stream:
        return subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True).pid


def main():
    for path in (SOURCE, MOTION, YAML):
        if not path.is_file():
            raise FileNotFoundError(path)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", PORT))
    import torch
    if torch.cuda.device_count() < 3:
        raise RuntimeError("Training and viewer require CUDA devices 1 and 2")
    checkpoint = torch.load(SOURCE, map_location="cpu", weights_only=False)
    if checkpoint["iter"] != 108800 or not all(
        torch.isfinite(value).all().item() for value in checkpoint["model_state_dict"].values()
        if torch.is_tensor(value)
    ):
        raise RuntimeError("Source checkpoint is invalid")
    del checkpoint
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    view_id = f"stage2b_precision_{stamp.lower()}"
    log = ROOT / f"logs/k1_training/stage2b_precision_{stamp}.log"
    record_path = log.with_suffix(".json")
    command = [PYTHON, "-u", "scripts/rsl_rl/train.py", "--task",
               "Tracking-Body-Frame-Flat-K1-v0", "--motion_file", str(MOTION),
               "--yaml", str(YAML), "--num_envs", "1024", "--max_iterations", "3000",
               "--logger", "tensorboard", "--run_name", "k1_stage2b_precision_near3p5_3000",
               "--headless", "--device", "cuda:1", "--kit_args=--/renderer/multiGpu/enabled=false",
               "--resume", "--load_run", SOURCE.parent.name, "--checkpoint", SOURCE.name]
    pid = spawn(command, log)
    record = {"pid": pid, "command": command, "log": str(log), "started_at_utc": stamp,
              "num_envs": 1024, "max_iterations": 3000, "device": "cuda:1", "stage": "task",
              "curriculum_stage": "2b", "stage_label": "2b · 近距随机目标腾空精度（3000轮）",
              "ball_enabled": True, "resume_run": SOURCE.parent.name,
              "resume_checkpoint": SOURCE.name, "noise_std_override": None,
              "noise_std_rad_override": None, "policy_convergence_evaluated": False,
              "yaml": str(YAML), "completed_updates_before_run": 0,
              "total_update_target": 3000, "motion_file": str(MOTION),
              "motion_sha256": hashlib.sha256(MOTION.read_bytes()).hexdigest(),
              "source_checkpoint_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "viewer_id": view_id, "viewer_port": PORT,
              "objective": "First-flight target accuracy around [0,3.5,0.3] m after a verified lofted kick"}
    write_json(record_path, record)
    monitor = [PYTHON, "-u", "scripts/k1/watch_training.py", "--record", str(record_path),
               "--eval_every", "500", "--eval_device", "cuda:1", "--eval_num_envs", "64",
               "--eval_start_frames", "0", "--eval_seed", "123", "--continue_after_goal",
               "--skip_final_video", "--viewer_port", str(PORT), "--isolated"]
    monitor_pid = spawn(monitor, log.with_suffix(".monitor.log"))
    print(f"TRAINER_STARTED pid={pid} monitor={monitor_pid} record={record_path}", flush=True)
    run_directory = None
    for _ in range(120):
        run_directory, _, _ = read_progress(record)
        if run_directory is not None and (run_directory / "params/task_params.yaml").is_file():
            break
        if not process_running(pid):
            raise RuntimeError(f"Trainer exited during startup: {log}")
        time.sleep(5)
    else:
        raise RuntimeError("Training run directory did not appear")
    initial = run_directory / SOURCE.name
    if not initial.exists():
        shutil.copy2(SOURCE, initial)
    viewer = [PYTHON, "-u", "scripts/k1/viewer.py", "--checkpoint", str(initial),
              "--port", str(PORT), "--motion", str(MOTION),
              "--yaml", str(run_directory / "params/task_params.yaml"),
              "--training_record", str(record_path), "--headless", "--device", "cuda:2",
              "--kit_args=--/renderer/multiGpu/enabled=false"]
    viewer_pid = spawn(viewer, log.with_suffix(".viewer.log"))
    for _ in range(120):
        try:
            with urlopen(f"http://127.0.0.1:{PORT}/api/status", timeout=2) as response:
                if json.load(response).get("phase") == "ready":
                    break
        except (OSError, ValueError):
            pass
        time.sleep(5)
    else:
        raise RuntimeError("Precision viewer did not become ready")
    config = json.loads(VIEWS.read_text())
    config["views"].append({"id": view_id, "label": "2b · 近距随机目标腾空精度",
                            "port": PORT, "training_record": str(record_path)})
    config["default_view"] = view_id
    write_json(VIEWS, config)
    print(f"VIEWER_READY pid={viewer_pid} url=http://localhost:18766/?view={view_id}", flush=True)


if __name__ == "__main__":
    main()
