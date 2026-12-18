"""Launch the 10,000-update slow-horizontal-ball stage-3 bridge."""

import argparse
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
MOTION = ROOT / "motions/k1_right_kick_natural_arm_swing_v3.npz"
YAML = ROOT / "source/whole_body_tracking/whole_body_tracking/tasks/tracking/yaml/k1_right_kick/task_legs_params_stage3_slow_ball_bridge.yaml"
VIEWS = ROOT / "scripts/k1/viewer_views.json"
PORT = 8781


def spawn(command, log):
    env = os.environ.copy()
    for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(name, None)
    with log.open("w") as stream:
        return subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True).pid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--yaml", type=Path, default=YAML)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--label", default="3 · 慢速运动球过渡（10000轮）")
    parser.add_argument("--tag", default="stage3_slow_ball")
    parser.add_argument("--curriculum_stage", default="3")
    parser.add_argument("--viewer_device", default="cuda:2")
    parser.add_argument("--train_device", default="cuda:1")
    parser.add_argument("--eval_device", default=None)
    parser.add_argument("--eval_asset_root", type=Path, default=None)
    parser.add_argument("--prior_updates", type=int, default=0)
    parser.add_argument("--total_updates", type=int, default=None)
    parser.add_argument("--objective", default="Increase measured first-flight launch speed while preserving contact, loft and direction")
    args = parser.parse_args()
    if args.eval_asset_root is None and args.tag.startswith("stage3a_curriculum_"):
        local_asset_root = ROOT / "outputs/stage3a_dynamic_ball_curriculum_20261201/nucleus"
        if local_asset_root.is_dir():
            args.eval_asset_root = local_asset_root
    source = args.checkpoint.resolve()
    yaml = args.yaml.resolve()
    if args.iterations < 1 or args.eval_every < 1 or args.prior_updates < 0:
        parser.error("Iterations and evaluation interval must be positive")
    if args.total_updates is not None and args.total_updates != args.prior_updates + args.iterations:
        parser.error("Total updates must equal prior updates plus this segment's iterations")
    for path in (source, MOTION, yaml):
        if not path.is_file():
            raise FileNotFoundError(path)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
    import torch
    if torch.cuda.device_count() < 3:
        raise RuntimeError("Training and viewer require CUDA devices 1 and 2")
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    if checkpoint["iter"] != int(source.stem.split("_")[-1]) or not all(
        torch.isfinite(value).all().item() for value in checkpoint["model_state_dict"].values()
        if torch.is_tensor(value)
    ):
        raise RuntimeError("Source checkpoint is invalid")
    del checkpoint
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    view_id = f"{args.tag}_{stamp.lower()}"
    log = ROOT / f"logs/k1_training/{args.tag}_{stamp}.log"
    record_path = log.with_suffix(".json")
    command = [PYTHON, "-u", "scripts/rsl_rl/train.py", "--task",
               "Tracking-Body-Frame-Flat-K1-v0", "--motion_file", str(MOTION),
               "--yaml", str(yaml), "--num_envs", "1024", "--max_iterations", str(args.iterations),
               "--logger", "tensorboard", "--run_name", f"k1_{args.tag}_{args.iterations}",
               "--headless", "--device", args.train_device, "--kit_args=--/renderer/multiGpu/enabled=false",
               "--resume", "--load_run", source.parent.name, "--checkpoint", source.name]
    pid = spawn(command, log)
    record = {"pid": pid, "command": command, "log": str(log), "started_at_utc": stamp,
              "num_envs": 1024, "max_iterations": args.iterations, "device": args.train_device, "stage": "task",
              "curriculum_stage": args.curriculum_stage, "stage_label": args.label,
              "ball_enabled": True, "resume_run": source.parent.name,
              "resume_checkpoint": source.name, "noise_std_override": None,
              "noise_std_rad_override": None, "policy_convergence_evaluated": False,
              "yaml": str(yaml), "completed_updates_before_run": args.prior_updates,
              "total_update_target": args.total_updates or args.prior_updates + args.iterations,
              "motion_file": str(MOTION),
              "motion_sha256": hashlib.sha256(MOTION.read_bytes()).hexdigest(),
              "source_checkpoint_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "viewer_id": view_id, "viewer_port": args.port,
              "objective": args.objective}
    write_json(record_path, record)
    monitor = [PYTHON, "-u", "scripts/k1/watch_training.py", "--record", str(record_path),
               "--eval_every", str(args.eval_every), "--eval_device", args.eval_device or args.train_device,
               "--eval_num_envs", "64",
               "--eval_start_frames", "0", "--eval_seed", "123", "--continue_after_goal",
               "--skip_final_video", "--viewer_port", str(args.port), "--isolated"]
    if args.eval_asset_root is not None:
        monitor += ["--asset_root", str(args.eval_asset_root.resolve())]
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
    initial = run_directory / source.name
    if not initial.exists():
        shutil.copy2(source, initial)
    viewer = [PYTHON, "-u", "scripts/k1/viewer.py", "--checkpoint", str(initial),
              "--port", str(args.port), "--motion", str(MOTION),
              "--yaml", str(run_directory / "params/task_params.yaml"),
              "--training_record", str(record_path), "--headless", "--device", args.viewer_device,
              "--kit_args=--/renderer/multiGpu/enabled=false"]
    viewer_pid = spawn(viewer, log.with_suffix(".viewer.log"))
    for _ in range(120):
        try:
            with urlopen(f"http://127.0.0.1:{args.port}/api/status", timeout=2) as response:
                if json.load(response).get("phase") == "ready":
                    break
        except (OSError, ValueError):
            pass
        time.sleep(5)
    else:
        raise RuntimeError("Precision viewer did not become ready")
    config = json.loads(VIEWS.read_text())
    config["views"].append({"id": view_id, "label": args.label,
                            "port": args.port, "training_record": str(record_path)})
    config["default_view"] = view_id
    write_json(VIEWS, config)
    print(f"VIEWER_READY pid={viewer_pid} url=http://localhost:18766/?view={view_id}", flush=True)


if __name__ == "__main__":
    main()
