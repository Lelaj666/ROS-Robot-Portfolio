"""Start a bounded K1 curriculum run and record its PID and log path."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from motion_defaults import DEFAULT_MOTION

ROOT = Path(__file__).resolve().parents[2]
# The YAML loader is independent of Isaac; validate the preset before spawning Kit.
sys.path.insert(0, str(ROOT / "source/whole_body_tracking/whole_body_tracking/tasks/tracking"))
from task_params import load_tracking_task_params

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--max_iterations", type=int, default=500)
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--run_name", default="k1_stage1")
parser.add_argument("--noise_std", type=float, default=None, help="Override exploration noise, including after resume")
parser.add_argument("--noise_std_rad", type=float, default=None, help="Initialize exploration to this position-target std in radians")
parser.add_argument("--yaml", default="k1_right_kick/tracking_params.yaml")
parser.add_argument("--motion_file", type=Path, default=DEFAULT_MOTION)
parser.add_argument("--curriculum_stage", choices=("1a", "1b", "2a", "2b", "3"), default=None)
parser.add_argument("--load_run", default=None, help="Resume from this run directory name")
parser.add_argument("--checkpoint", default=None, help="Checkpoint filename within --load_run")
parser.add_argument("--completed_updates_before_run", type=int, default=0,
                    help="Saved updates already counted toward the current training request")
parser.add_argument("--total_update_target", type=int, default=None,
                    help="Total requested updates including previous continuation segments")
args = parser.parse_args()
if args.num_envs < 4 or args.max_iterations < 1:
    parser.error("Use at least 4 environments and a positive iteration limit")
if args.completed_updates_before_run < 0:
    parser.error("--completed_updates_before_run cannot be negative")
total_target = args.total_update_target or (args.completed_updates_before_run + args.max_iterations)
if total_target != args.completed_updates_before_run + args.max_iterations:
    parser.error("Previous saved updates plus this run must equal --total_update_target")
if args.checkpoint is not None and args.load_run is None:
    parser.error("--checkpoint requires --load_run")
if args.noise_std is not None and args.noise_std <= 0:
    parser.error("--noise_std must be positive")
if args.noise_std_rad is not None and (args.noise_std_rad <= 0 or args.noise_std is not None):
    parser.error("--noise_std_rad must be positive and cannot be combined with --noise_std")
if not args.motion_file.is_file():
    parser.error(f"Motion file does not exist: {args.motion_file}")
motion = args.motion_file.resolve()
_, task_params = load_tracking_task_params(args.yaml)
stage = task_params["stage"]
curriculum_stage = args.curriculum_stage or ("1a" if stage == "tracking" else "2a")
if (stage == "tracking") != (curriculum_stage in ("1a", "1b")):
    parser.error("The curriculum stage does not match the YAML tracking/task stage")
stage_labels = {"1a": "第一阶段 · 平地无球动作跟踪", "1b": "第一阶段 · 混合地形动作跟踪",
                "2a": "第二阶段 2a · 小范围静止球训练", "2b": "第二阶段 2b · 静止球训练",
                "3": "第三阶段 · 动态来球训练"}
directory = ROOT / "logs/k1_training"
directory.mkdir(parents=True, exist_ok=True)
metadata = directory / "current_run.json"
if metadata.exists():
    old = json.loads(metadata.read_text())
    cmdline = Path(f"/proc/{old['pid']}/cmdline")
    if cmdline.exists() and b"scripts/rsl_rl/train.py" in cmdline.read_bytes():
        raise SystemExit(f"A recorded K1 training process is already running: PID {old['pid']}")
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
prefix = "stage1" if stage == "tracking" else f"stage{curriculum_stage}"
log = directory / f"{prefix}_{stamp}.log"
cmd = [sys.executable, "scripts/rsl_rl/train.py", "--task", "Tracking-Body-Frame-Flat-K1-v0",
       "--motion_file", str(motion), "--yaml", args.yaml,
       "--num_envs", str(args.num_envs), "--max_iterations", str(args.max_iterations),
       "--logger", "tensorboard", "--run_name", args.run_name, "--headless", "--device", args.device,
       "--kit_args=--/renderer/multiGpu/enabled=false"]
if args.load_run is not None:
    cmd += ["--resume", "--load_run", args.load_run, "--checkpoint", args.checkpoint or "model_.*.pt"]
if args.noise_std is not None:
    cmd += ["--noise_std", str(args.noise_std)]
if args.noise_std_rad is not None:
    cmd += ["--noise_std_rad", str(args.noise_std_rad)]
with log.open("w") as stream:
    process = subprocess.Popen(cmd, cwd=ROOT, env=os.environ.copy(), stdout=stream,
                               stderr=subprocess.STDOUT, start_new_session=True)
record = {"pid": process.pid, "command": cmd, "log": str(log), "started_at_utc": stamp,
          "num_envs": args.num_envs, "max_iterations": args.max_iterations, "device": args.device,
          "stage": stage, "curriculum_stage": curriculum_stage, "stage_label": stage_labels[curriculum_stage],
          "ball_enabled": stage == "task", "resume_run": args.load_run, "resume_checkpoint": args.checkpoint,
          "noise_std_override": args.noise_std, "policy_convergence_evaluated": False}
record["noise_std_rad_override"] = args.noise_std_rad
record["yaml"] = args.yaml
record["completed_updates_before_run"] = args.completed_updates_before_run
record["total_update_target"] = total_target
record["motion_file"] = str(motion)
record["motion_sha256"] = hashlib.sha256(motion.read_bytes()).hexdigest()
snapshot = directory / f"{prefix}_{stamp}.json"
snapshot.write_text(json.dumps(record, indent=2) + "\n")
metadata.write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record, indent=2))
