"""Continue the active fixed 3.5 m run to 20,000 cumulative PPO updates.

Wait for the current 3,000-update segment to finish so no updates are lost.
This is a one-time handoff for the 2026-11-12 fixed-target experiment.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from watch_training import process_running, read_progress, stable_checkpoint, write_json

ROOT = Path(__file__).resolve().parents[2]
OLD_RECORD = ROOT / "logs/k1_training/stage2b_fixed_3p5m_20261112T080200Z.json"
OLD_RUN = ROOT / "logs/rsl_rl/k1_flat/2026-11-12_08-03-31_k1_stage2b_fixed_3p5m_continue_3000"
FINAL = OLD_RUN / "model_110298.pt"
NEW_RECORD = ROOT / "logs/k1_training/stage2b_fixed_3p5m_extend_20000.json"
VIEWS = ROOT / "scripts/k1/viewer_views.json"
VIEW_ID = "fixed_target_3p5m_20000"
PORT = 8778
PYTHON = "/workspace/miniforge3/envs/robonaldo/bin/python"


def spawn(command, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    # Isaac Sim fetches its default ground USD directly. The stale local proxy
    # prevents that request even when the asset endpoint itself is reachable.
    for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(name, None)
    with log.open("w") as stream:
        return subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True).pid


def main():
    old = json.loads(OLD_RECORD.read_text())
    if OLD_RUN.name not in old["command"]:
        # The original command resumes a different run. Check the actual output path instead.
        directory, _, _ = read_progress(old)
        if directory != OLD_RUN:
            raise RuntimeError(f"Unexpected source run: {directory}")
    if NEW_RECORD.exists():
        previous = json.loads(NEW_RECORD.read_text())
        if process_running(previous["pid"]):
            raise RuntimeError("Continuation trainer is already running")
        previous_status = NEW_RECORD.with_suffix(".status.json")
        if previous_status.exists() and json.loads(previous_status.read_text()).get("status") == "training_stopped_early":
            failed = NEW_RECORD.with_name(f"{NEW_RECORD.stem}.failed_{previous['started_at_utc']}.json")
            NEW_RECORD.replace(failed)
            previous_status.replace(failed.with_suffix(".status.json"))
        else:
            raise RuntimeError("Continuation record already exists; inspect it before retrying")
    while process_running(old["pid"]):
        time.sleep(15)
    directory, iteration, tail = read_progress(old)
    if directory != OLD_RUN or iteration != 110298 or not stable_checkpoint(FINAL):
        raise RuntimeError(f"The 3,000-update segment did not finish: {directory}, {iteration}\n{tail[-1000:]}")
    import torch
    saved = torch.load(FINAL, map_location="cpu", weights_only=False)
    if saved["iter"] != 110298 or not all(
        torch.isfinite(v).all().item() for v in saved["model_state_dict"].values()
        if torch.is_tensor(v)
    ):
        raise RuntimeError("Final checkpoint is invalid")
    del saved
    # The old monitor evaluates the final checkpoint on cuda:1. Let it finish
    # before launching another trainer on the same GPU.
    old_status_path = OLD_RECORD.with_suffix(".status.json")
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        if old_status_path.exists():
            old_status = json.loads(old_status_path.read_text())
            if old_status.get("status") in {"complete", "complete_with_evaluation_error"}:
                break
        time.sleep(15)
    else:
        raise RuntimeError("Previous run's final evaluation did not finish in 30 minutes")
    import torch
    if not torch.cuda.is_available():
        print("CUDA unavailable; waiting to retry the 20,000-update continuation", flush=True)
    while not torch.cuda.is_available():
        time.sleep(60)
    motion = Path(old["motion_file"])
    yaml = OLD_RUN / "params/task_params.yaml"
    if not yaml.is_file() or not motion.is_file():
        raise RuntimeError("Saved task configuration or motion file is missing")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log = ROOT / f"logs/k1_training/stage2b_fixed_3p5m_extend_20000_{stamp}.log"
    command = [PYTHON, "-u", "scripts/rsl_rl/train.py", "--task",
               "Tracking-Body-Frame-Flat-K1-v0", "--motion_file", str(motion),
               "--yaml", str(yaml), "--num_envs", "1024", "--max_iterations", "17000",
               "--logger", "tensorboard", "--run_name", "k1_stage2b_fixed_3p5m_extend_20000",
               "--headless", "--device", "cuda:1", "--kit_args=--/renderer/multiGpu/enabled=false",
               "--resume", "--load_run", OLD_RUN.name, "--checkpoint", FINAL.name]
    pid = spawn(command, log)
    record = dict(old)
    record.update(pid=pid, command=command, log=str(log), started_at_utc=stamp,
                  max_iterations=17000, stage_label="2b · 固定目标腾空射门（3.5米 · 累计20000轮）",
                  resume_run=OLD_RUN.name, resume_checkpoint=FINAL.name, yaml=str(yaml),
                  completed_updates_before_run=3000, total_update_target=20000,
                  policy_convergence_evaluated=False, viewer_id=VIEW_ID, viewer_port=PORT,
                  previous_training_record=str(OLD_RECORD),
                  source_checkpoint_sha256=hashlib.sha256(FINAL.read_bytes()).hexdigest(),
                  objective="Continue the fixed 3.5 m target from 3,000 to 20,000 total updates")
    write_json(NEW_RECORD, record)
    monitor = [PYTHON, "-u", "scripts/k1/watch_training.py", "--record", str(NEW_RECORD),
               "--eval_every", "500", "--eval_device", "cuda:1", "--eval_num_envs", "64",
               "--eval_start_frames", "0", "--eval_seed", "123", "--continue_after_goal",
               "--skip_final_video", "--viewer_port", str(PORT), "--isolated"]
    monitor_pid = spawn(monitor, log.with_suffix(".monitor.log"))
    print(f"Started continuation trainer={pid}, monitor={monitor_pid}", flush=True)
    new_run = None
    for _ in range(120):
        new_run, _, _ = read_progress(record)
        if new_run is not None and (new_run / "params/task_params.yaml").is_file():
            break
        if not process_running(pid):
            raise RuntimeError("Continuation trainer exited during startup")
        time.sleep(5)
    else:
        raise RuntimeError("Continuation run directory did not appear")
    initial = new_run / FINAL.name
    if not initial.exists():
        os.link(FINAL, initial)
    viewer = [PYTHON, "-u", "scripts/k1/viewer.py", "--checkpoint", str(initial),
              "--port", str(PORT), "--motion", str(motion),
              "--yaml", str(new_run / "params/task_params.yaml"),
              "--training_record", str(NEW_RECORD), "--headless", "--device", "cuda:3",
              "--kit_args=--/renderer/multiGpu/enabled=false"]
    viewer_pid = spawn(viewer, log.with_suffix(".viewer.log"))
    for _ in range(120):
        try:
            from urllib.request import urlopen
            with urlopen(f"http://127.0.0.1:{PORT}/api/status", timeout=2) as response:
                if json.load(response).get("phase") == "ready":
                    break
        except (OSError, ValueError):
            pass
        time.sleep(5)
    else:
        raise RuntimeError("Continuation viewer did not become ready")
    config = json.loads(VIEWS.read_text())
    # Keep the URL already open in the browser pointing at the continuation.
    for view in config["views"]:
        if view["id"] == old["viewer_id"]:
            view["label"] = "2b · 固定目标 3.5米（累计20000轮）"
            view["port"] = PORT
            view["training_record"] = str(NEW_RECORD)
    if not any(view["id"] == VIEW_ID for view in config["views"]):
        config["views"].append({"id": VIEW_ID,
                                "label": "2b · 固定目标 3.5米（累计20000轮）",
                                "port": PORT, "training_record": str(NEW_RECORD)})
    config["default_view"] = VIEW_ID
    write_json(VIEWS, config)
    print(f"Viewer ready pid={viewer_pid}: http://localhost:18766/?view={VIEW_ID}", flush=True)


if __name__ == "__main__":
    main()
