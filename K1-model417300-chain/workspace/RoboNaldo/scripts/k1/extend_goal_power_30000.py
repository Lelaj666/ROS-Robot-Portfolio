"""Continue the active 2a goal-power run from 3,000 to 30,000 updates."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from urllib.request import urlopen

from watch_training import process_running, read_progress, stable_checkpoint, write_json


ROOT = Path(__file__).resolve().parents[2]
OLD_RECORD = ROOT / "logs/k1_training/stage2a_goal_power_20261117T020848Z.json"
NEW_RECORD = ROOT / "logs/k1_training/stage2a_goal_power_extend_30000.json"
VIEWS = ROOT / "scripts/k1/viewer_views.json"
PYTHON = "/workspace/miniforge3/envs/robonaldo/bin/python"
PORT = 8783


def spawn(command, log):
    env = os.environ.copy()
    for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(name, None)
    with log.open("w") as stream:
        return subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True).pid


def main():
    old = json.loads(OLD_RECORD.read_text())
    if NEW_RECORD.exists():
        raise RuntimeError(f"Continuation already exists: {NEW_RECORD}")
    old_status_path = OLD_RECORD.with_suffix(".status.json")
    while True:
        status = json.loads(old_status_path.read_text()) if old_status_path.exists() else {}
        if status.get("status") in {"complete", "complete_with_evaluation_error"}:
            break
        if status.get("status") == "training_stopped_early":
            raise RuntimeError("The initial 3,000-update segment stopped early")
        time.sleep(15)

    old_run, iteration, _ = read_progress(old)
    final = old_run / "model_112299.pt" if old_run else None
    if iteration != 112299 or final is None or not stable_checkpoint(final):
        raise RuntimeError(f"Expected complete source checkpoint model_112299.pt; got {final}, {iteration}")
    import torch
    saved = torch.load(final, map_location="cpu", weights_only=False)
    if saved["iter"] != 112299 or not all(torch.isfinite(value).all().item()
                                           for value in saved["model_state_dict"].values()
                                           if torch.is_tensor(value)):
        raise RuntimeError("Source checkpoint is invalid")
    del saved

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log = ROOT / f"logs/k1_training/stage2a_goal_power_extend_30000_{stamp}.log"
    yaml = old_run / "params/task_params.yaml"
    command = [PYTHON, "-u", "scripts/rsl_rl/train.py", "--task", "Tracking-Body-Frame-Flat-K1-v0",
               "--motion_file", old["motion_file"], "--yaml", str(yaml), "--num_envs", "1024",
               "--max_iterations", "27000", "--logger", "tensorboard",
               "--run_name", "k1_stage2a_goal_power_extend_30000", "--headless", "--device", "cuda:1",
               "--kit_args=--/renderer/multiGpu/enabled=false", "--resume", "--load_run", old_run.name,
               "--checkpoint", final.name]
    pid = spawn(command, log)
    record = dict(old)
    record.update(pid=pid, command=command, log=str(log), started_at_utc=stamp,
                  max_iterations=27000, completed_updates_before_run=3000, total_update_target=30000,
                  resume_run=old_run.name, resume_checkpoint=final.name, yaml=str(yaml),
                  stage_label="2a · 固定球门大力腾空射门（累计30000轮）",
                  previous_training_record=str(OLD_RECORD),
                  source_checkpoint_sha256=hashlib.sha256(final.read_bytes()).hexdigest())
    write_json(NEW_RECORD, record)
    monitor = [PYTHON, "-u", "scripts/k1/watch_training.py", "--record", str(NEW_RECORD),
               "--eval_every", "500", "--eval_device", "cuda:1", "--eval_num_envs", "64",
               "--eval_start_frames", "0", "--eval_seed", "123", "--continue_after_goal",
               "--skip_final_video", "--viewer_port", str(PORT), "--isolated"]
    monitor_pid = spawn(monitor, log.with_suffix(".monitor.log"))
    print(f"CONTINUATION_STARTED trainer={pid} monitor={monitor_pid}", flush=True)
    new_run = None
    for _ in range(120):
        new_run, _, _ = read_progress(record)
        if new_run is not None and (new_run / "params/task_params.yaml").is_file():
            break
        if not process_running(pid):
            raise RuntimeError(f"Continuation trainer exited during startup: {log}")
        time.sleep(5)
    else:
        raise RuntimeError("Continuation run directory did not appear")
    initial = new_run / final.name
    if not initial.exists():
        shutil.copy2(final, initial)

    viewer_record = ROOT / f"logs/k1_viewer/current_run_{PORT}.json"
    if viewer_record.exists():
        viewer = json.loads(viewer_record.read_text())
        if viewer.get("checkpoint", "").startswith(str(old_run) + "/"):
            try:
                os.kill(int(viewer["pid"]), signal.SIGTERM)
            except ProcessLookupError:
                pass
    for _ in range(30):
        try:
            with urlopen(f"http://127.0.0.1:{PORT}/api/status", timeout=2) as response:
                if json.load(response).get("model", "").startswith(new_run.name + "/"):
                    break
        except (OSError, ValueError):
            break
        time.sleep(2)
    viewer_command = [PYTHON, "-u", "scripts/k1/viewer.py", "--checkpoint", str(initial),
                      "--port", str(PORT), "--motion", old["motion_file"],
                      "--yaml", str(new_run / "params/task_params.yaml"), "--training_record", str(NEW_RECORD),
                      "--headless", "--device", "cuda:0", "--kit_args=--/renderer/multiGpu/enabled=false"]
    viewer_pid = spawn(viewer_command, log.with_suffix(".viewer.log"))
    for _ in range(120):
        try:
            with urlopen(f"http://127.0.0.1:{PORT}/api/status", timeout=2) as response:
                status = json.load(response)
                if status.get("phase") == "ready" and status.get("model", "").startswith(new_run.name + "/"):
                    break
        except (OSError, ValueError):
            pass
        time.sleep(5)
    else:
        raise RuntimeError(f"Continuation viewer did not become ready: {log.with_suffix('.viewer.log')}")

    config = json.loads(VIEWS.read_text())
    for view in config["views"]:
        if view["id"] == old["viewer_id"]:
            view.update(label=record["stage_label"], port=PORT, training_record=str(NEW_RECORD))
            break
    else:
        raise RuntimeError("The original viewer entry is missing")
    write_json(VIEWS, config)
    print(f"VIEWER_READY pid={viewer_pid} url=http://localhost:18766/?view={old['viewer_id']}", flush=True)


if __name__ == "__main__":
    main()
