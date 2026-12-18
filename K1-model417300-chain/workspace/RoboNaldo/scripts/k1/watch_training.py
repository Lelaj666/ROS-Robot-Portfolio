"""Persist training progress and evaluate K1 checkpoints while a bounded run executes."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def process_running(pid):
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return b"scripts/rsl_rl/train.py" in cmd and state != "Z"
    except FileNotFoundError:
        return False


def read_progress(record):
    log = Path(record["log"])
    if not log.exists():
        return None, None, ""
    # Keep the initial directory announcement and the recent training block.
    with log.open("rb") as stream:
        beginning = stream.read(32768).decode(errors="replace")
        stream.seek(max(0, log.stat().st_size - 32768))
        tail = stream.read().decode(errors="replace")
    found = re.findall(r"Learning iteration\s+(\d+)/(\d+)", tail)
    iteration = int(found[-1][0]) if found else None
    match = re.search(r"Task params saved to:\s*(.+/params/task_params.yaml)", beginning)
    directory = Path(match[1]).parent.parent if match else None
    return directory, iteration, tail


def checkpoints(directory):
    if directory is None:
        return []
    return sorted(directory.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))


def stable_checkpoint(path):
    return path.is_file() and path.stat().st_size > 0 and time.time() - path.stat().st_mtime > 5


def stop_evaluation(job):
    """Bound shutdown even when a failed CUDA evaluation does not exit."""
    job.terminate()
    try:
        job.wait(timeout=5)
    except subprocess.TimeoutExpired:
        job.kill()
        job.wait(timeout=5)


def reload_viewer(directory, port=8766):
    """Reload only a viewer already attached to this run; leave other runs alone."""
    try:
        with urlopen(f"http://127.0.0.1:{port}/api/status", timeout=2) as response:
            status = json.load(response)
        if not status.get("model", "").startswith(directory.name + "/"):
            return
        request = Request(f"http://127.0.0.1:{port}/api/control",
                          data=b'{"action":"reload"}', headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=2) as response:
            response.read()
    except (OSError, ValueError):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--final_only", action="store_true",
                        help="Keep progress monitoring but evaluate only the final checkpoint")
    parser.add_argument("--eval_timeout", type=float, default=600,
                        help="Maximum wall seconds for each evaluation, including startup")
    parser.add_argument("--eval_device", default="cuda:1")
    parser.add_argument("--eval_num_envs", type=int, default=8)
    parser.add_argument("--eval_start_frames", default="0,230,250,270")
    parser.add_argument("--eval_seed", type=int, default=42)
    parser.add_argument("--continue_after_goal", action="store_true")
    parser.add_argument("--eval_with_dr", action="store_true")
    parser.add_argument("--skip_final_video", action="store_true",
                        help="Keep final evaluation on eval_device; the viewer records policy videos separately")
    parser.add_argument("--viewer_port", type=int, default=8766)
    parser.add_argument("--asset_root", type=Path, default=None,
                        help="Local Isaac asset root used by Kit during checkpoint evaluation")
    parser.add_argument("--isolated", action="store_true",
                        help="Write only this run's status; preserve the active trainer's global status")
    args = parser.parse_args()
    if args.asset_root is not None and not (args.asset_root / "Isaac/Environments/Grid/default_environment.usd").is_file():
        parser.error("--asset_root must contain Isaac/Environments/Grid/default_environment.usd")
    if args.eval_every < 1 or args.eval_num_envs < 1 or not 0 < args.eval_timeout < float("inf"):
        parser.error("Evaluation interval, environment count and timeout must be positive and finite")
    record = json.loads(args.record.read_text())
    # Our launcher resumes explicit, local model files. This counter follows
    # RSL-RL 3.1.2: resume index is replayed; N iterations means N new updates.
    match = re.fullmatch(r"model_(\d+)\.pt", record.get("resume_checkpoint") or "")
    if record.get("resume_run") and match is None:
        raise ValueError("Monitoring a resumed run requires an explicit model_<iteration>.pt checkpoint")
    start = int(match[1]) if match else 0
    prior_updates = int(record.get("completed_updates_before_run", 0))
    total_target = int(record.get("total_update_target", prior_updates + record["max_iterations"]))
    expected_last = start + record["max_iterations"] - 1
    output_dir = ROOT / "logs/k1_validation" / Path(record["log"]).stem
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.record.with_suffix(".status.json")
    state = {"monitor_pid": os.getpid(), "training_record": str(args.record.resolve()),
             "training_pid": record["pid"], "requested_new_updates": total_target,
             "segment_requested_new_updates": record["max_iterations"],
             "completed_updates_before_run": prior_updates,
             "resume_iteration_label": start, "expected_final_iteration_label": expected_last,
             "evaluation_directory": str(output_dir), "evaluations": [],
             "stage": record.get("stage", "tracking"),
             "curriculum_stage": record.get("curriculum_stage", "1a"),
             "stage_label": record.get("stage_label"), "policy_convergence_evaluated": False,
             "evaluation_mode": "final_only" if args.final_only else "periodic",
             "evaluation_timeout_seconds": args.eval_timeout,
             "note": "Iteration labels are checkpoint indices; completed_new_updates counts updates in this run."}
    if state_path.exists():
        previous = json.loads(state_path.read_text())
        if previous.get("training_pid") == record["pid"]:
            state["evaluations"] = previous.get("evaluations", [])
            state["policy_convergence_evaluated"] = previous.get("policy_convergence_evaluated", False)
    job, job_stream, job_report, job_checkpoint = None, None, None, None
    job_started_at, job_timed_out = None, False
    final_evaluation_done = False
    final_checkpoint_checked = False
    last_evaluated_count = (prior_updates // args.eval_every) * args.eval_every
    stopped_at = None
    while True:
        directory, iteration, tail = read_progress(record)
        running = process_running(record["pid"])
        candidates = checkpoints(directory)
        latest = candidates[-1] if candidates else None
        complete = (directory is not None and iteration == expected_last
                    and stable_checkpoint(directory / f"model_{expected_last}.pt"))
        if complete and not final_checkpoint_checked:
            import torch
            saved = torch.load(directory / f"model_{expected_last}.pt", map_location="cpu", weights_only=False)
            finite = all(torch.isfinite(value).all().item() for value in saved["model_state_dict"].values()
                         if torch.is_tensor(value))
            if saved["iter"] != expected_last or not finite:
                raise RuntimeError("Final checkpoint iteration or finite-parameter validation failed")
            state["final_checkpoint_finite"] = True
            final_checkpoint_checked = True
        segment_completed = 0 if iteration is None else max(0, iteration - start + 1)
        completed = prior_updates + segment_completed
        state.update(updated_at_utc=datetime.now(timezone.utc).isoformat(),
                     status="training" if running else "checking_completion",
                     training_process_running=running, completed_new_updates=completed,
                     segment_completed_new_updates=segment_completed,
                     latest_iteration_label=iteration,
                     run_directory=str(directory) if directory else None,
                     latest_checkpoint=str(latest) if latest else None)
        if (job is not None and job.poll() is None
                and time.monotonic() - job_started_at > args.eval_timeout):
            job_timed_out = True
            stop_evaluation(job)
        if job is not None and job.poll() is not None:
            job_stream.close()
            row = {"checkpoint": str(job_checkpoint), "returncode": job.returncode,
                   "report": str(job_report), "finished_at_utc": state["updated_at_utc"]}
            if job_report.exists() and not job_timed_out:
                report = json.loads(job_report.read_text())
                row["by_start_frame"] = report["by_start_frame"]
                if "ball_task" in report:
                    row["ball_task"] = report["ball_task"]
                row["status"] = "evaluated"
                state["policy_convergence_evaluated"] = True
            else:
                row["status"] = "evaluation_timed_out" if job_timed_out else "evaluation_failed"
            state["evaluations"].append(row)
            if int(job_checkpoint.stem.split("_")[-1]) == expected_last:
                final_evaluation_done = True
                state["final_evaluation_status"] = row["status"]
            job = None
            state.pop("active_evaluation_pid", None)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        eligible = latest is not None and stable_checkpoint(latest)
        saved_count = prior_updates + int(latest.stem.split("_")[-1]) - start + 1 if latest else prior_updates
        periodic_due = not args.final_only and saved_count >= last_evaluated_count + args.eval_every
        final_due = complete and not final_evaluation_done
        if job is None and eligible and (periodic_due or final_due):
            job_checkpoint = latest
            final = int(latest.stem.split("_")[-1]) == expected_last
            job_report = output_dir / (latest.stem + ".json")
            cmd = [sys.executable, "-u", "scripts/k1/evaluate_tracking.py",
                   "--checkpoint", str(latest), "--motion", record["motion_file"],
                   "--yaml", str(directory / "params/task_params.yaml"),
                   "--output", str(job_report), "--num_envs", str(args.eval_num_envs), "--steps", "650",
                   "--start_frames", args.eval_start_frames, "--seed", str(args.eval_seed),
                   "--diagnostics", "--headless",
                   "--device", "cuda:0" if final and not args.skip_final_video else args.eval_device,
                   "--kit_args=--/renderer/multiGpu/enabled=false" + (
                       f" --/persistent/isaac/asset_root/cloud={args.asset_root.resolve()}"
                       if args.asset_root is not None else "")]
            if args.continue_after_goal:
                cmd += ["--continue_after_goal"]
            if args.eval_with_dr:
                cmd += ["--with_dr"]
            if final and not args.skip_final_video:
                cmd += ["--video", str(output_dir / "final_policy.mp4")]
            job_stream = job_report.with_suffix(".log").open("w")
            job = subprocess.Popen(cmd, cwd=ROOT, stdout=job_stream, stderr=subprocess.STDOUT,
                                   env=os.environ.copy(), start_new_session=True)
            job_started_at, job_timed_out = time.monotonic(), False
            state["active_evaluation_pid"] = job.pid
            last_evaluated_count = saved_count
            reload_viewer(directory, args.viewer_port)
            print(f"Evaluating {latest.name} ({saved_count} new updates)", flush=True)
        if complete:
            state["status"] = "training_complete_evaluating" if not final_evaluation_done else "complete"
            if final_evaluation_done and state["final_evaluation_status"] != "evaluated":
                state["status"] = "complete_with_evaluation_error"
        if not running and not complete:
            stopped_at = stopped_at or time.monotonic()
            if time.monotonic() - stopped_at > 30:
                state["status"] = "training_stopped_early"
                state["last_log_lines"] = tail.splitlines()[-25:]
        write_json(state_path, state)
        if not args.isolated:
            write_json(ROOT / "logs/k1_training/status.json", state)
        if state["status"] in {"complete", "complete_with_evaluation_error", "training_stopped_early"} and job is None:
            if directory:
                reload_viewer(directory, args.viewer_port)
            break
        time.sleep(15)


if __name__ == "__main__":
    main()
