from pathlib import Path
import os,signal,time,json
PID=61681
START="7848143"
ROOT=Path("/workspace/fatigue_yolo11")
OUT=ROOT/"stop_copy_status.json"
def record(status, **extra):
    OUT.write_text(json.dumps({"pid":PID,"status":status,"utc_epoch":time.time(),**extra},indent=2))
def same_process():
    try:
        fields=(Path("/proc")/str(PID)/"stat").read_text().split(") ",1)[1].split()
        return fields[19]==START and fields[0]!="Z"
    except (FileNotFoundError,ProcessLookupError):
        return False
record("scheduled",delay_seconds=15)
time.sleep(15)
try:
    if not same_process():
        record("already_stopped")
    else:
        cmd=(Path("/proc")/str(PID)/"cmdline").read_bytes()
        if b"/out/server-main.js" not in cmd:
            raise RuntimeError("Process identity changed; no signal sent")
        os.kill(PID,signal.SIGTERM)
        record("termination_sent")
        for _ in range(20):
            if not same_process():
                break
            time.sleep(0.5)
        if same_process():
            os.kill(PID,signal.SIGKILL)
            for _ in range(10):
                if not same_process():
                    break
                time.sleep(0.5)
        record("stopped" if not same_process() else "still_running")
except Exception as exc:
    record("error",error=str(exc))
