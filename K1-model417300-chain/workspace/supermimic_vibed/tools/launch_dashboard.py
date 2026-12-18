"""Start/reuse the detached local dashboard, or stop only its own server."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dashboard.server import process_alive
from supermimic.dataset_config import DEFAULT_RUN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=["start", "stop"], default="start")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--run", default=DEFAULT_RUN)
    parser.add_argument("--record-gpu", default="2")
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args()
    folder = ROOT / ".runtime/dashboard"
    folder.mkdir(exist_ok=True, parents=True)
    pid_path = folder / "server.pid"
    pid = int(pid_path.read_text().strip()) if pid_path.exists() else None
    alive = process_alive(pid)
    if alive:
        command_line = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        if b"dashboard.server" not in command_line:
            raise SystemExit("Saved PID belongs to a different process; refusing to reuse or stop it")
    if args.action == "stop":
        if alive:
            os.kill(pid, signal.SIGTERM)
            print(f"Stopped dashboard PID {pid}. Training continues independently.")
        else:
            print("Dashboard is not running.")
        return
    if alive:
        launch = json.loads((folder / "launch.json").read_text())
        print(f"Dashboard already running (PID {pid}): {launch['url']}")
        print("Use 'stop' before changing server options.")
        return
    command = [sys.executable, "-u", "-m", "dashboard.server", "--host", args.host, "--port", str(args.port),
               "--run", args.run, "--record-gpu", args.record_gpu]
    if args.no_record:
        command.append("--no-record")
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    with (folder / "stdout.log").open("ab", buffering=0) as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    pid_path.write_text(str(process.pid) + "\n")
    local_url = f"http://127.0.0.1:{args.port}"
    url = f"http://{args.host}:{args.port}"
    (folder / "launch.json").write_text(json.dumps({"pid": process.pid, "command": command,
                                                    "started_unix": time.time(), "url": url}, indent=2))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(50):
        if process.poll() is not None:
            raise SystemExit(f"Server exited. See {folder / 'stdout.log'}")
        try:
            with opener.open(local_url + "/api/config", timeout=.5) as response:
                if response.status == 200:
                    print(f"Dashboard started (PID {process.pid}): {url}")
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(.2)
    raise SystemExit(f"Server is still starting. See {folder / 'stdout.log'}")


if __name__ == "__main__":
    main()
