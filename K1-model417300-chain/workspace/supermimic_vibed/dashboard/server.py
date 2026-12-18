"""Local, CPU-only dashboard server. Policy recordings run in a separate GPU process.

Run: .runtime/isaaclab3/bin/python -m dashboard.server --port 8765
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import csv
import gzip
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET

from flask import Flask, abort, jsonify, request, send_file, send_from_directory
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from supermimic.robot_spec import K1
from supermimic.football import FootballConfig
from supermimic.dataset_config import DEFAULT_RUN
from supermimic.motion_catalog import TAXONOMY, classify_motion, summarize
from dashboard.run_labels import run_presentation
from dashboard.training_frameworks import LABELS, framework_options, training_details
from dashboard.dataset_inspector import register_dataset_routes

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def read_json(path, fallback=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return fallback


def numeric_rows(path):
    """Ignore a partly written final CSV row while training appends concurrently."""
    try:
        with Path(path).open() as stream:
            rows = []
            for row in csv.DictReader(stream):
                if None in row or any(v is None for v in row.values()):
                    continue
                item = {}
                for key, value in row.items():
                    if value == "" and key != "failed":
                        item[key] = None
                        continue
                    try:
                        number = float(value)
                        item[key] = number if math.isfinite(number) else None
                    except (ValueError, TypeError):
                        item[key] = value
                rows.append(item)
            return rows
    except OSError:
        return []


def process_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        path = Path(f"/proc/{int(pid)}/stat")
        return not path.exists() or path.read_text().rsplit(")", 1)[-1].strip().split()[0] != "Z"
    except (OSError, ValueError):
        return False


def joint_label(name):
    text = name.lstrip("A")
    for old, new in (("Left", "左"), ("Right", "右"), ("Head", "头"), ("Shoulder", "肩"),
                     ("Elbow", "肘"), ("Hip", "髋"), ("Knee", "膝"), ("Ankle", "踝"),
                     ("Pitch", "俯仰"), ("Roll", "侧摆"), ("Yaw", "偏航"), ("pitch", "俯仰"), ("yaw", "偏航")):
        text = text.replace(old, new)
    return text.replace("_", " · ")


def model_description():
    """Use the original STL frame, avoiding MuJoCo's internal mesh recentering."""
    model = mujoco.MjModel.from_xml_path(str(K1.mjcf_path))
    xml = ET.parse(K1.mjcf_path).getroot()
    assets = {n.get("name"): n for n in xml.findall("asset/mesh")}
    joint_index = {name: i for i, name in enumerate(K1.joint_names)}
    bodies = []

    def vector(node, key, default):
        return [float(v) for v in node.get(key, default).split()]

    def quat(node):
        q = vector(node, "quat", "1 0 0 0")
        return q[1:] + q[:1]

    def visit(node, parent):
        index = len(bodies)
        body = {"id": index, "name": node.get("name"), "parent": parent,
                "pos": vector(node, "pos", "0 0 0"), "quat": quat(node), "visuals": []}
        joints = node.findall("joint")
        if joints:
            if len(joints) != 1 or joints[0].get("name") not in joint_index:
                raise ValueError("Unsupported K1 joint structure")
            joint = joints[0]
            body["joint"] = {"index": joint_index[joint.get("name")], "name": joint.get("name"),
                             "axis": vector(joint, "axis", "0 0 1"), "pos": vector(joint, "pos", "0 0 0")}
        geoms = [g for g in node.findall("geom") if g.get("type") == "mesh" and g.get("group") == "1"]
        for geom in geoms:
            mesh = assets[geom.get("mesh")]
            body["visuals"].append({"url": "/assets/" + mesh.get("file"),
                                    "pos": vector(geom, "pos", "0 0 0"), "quat": quat(geom),
                                    "scale": vector(mesh, "scale", "1 1 1")})
        bodies.append(body)
        for child in node.findall("body"):
            visit(child, index)

    visit(xml.find("worldbody/body"), -1)
    joints = []
    for i, (name, motor) in enumerate(zip(K1.joint_names, K1.motors)):
        jid = model.joint(name).id
        group = "head" if "Head" in name else ("left_arm" if i < 6 else "right_arm") if i < 10 else ("left_leg" if i < 16 else "right_leg")
        joints.append({"index": i, "name": name, "label": joint_label(name), "group": group,
                       "limits": model.jnt_range[jid].tolist(), "max_velocity": motor.velocity,
                       "effort_limit": motor.effort})
    return {"robot": "k1", "label": K1.label, "bodies": bodies, "joints": joints,
            "default_q": list(K1.default_q), "height": K1.height, "units": {"position": "m", "angle": "rad", "velocity": "rad/s"}}


class Repository:
    def __init__(self, root=ROOT, default_run=DEFAULT_RUN, record_gpu="2"):
        self.root = Path(root)
        self.default_run = default_run
        self.record_gpu = record_gpu
        self.cache = OrderedDict()
        self.cache_lock = threading.Lock()
        self.jobs = {}
        self.job_lock = threading.RLock()

    def visible_runs(self):
        items = []
        for folder in sorted((self.root / 'logs').glob('*')):
            if (folder / 'decommissioned.json').exists():
                continue
            args = read_json(folder / 'args.json', {})
            if args.get('robot') == 'k1':
                motion_dir = Path(args.get('motion_dir', ''))
                if not motion_dir.is_absolute():
                    motion_dir = self.root / motion_dir
                manifest = read_json(motion_dir / 'manifest.json')
                if (not manifest or manifest.get('robot') != 'k1'
                        or manifest.get('status', 'complete') != 'complete'
                        or manifest.get('joint_names') != list(K1.joint_names)
                        or manifest.get('quaternion_order') != 'xyzw'):
                    # Retired/incomplete runs can remain in logs after their source
                    # dataset was intentionally removed. Do not expose them to the UI.
                    continue
                items.append({'id':folder.name, 'robot':'k1', 'iterations':args.get('iterations'),
                              'backend':args.get('backend'), 'prepared_only':args.get('prepared_only', False),
                              **run_presentation(folder, args)})
        return items

    def motion_items(self, name=None):
        folder, _, manifest = self.library(name)
        name = folder.name
        args = read_json(folder / 'args.json', {})
        training = training_details(args, name)
        run_display_name = run_presentation(folder, args)['display_name']
        coverage = read_json(folder / 'coverage.json', {}).get('transition_counts', {})
        evaluations = sorted(folder.glob('ckpt_*_eval.json'))
        scores = read_json(evaluations[-1], {}) if evaluations else {}
        items = []
        for filename, meta in sorted(manifest['clips'].items()):
            source = meta.get('source_file', filename)
            stem = Path(filename).stem
            fps = float(meta.get('fps', 50))
            frames = int(meta.get('output_frames', 0))
            labels = classify_motion(filename, meta)
            trained = not args.get('prepared_only') and coverage.get(stem, 0) > 0
            items.append({**training, 'run_display_name':run_display_name,
                          'id':stem, 'run':folder.name, 'name':meta.get('display_name', Path(source).stem),
                          'source_robot':meta.get('source_robot','k1'), 'source_file':source,
                          'source_category':meta.get('category'), 'category':labels['path'], **labels,
                          'training_state':'trained' if trained else 'reference',
                          'training_label':'已参与训练' if trained else '参考动作待训练',
                          'augmentation':meta.get('augmentation','none'),
                          'csv_sha256':meta.get('csv_sha256') or hashlib.sha256((Path(args['motion_dir'])/filename).read_bytes()).hexdigest(),
                          'frames':frames, 'fps':fps, 'duration':(frames-1)/fps,
                          'transitions':coverage.get(stem,0),
                          'score':scores.get('per_clip',{}).get(stem),
                          'failed':stem in scores.get('failed',[]), 'metrics':meta.get('retarget_metrics',{})})
        return items

    def delete_recordings(self, run, clip, checkpoint):
        self.run(run)
        self.clip(run, clip)
        ckpt = self.checkpoint(run, checkpoint)
        checkpoint = ckpt.name
        with self.job_lock:
            if any(job["run"] == run and job["clip"] == clip and job["checkpoint"] == checkpoint
                   and self.job_status(job)["status"] == "running" for job in self.jobs.values()):
                abort(409, "Cannot delete a policy replay while it is being recorded")
        recordings_deleted = 0
        removed_paths = set()
        recording_dir = self.root / "data" / "dashboard_recordings" / run
        if recording_dir.is_dir():
            for metadata_path in recording_dir.glob("*.json"):
                metadata = read_json(metadata_path, {})
                if (metadata.get("run") != run or metadata.get("clip") != clip
                        or metadata.get("checkpoint") != checkpoint):
                    continue
                identifier = metadata_path.stem
                for suffix in (".json", ".npz", ".partial.npz", ".log"):
                    artifact = recording_dir / f"{identifier}{suffix}"
                    if artifact.is_file():
                        artifact.unlink()
                        removed_paths.add(str(artifact))
                recordings_deleted += 1
        if removed_paths:
            with self.cache_lock:
                for key in list(self.cache):
                    cache_path = key[0] if isinstance(key, tuple) and key else key
                    if str(cache_path) in removed_paths:
                        self.cache.pop(key, None)
        return recordings_deleted

    def catalog_items(self, name=None, framework=None):
        if framework not in {None, 'all', *LABELS}:
            abort(400, "Unknown training framework")
        if name and name!='all':
            return [item for item in self.motion_items(name)
                    if framework in {None, 'all', item['training_framework']}]
        selected={}
        for run in self.visible_runs():
            if framework not in {None, 'all', run['training_framework']}:
                continue
            folder,_=self.run(run['id'])
            launch=read_json(folder/'launch.json',{})
            active=process_alive(launch.get('pid'))
            started=launch.get('started_unix',0)
            for item in self.motion_items(run['id']):
                # Keep the same trajectory's results from different trainers.
                key=(item['id'],item['csv_sha256'],item['training_framework'])
                rank=(item['training_state']=='trained',active,started)
                if key not in selected or rank>selected[key][0]:
                    selected[key]=(rank,item)
        return [value[1] for value in selected.values()]

    def run(self, name=None):
        name = name or self.default_run
        if not isinstance(name, str) or not SAFE_NAME.fullmatch(name) or name in {".", ".."}:
            abort(400, "Invalid run name")
        folder = (self.root / "logs" / name).resolve()
        if folder.parent != (self.root / "logs").resolve():
            abort(400)
        args = read_json(folder / "args.json")
        if not args or args.get("robot") != "k1":
            abort(404, "K1 training run not found")
        return folder, args

    def library(self, name=None):
        folder, args = self.run(name)
        motion_dir = Path(args["motion_dir"])
        manifest = read_json(motion_dir / "manifest.json")
        if not manifest or manifest.get("robot") != "k1" or manifest.get("status", "complete") != "complete":
            abort(409, "Motion library is not ready")
        if manifest.get("joint_names") != list(K1.joint_names) or manifest.get("quaternion_order") != "xyzw":
            abort(409, "Motion schema does not match K1")
        return folder, motion_dir, manifest

    def clip(self, name, clip):
        folder, motion_dir, manifest = self.library(name)
        if not isinstance(clip, str) or not SAFE_NAME.fullmatch(clip) or clip + ".csv" not in manifest["clips"]:
            abort(404, "Unknown motion")
        path = motion_dir / (clip + ".csv")
        return folder, path, manifest["clips"][path.name]

    def cached(self, key, loader):
        with self.cache_lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        value = loader()
        with self.cache_lock:
            self.cache[key] = value
            while len(self.cache) > 6:
                self.cache.popitem(last=False)
        return value

    def checkpoint(self, run, checkpoint=None):
        folder, _ = self.run(run)
        paths = sorted(folder.glob("ckpt_[0-9][0-9][0-9][0-9][0-9][0-9].pt"))
        if not paths:
            abort(409, "尚无检查点，请等待训练保存首个检查点。")
        if checkpoint is None or checkpoint == "latest":
            return paths[-1]
        matches = [p for p in paths if p.name == checkpoint]
        if not matches:
            abort(404, "Unknown checkpoint")
        return matches[0]

    def recording_paths(self, run, clip, checkpoint, scene="lab", scene_options=None):
        ckpt = self.checkpoint(run, checkpoint)
        self.clip(run, clip)
        _, run_args = self.run(run)
        if run_args.get("training_stage") == "command_teacher":
            abort(409, "指令教师使用独立模型格式；请选择训练器已发布的检查点回放，或查看速度指令验收。")
        # IFI tracks on flat ground. The browser's football pitch is decorative;
        # changing its ball position must not imply another physical ball test.
        if run_args.get("backend") == "ifi_physx":
            if scene not in {"lab", "football"}:
                abort(400, "Unknown scene")
            scene = "lab"
        token = ""
        if scene not in {"lab", "football"}:
            abort(400, "Unknown scene")
        if run_args.get("backend") == "robonaldo_physx":
            # This adapter executes the checkpoint's saved football task. UI
            # scenery controls cannot change its physical initialization.
            token = "/robonaldo/saved-football-task"
        elif scene == "football":
            try:
                config = FootballConfig.from_dict(scene_options or {})
            except (ValueError, TypeError) as exc:
                abort(400, str(exc))
            token = "/football/" + json.dumps(config.to_dict(), sort_keys=True)
        fingerprint = hashlib.sha256(f"{run}/{clip}/{ckpt.name}/{ckpt.stat().st_mtime_ns}/{ckpt.stat().st_size}{token}".encode()).hexdigest()[:24]
        folder = self.root / "data" / "dashboard_recordings" / run
        folder.mkdir(parents=True, exist_ok=True)
        return fingerprint, folder / (fingerprint + ".npz"), ckpt

    def job_status(self, job):
        if job["status"] == "running" and job["process"].poll() is not None:
            if job["process"].returncode == 0 and job["temporary"].is_file():
                job["temporary"].replace(job["output"])
                job["status"] = "ready"
                (job["output"].with_suffix(".json")).write_text(json.dumps({k: job[k] for k in ("id", "run", "clip", "checkpoint", "started_at")}, indent=2))
                report = job["temporary"].with_suffix(".report.json")
                if report.exists():
                    report.replace(job["output"].with_suffix(".report.json"))
            else:
                job["status"] = "error"
        result = {k: job[k] for k in ("id", "run", "clip", "checkpoint", "status", "started_at")}
        if job["status"] == "error":
            text = job["log"].read_text(errors="replace") if job["log"].exists() else ""
            result["error"] = text[-2500:]
        return result

    def start_recording(self, run, clip, checkpoint=None, scene="lab", scene_options=None):
        _, run_args = self.run(run)
        if run_args.get("training_stage") in {"gated_distillation", "gated_ppo"}:
            abort(409, "门控蒸馏学生使用独立模型格式；训练器每 500 次更新发布学生独立回放，请选择已评估检查点。")
        if run_args.get("training_stage") == "approach_ball":
            abort(409, "接近球任务使用固定球位与目标站位评估，不能调用参考动作录制接口。训练进度请查看训练分析。")
        if run_args.get("training_stage") == "locomotion_control":
            abort(409, "此任务使用速度指令评估，不能使用动作模仿录制接口。请刷新页面，点击「查看模型的三维执行与姿态验收」。")
        if self.record_gpu is None:
            abort(403, "Policy recording is disabled on this dashboard")
        identifier, output, ckpt = self.recording_paths(run, clip, checkpoint, scene, scene_options)
        with self.job_lock:
            if output.exists():
                return {"id": identifier, "run": run, "clip": clip, "checkpoint": ckpt.name, "status": "ready"}
            if identifier in self.jobs and self.job_status(self.jobs[identifier])["status"] == "running":
                return self.job_status(self.jobs[identifier])
            for other in self.jobs.values():
                if self.job_status(other)["status"] == "running":
                    abort(409, "正在录制另一个动作，请完成后再试。")
            temporary = output.with_suffix(".partial.npz")
            log = output.with_suffix(".log")
            folder, run_args = self.run(run)
            python = (Path(run_args["ifi_python"]) if run_args.get("backend") in {"ifi_physx", "robonaldo_physx"}
                      else self.root / ".runtime/isaaclab3/bin/python")
            if not python.is_file():
                abort(503, "Native Isaac Lab runtime is unavailable")
            env = {k: v for k, v in os.environ.items() if not k.lower().endswith("proxy")}
            env.update(CUDA_VISIBLE_DEVICES=self.record_gpu, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                       WARP_CACHE_PATH=str(self.root / ".cache/warp"), PYTHONUNBUFFERED="1")
            command = [str(python), "-u", str(self.root / "supermimic/evaluate.py"), "--run_dir", str(folder),
                       "--ckpt", str(ckpt), "--clips", clip, "--record", str(temporary)]
            if scene == "football":
                command += ["--scene", "football", "--scene_options", json.dumps(scene_options or {})]
            cwd = self.root
            if run_args.get("backend") == "ifi_physx":
                _, _, meta = self.clip(run, clip)
                source_root = Path(run_args["ifi_root"])
                bash_guard = source_root / "scripts/isaac_cpu_bash_env.sh"
                if bash_guard.is_file():
                    env["BASH_ENV"] = str(bash_guard)
                python = Path(run_args["ifi_python"])
                motion = Path(run_args["motion_dir"]) / meta["motion_file"]
                if not python.is_file() or not motion.is_file():
                    abort(503, "IFI Isaac Lab runtime or selected NPZ is unavailable")
                env.pop("CUDA_VISIBLE_DEVICES", None)
                env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                           PXR_WORK_THREAD_LIMIT="8", NO_PROXY="*", no_proxy="*")
                command = [str(python), "-u", str(source_root / "scripts/record_motionlab_policy.py"),
                           "--task", run_args["ifi_task"], "--checkpoint", str(ckpt.resolve()),
                           "--motion", str(motion), "--clip", clip, "--record", str(temporary),
                           "--headless", "--device", run_args.get("evaluation_device", "cpu")]
                cwd = source_root
            if run_args.get("backend") == "robonaldo_physx":
                source_root = Path(run_args["source_root"])
                env.pop("CUDA_VISIBLE_DEVICES", None)
                env.update(OMNI_KIT_ALLOW_ROOT="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                           VK_DRIVER_FILES="/workspace/nvidia_egl_vulkan_icd.json",
                           VK_ICD_FILENAMES="/workspace/nvidia_egl_vulkan_icd.json",
                           XDG_RUNTIME_DIR="/tmp/robonaldo-runtime")
                command = [str(python), "-u", str(source_root / "scripts/k1/evaluate_tracking.py"),
                    "--checkpoint", str(ckpt.resolve()), "--motion", run_args["motion_file"],
                    "--yaml", run_args["yaml"], "--output", str(temporary.with_suffix(".evaluation.json")),
                    "--record", str(temporary), "--num_envs", "1", "--seed", "123", "--steps", "650",
                    "--continue_after_goal", "--headless", "--device", run_args["evaluation_device"],
                    "--kit_args=--/renderer/multiGpu/enabled=false --/persistent/isaac/asset_root/cloud="
                    + str(source_root / "outputs/stage3a_dynamic_ball_curriculum_20261201/nucleus")]
                cwd = source_root
            with log.open("ab", buffering=0) as stream:
                process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                           stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            job = {"id": identifier, "run": run, "clip": clip, "checkpoint": ckpt.name, "status": "running",
                   "started_at": time.time(), "process": process, "output": output, "temporary": temporary, "log": log}
            self.jobs[identifier] = job
            return self.job_status(job)


def create_app(repo=None):
    repo = repo or Repository()
    app = Flask(__name__, static_folder=str(STATIC), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    from dashboard.live_kick import register as register_live_kick
    register_live_kick(app)

    @app.errorhandler(400)
    @app.errorhandler(403)
    @app.errorhandler(404)
    @app.errorhandler(409)
    @app.errorhandler(503)
    def error(exc):
        return jsonify(error=exc.description), exc.code

    @app.after_request
    def compress(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.path.startswith("/api/") or request.path == "/" or request.path.endswith((".html", ".js")):
            response.headers["Cache-Control"] = "no-store"
        if not response.direct_passthrough and "gzip" in request.headers.get("Accept-Encoding", "") and len(response.get_data()) > 2048:
            response.set_data(gzip.compress(response.get_data(), compresslevel=3))
            response.headers["Content-Encoding"] = "gzip"
            response.headers["Vary"] = "Accept-Encoding"
        return response

    @app.before_request
    def local_mutations():
        # State-changing browser requests are same-origin only.
        if request.method in {"POST", "DELETE"} and request.headers.get("Origin"):
            from urllib.parse import urlsplit

            if urlsplit(request.headers["Origin"]).netloc != request.host:
                abort(403, "Cross-origin state changes are not allowed")

    @app.get("/")
    def index():
        return send_from_directory(STATIC, "index.html")

    @app.get("/assets/<path:filename>")
    def asset(filename):
        return send_from_directory(K1.description_dir, filename)

    @app.get("/api/config")
    def config():
        return jsonify(default_run=repo.default_run, recording_gpu=repo.record_gpu, refresh_seconds=5,
                       frameworks=framework_options(repo.visible_runs()))

    @app.get("/api/football")
    def football_config():
        try:
            config = FootballConfig.from_dict(json.loads(request.args.get("scene_options", "{}")))
        except (ValueError, TypeError) as exc:
            abort(400, str(exc))
        return jsonify(config.to_dict())

    @app.get("/api/model")
    def model():
        return jsonify(repo.cached("model", model_description))

    @app.get("/api/runs")
    def runs():
        return jsonify(repo.visible_runs())

    @app.get("/api/status")
    def status():
        folder, args = repo.run(request.args.get("run"))
        train = numeric_rows(folder / "train_log.csv")
        latest = train[-1] if train else {}
        launch = read_json(folder / "launch.json", {})
        alive = process_alive(launch.get("pid"))
        coverage = read_json(folder / "coverage.json", {})
        iteration = int(latest.get("iteration", coverage.get("iteration", 0)))
        checkpoints = [{"name": p.name, "iteration": int(p.stem[5:]), "bytes": p.stat().st_size}
                       for p in sorted(folder.glob("ckpt_[0-9][0-9][0-9][0-9][0-9][0-9].pt"))]
        evaluation = numeric_rows(folder / "eval.csv")
        return jsonify(run=folder.name, **run_presentation(folder, args), robot="k1", running=alive, pid=launch.get("pid"),
                       algorithm=args.get('algorithm','supermimic'), backend=args.get('backend'), task=args.get('task', 'tracking'),
                       soccer_skill=args.get('soccer_skill'),
                       approach_scene=args.get('approach_scene'),
                       state="running" if alive else "queued" if args.get("queue_state") == "queued" else "failed" if args.get("queue_state") == "failed" else "prepared" if args.get("prepared_only") else "completed" if iteration >= args["iterations"] else "stopped",
                       queue_order=args.get("queue_order"), queue_error=args.get("queue_error"),
                       reference_version=args.get("reference_version"),
                       iteration=iteration, target_iterations=args["iterations"], latest=latest,
                       gpu=launch.get("cuda_visible_devices"), motion_count=args.get("motion_count", 0),
                       total_frames=args.get("motion_total_frames", 0), duration_hours=args.get("motion_duration_hours", 0),
                       num_envs=args.get("num_envs"), checkpoints=checkpoints, evaluation=evaluation[-1] if evaluation else None,
                       coverage={"seen": coverage.get("seen_motions", 0), "total": coverage.get("total_motions", 0)},
                       log_updated=(folder / "train_log.csv").stat().st_mtime if train else None, server_time=time.time())

    @app.delete("/api/recordings")
    def delete_recording():
        run = request.args.get("run") or repo.default_run
        clip = request.args.get("clip")
        checkpoint = request.args.get("checkpoint")
        if not clip or not checkpoint:
            abort(400, "run, clip and checkpoint are required")
        deleted = repo.delete_recordings(run, clip, checkpoint)
        return jsonify(run=run, clip=clip, checkpoint=checkpoint, recordings_deleted=deleted)

    @app.get("/api/curves")
    def curves():
        folder, run_args = repo.run(request.args.get("run"))
        return jsonify(train=numeric_rows(folder / "train_log.csv"), evaluation=numeric_rows(folder / "eval.csv"))

    @app.get("/api/motions")
    def motions():
        return jsonify(repo.motion_items(request.args.get('run')))

    @app.get('/api/catalog')
    def catalog():
        items = repo.catalog_items(request.args.get('run'), request.args.get('framework'))
        return jsonify(motions=items, summary=summarize(items), taxonomy=TAXONOMY,
                       unique_motion_count=len({(item['id'], item['csv_sha256']) for item in items}))

    @app.get("/api/motion/<clip>")
    def motion(clip):
        _, path, meta = repo.clip(request.args.get("run"), clip)

        def load():
            raw = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
            fps = float(meta.get("fps", 50))
            if raw.shape[1] != 29 or len(raw) < 2 or not np.isfinite(raw).all():
                abort(409, "Invalid K1 motion data")
            quat = raw[:, 3:7]
            norms = np.linalg.norm(quat, axis=1, keepdims=True)
            if (norms < 1e-8).any():
                abort(409, "Invalid root quaternion")
            return {"id": clip, "kind": "reference", "fps": fps, "frames": len(raw),
                    "duration": (len(raw) - 1) / fps, "joint_names": list(K1.joint_names),
                    "reference": {"root_p": raw[:, :3].tolist(), "root_quat": (quat / norms).tolist(),
                                  "q": raw[:, 7:].tolist(), "qd": np.gradient(raw[:, 7:], 1 / fps, axis=0).tolist()},
                    "metadata": meta}

        return jsonify(repo.cached((str(path), path.stat().st_mtime_ns), load))

    @app.post("/api/recordings")
    def record():
        data = request.get_json(silent=True) or {}
        run = data.get("run") or repo.default_run
        if not isinstance(data.get("clip"), str):
            abort(400, "Select a motion first")
        return jsonify(repo.start_recording(run, data["clip"], data.get("checkpoint"), data.get("scene", "lab"), data.get("scene_options")))

    @app.get("/api/recordings")
    def recording_list():
        run = request.args.get("run") or repo.default_run
        _, run_args = repo.run(run)
        if run_args.get("training_stage") == "approach_ball":
            return jsonify(status="goal_training", message="接近球并停稳训练；等待独立物理评估回放。")
        if run_args.get("training_stage") == "locomotion_control":
            dataset = "natural30000" if "strategy_v2_30000" in run else "natural5000" if run.startswith("ifi_k1_natural_retrain5000_") else "natural"
            replay = "/static/locomotion.html?dataset=" + dataset if run.startswith("ifi_k1_natural_") else "/static/locomotion.html"
            return jsonify(status="command_evaluation", replay_url=replay)
        clip = request.args.get("clip", "")
        try:
            options = json.loads(request.args.get("scene_options", "{}"))
        except (ValueError, TypeError):
            abort(400, "Invalid scene options JSON")
        identifier, output, ckpt = repo.recording_paths(run, clip, request.args.get("checkpoint"), request.args.get("scene", "lab"), options)
        with repo.job_lock:
            if identifier in repo.jobs:
                return jsonify(repo.job_status(repo.jobs[identifier]))
        return jsonify(id=identifier, status="ready" if output.exists() else "missing", checkpoint=ckpt.name)

    @app.get("/api/recordings/<identifier>")
    def recording(identifier):
        if not re.fullmatch(r"[0-9a-f]{24}", identifier):
            abort(404)
        folder, run_args = repo.run(request.args.get("run"))
        path = repo.root / "data/dashboard_recordings" / folder.name / (identifier + ".npz")
        if not path.exists():
            abort(404, "Recording is not ready")

        def load():
            with np.load(path, allow_pickle=False) as data:
                if str(data["robot"].item()) != "k1" or list(data["joint_names"]) != list(K1.joint_names):
                    abort(409, "Recording joint order does not match K1")
                f = data["f"][:, 0]
                quat = data["root_quat"][:, 0]
                frames = len(f)
                metadata = read_json(path.with_suffix(".json"), {})
                result = {**training_details(run_args, folder.name),
                        "id": str(data["names"][0]), "kind": "policy", "fps": 50, "frames": frames,
                        "duration": (frames - 1) / 50, "joint_names": list(K1.joint_names),
                        "checkpoint": metadata.get("checkpoint"),
                        "failed": bool(data["failed"][0]), "norm_return": float(data["per_clip_return"][0]),
                        "recovery_task": run_args.get("task") in {"recovery_native", "recovery_humanup"},
                        "recovery_success": (bool(data["recovery_success"][0]) if "recovery_success" in data
                                             else None),
                        "reference": {"root_p": data["ref_root_p"][f].tolist(),
                                      "root_quat": Rotation.from_matrix(data["ref_root_R"][f]).as_quat().tolist(),
                                      "q": data["ref_q"][f].tolist(), "qd": data["ref_qd"][f].tolist()},
                        "policy": {"root_p": data["root_p"][:, 0].tolist(),
                                   "root_quat": np.concatenate((quat[:, 1:], quat[:, :1]), axis=1).tolist(),
                                   "q": data["q"][:, 0].tolist(), "qd": data["qd"][:, 0].tolist(),
                                   "alive": data["alive"][:, 0].tolist()}}
                if run_args.get("backend") in {"ifi_physx", "robonaldo_physx"}:
                    result["backend"] = "Isaac Lab / PhysX"
                    result["return_label"] = "累计奖励"
                    result["report"] = read_json(path.with_suffix(".report.json"), {})
                    result["policy"]["body_names"] = data["body_names"].tolist()
                    result["policy"]["body_p"] = data["body_pos_w"].tolist()
                    result["policy"]["body_quat"] = data["body_quat_w"][..., [1, 2, 3, 0]].tolist()
                if "ball_pose" in data:
                    result["scene"] = json.loads(str(data["scene_json"].item()))
                    result["ball"] = {"pose": data["ball_pose"][:, 0].tolist(), "velocity": data["ball_velocity"][:, 0].tolist()}
                if metadata.get("kick_test"):
                    result["kick_test"] = metadata["kick_test"]
                return result

        report_path = path.with_suffix(".report.json")
        metadata_path = path.with_suffix(".json")
        report_stamp = report_path.stat().st_mtime_ns if report_path.exists() else 0
        metadata_stamp = metadata_path.stat().st_mtime_ns if metadata_path.exists() else 0
        return jsonify(repo.cached((str(path), path.stat().st_mtime_ns, report_stamp, metadata_stamp), load))

    @app.get("/api/download")
    def download():
        kind = request.args.get("kind", "train")
        folder, _ = repo.run(request.args.get("run"))
        if kind == "motion":
            _, path, _ = repo.clip(folder.name, request.args.get("clip", ""))
        elif kind in {"train", "eval"}:
            path = folder / ("train_log.csv" if kind == "train" else "eval.csv")
        else:
            abort(400)
        if not path.is_file():
            abort(404)
        return send_file(path, as_attachment=True, download_name=path.name)

    register_dataset_routes(app, repo)
    app.repo = repo
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--run", default=DEFAULT_RUN)
    parser.add_argument("--record-gpu", default="2", help="separate GPU used for selected policy rollouts")
    parser.add_argument("--no-record", action="store_true", help="serve existing data without launching GPU jobs")
    args = parser.parse_args()
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    app = create_app(Repository(default_run=args.run, record_gpu=None if args.no_record else args.record_gpu))
    print(f"K1 MotionLab: http://{args.host}:{args.port}", flush=True)
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False, debug=False)


if __name__ == "__main__":
    main()
