"""Local transport for the fixed K1 live policy worker."""
import http.client
import json
import os
from pathlib import Path
import subprocess
import threading

ROOT = Path('/workspace/RoboNaldo')
FOLDER = ROOT / 'outputs/motionlab_right_kick_live_20261216'
CHECKPOINT = ROOT / 'logs/rsl_rl/k1_flat/2026-12-11_01-23-20_k1_stage3a_arm_action_penalty_10000/model_417300.pt'
_lock = threading.Lock()
_process = None


def proxy(method='GET', payload=None):
    conn = http.client.HTTPConnection('127.0.0.1', 8830, timeout=2)
    try:
        conn.request(method, '/state' if method == 'GET' else '/control',
                     body=json.dumps(payload) if payload is not None else None,
                     headers={'Content-Type': 'application/json'})
        response = conn.getresponse()
        return json.loads(response.read()), response.status
    finally:
        conn.close()


def start():
    global _process
    with _lock:
        try:
            return proxy()[0]
        except OSError:
            pass
        if _process is not None and _process.poll() is None:
            return {'phase': 'starting', 'message': '正在启动实时仿真'}
        FOLDER.mkdir(exist_ok=True, parents=True)
        command = ['/workspace/miniforge3/envs/robonaldo/bin/python', '-u',
            str(ROOT / 'scripts/k1/live_kick.py'), '--checkpoint', str(CHECKPOINT),
            '--yaml', str(CHECKPOINT.parent / 'params/task_params.yaml'),
            '--device', 'cpu', '--headless',
            '--kit_args=--/renderer/multiGpu/enabled=false --/persistent/isaac/asset_root/cloud='
            + str(ROOT / 'outputs/stage3a_dynamic_ball_curriculum_20261201/nucleus')]
        env = {k: v for k, v in os.environ.items() if k.lower() not in
               {'http_proxy', 'https_proxy', 'all_proxy', 'cuda_visible_devices'}}
        env.update(OMNI_KIT_ALLOW_ROOT='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
            VK_DRIVER_FILES='/workspace/nvidia_egl_vulkan_icd.json',
            VK_ICD_FILENAMES='/workspace/nvidia_egl_vulkan_icd.json', XDG_RUNTIME_DIR='/tmp/robonaldo-runtime')
        with (FOLDER / 'worker.log').open('ab', buffering=0) as log:
            _process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        (FOLDER / 'worker.json').write_text(json.dumps({'pid': _process.pid, 'command': command}, indent=2))
        return {'phase': 'starting', 'message': '正在启动实时仿真'}


def register(app):
    from flask import jsonify, request

    @app.post('/api/live-kick/start')
    def launch():
        return jsonify(start())

    @app.get('/api/live-kick/state')
    def state():
        try:
            data, status = proxy()
            return jsonify(data), status
        except OSError:
            return jsonify(phase='offline', message='点击启动实时仿真'), 503

    @app.post('/api/live-kick/control')
    def control():
        try:
            data, status = proxy('POST', request.get_json())
            return jsonify(data), status
        except OSError:
            return jsonify(error='实时仿真尚未启动'), 503
