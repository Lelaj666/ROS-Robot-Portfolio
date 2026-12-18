"""Register the selected right-foot checkpoint with the local MotionLab adapter."""

import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT.parent / "supermimic_vibed"
sys.path.insert(0, str(LAB))
from dashboard.server import Repository
from motionlab_export import rotate_vectors, rotate_quaternions
from supermimic.robot_spec import K1


def main():
    selection = json.loads((ROOT / "outputs/k1_right_kick_natural_20261215/selection.json").read_text())
    checkpoint = Path(selection["selected_checkpoint"])
    source = ROOT / "motions/k1_right_kick_natural_arm_swing_v3.npz"
    run = "robonaldo_k1_right_kick_417300_deploy_20261216"
    folder = LAB / "logs" / run
    dataset = folder / "reference"
    dataset.mkdir(parents=True, exist_ok=True)
    target = folder / "ckpt_417300.pt"
    if not target.exists():
        shutil.copy2(checkpoint, target)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(target) == digest(checkpoint)
    with np.load(source, allow_pickle=False) as data:
        root = list(data["body_names"]).index("Trunk")
        order = [list(data["joint_names"]).index(name) for name in K1.joint_names]
        quat = rotate_quaternions(data["body_quat_w"][:, root])[:, [1, 2, 3, 0]]
        raw = np.column_stack((rotate_vectors(data["body_pos_w"][:, root]), quat, data["joint_pos"][:, order]))
    csv = dataset / "k1_right_kick.csv"
    np.savetxt(csv, raw, delimiter=",")
    def write(path, data):
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    write(dataset / "manifest.json", {"robot": "k1", "status": "complete", "quaternion_order": "xyzw",
        "joint_names": list(K1.joint_names), "clips": {csv.name: {"fps": 50, "output_frames": len(raw),
        "display_name": "右脚踢球 · 已选网络 417300", "source_robot": "k1", "csv_sha256": digest(csv),
        "motion_file": str(source), "category": "kick"}}})
    write(folder / "args.json", {"robot": "k1", "algorithm": "rsl_rl_ppo", "backend": "robonaldo_physx",
        "training_framework": "robonaldo", "simulation_backend": "Isaac Lab / PhysX",
        "display_name": "K1 · 右脚踢球网络 417300 · 足球场部署验证",
        "training_stage_label": "已选右脚网络 · 原训练球场配置", "task": "football_skill",
        "soccer_skill": "shoot", "soccer_rl_enabled": True, "score_units": "累计奖励",
        "source_root": str(ROOT), "source_run": str(checkpoint.parent), "source_sha256": digest(checkpoint),
        "ifi_python": str(ROOT.parent / "miniforge3/envs/robonaldo/bin/python"),
        "motion_dir": str(dataset), "motion_file": str(source),
        "yaml": str(checkpoint.parent / "params/task_params.yaml"), "evaluation_device": "cuda:3",
        "iterations": 417300, "num_envs": 64, "motion_count": 1, "motion_total_frames": len(raw),
        "motion_duration_hours": (len(raw) - 1) / 50 / 3600})
    write(folder / "coverage.json", {"iteration": 417300, "seen_motions": 1, "total_motions": 1,
        "transition_counts": {"k1_right_kick": 1}, "count_note": "Training participation; exact transition count unavailable"})
    output = ROOT / "outputs/motionlab_right_kick_deploy_20261216/policy.npz"
    if output.exists():
        repo = Repository(default_run=run)
        fingerprint, recording, _ = repo.recording_paths(run, "k1_right_kick", target.name, "football")
        shutil.copy2(output, recording)
        shutil.copy2(output.with_suffix(".report.json"), recording.with_suffix(".report.json"))
        write(recording.with_suffix(".json"), {"id": fingerprint, "run": run, "clip": "k1_right_kick",
            "checkpoint": target.name, "started_at": time.time(), "source_checkpoint_sha256": digest(checkpoint)})
    print(run)


if __name__ == "__main__":
    main()
