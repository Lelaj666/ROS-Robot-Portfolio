"""Snapshot MotionLab's visible K1 trajectories into named IFI training NPZs.

CSV root quaternions are xyzw; IFI/PhysX NPZ quaternions are wxyz.
Forward kinematics uses IFI's own K1 model, never a source G1/T1 model.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

import mujoco
import numpy as np

from retarget_t1_kick_to_k1 import angular_velocity

ROOT = Path(__file__).resolve().parents[1]


def convert(csv, metadata, joint_names, model, output):
    raw = np.loadtxt(csv, delimiter=",", ndmin=2)
    fps = float(metadata.get("fps", 50))
    if raw.shape[1] != 29 or len(raw) < 3 or not np.isfinite(raw).all() or fps != 50:
        raise ValueError(f"Invalid 50 Hz K1 trajectory: {csv}")
    norms = np.linalg.norm(raw[:, 3:7], axis=1)
    if np.min(norms) < 1e-8:
        raise ValueError(f"Zero root quaternion: {csv}")
    q = raw[:, 7:]
    joint_ids = [model.joint(name).id for name in joint_names]
    limits = model.jnt_range[joint_ids]
    excess = np.maximum(limits[:, 0] - q, q - limits[:, 1])
    if excess.max() > 2e-4:
        raise ValueError(f"Joint hard limit exceeded by {excess.max()} rad: {csv}")
    data = mujoco.MjData(model)
    positions, quaternions = [], []
    for frame in raw:
        data.qpos[:3] = frame[:3]
        data.qpos[3:7] = frame[[6, 3, 4, 5]] / np.linalg.norm(frame[3:7])
        data.qpos[model.jnt_qposadr[joint_ids]] = frame[7:]
        mujoco.mj_kinematics(model, data)
        positions.append(data.xpos[1:].copy())
        quaternions.append(data.xquat[1:].copy())
    p, quat = np.array(positions), np.array(quaternions)
    fields = dict(fps=np.array([fps]), joint_names=np.array(joint_names),
                  body_names=np.array([model.body(i).name for i in range(1, model.nbody)]),
                  joint_pos=q, joint_vel=np.gradient(q, 1 / fps, axis=0),
                  body_pos_w=p, body_quat_w=quat,
                  body_lin_vel_w=np.gradient(p, 1 / fps, axis=0),
                  body_ang_vel_w=angular_velocity(quat, fps))
    np.savez_compressed(output, **{k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in fields.items()})
    return {"frames": len(raw), "fps": fps, "max_hard_limit_excess_rad": float(max(0, excess.max())),
            "npz_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--motionlab-root", type=Path, default=ROOT.parent / "supermimic_vibed")
    parser.add_argument("--output", type=Path, default=ROOT / "booster_assets-main/motions/K1/motionlab")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    request = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    catalog = json.load(request.open(args.url + "/api/catalog", timeout=20))["motions"]
    # Preserve each visible (identifier, content) pair exactly once.
    unique = {(item["id"], item["csv_sha256"]): item for item in catalog
              if not item["run"].startswith("ifi_")}
    model_path = ROOT / "booster_assets-main/robots/K1/K1_22dof.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    manifest = {"robot": "k1", "status": "preparing", "quaternion_order": "xyzw", "clips": {}, "motions": [],
                "source": args.url, "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest()}
    used_names = set()
    for (identifier, digest), item in sorted(unique.items()):
        run = args.motionlab_root / "logs" / item["run"]
        config = json.loads((run / "args.json").read_text())
        directory = Path(config["motion_dir"])
        if not directory.is_absolute():
            directory = args.motionlab_root / directory
        library = json.loads((directory / "manifest.json").read_text())
        names = library["joint_names"]
        if "joint_names" in manifest and names != manifest["joint_names"]:
            raise ValueError("Inconsistent source joint names")
        manifest["joint_names"] = names
        filename = identifier if identifier not in used_names else identifier + "_" + digest[:8]
        used_names.add(filename)
        source = directory / (identifier + ".csv")
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed during snapshot: {source}")
        destination = output / (filename + ".csv")
        shutil.copyfile(source, destination)
        metadata = dict(library["clips"][source.name])
        validation = convert(destination, metadata, names, model, output / (filename + ".npz"))
        metadata.update(csv_sha256=digest, output_frames=validation["frames"], fps=50,
                        motion_file=filename + ".npz", origin_run=item["run"],
                        validation=validation, source_robot=item["source_robot"],
                        display_name=item["name"])
        manifest["clips"][destination.name] = metadata
        manifest["motions"].append(filename + ".npz")
        print(f"[{len(manifest['motions'])}/{len(unique)}] {filename}: {validation['frames']} frames", flush=True)
    manifest["status"] = "complete"
    manifest["motion_count"] = len(manifest["motions"])
    manifest["total_frames"] = sum(m["output_frames"] for m in manifest["clips"].values())
    manifest["source_counts"] = dict(Counter(m["source_robot"] for m in manifest["clips"].values()))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps({k: manifest[k] for k in ("motion_count", "total_frames", "source_counts")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
