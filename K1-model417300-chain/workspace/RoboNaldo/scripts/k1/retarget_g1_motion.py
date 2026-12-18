"""Retarget the original G1 NPZ with bounded IK, then bake named K1 poses.

Uses MuJoCo only for source/target forward kinematics, batched Torch IK for the
limb-length adaptation, and the K1 URDF's joint and speed limits. Training and
the final reference validation run in Isaac Lab.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "source/whole_body_tracking/whole_body_tracking/assets"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", type=Path, default=ROOT / "motions/right_kick.npz")
parser.add_argument("--output", type=Path, default=ROOT / "motions/k1_right_kick_ik.npz")
parser.add_argument("--g1-model", type=Path, default=ASSETS / "unitree_g1_retarget/g1_mocap_29dof.xml")
parser.add_argument("--g1-model-source", type=Path, default=Path(
    "/workspace/video2robot/third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml"))
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--iterations", type=int, default=40)
args = parser.parse_args()
if args.input.resolve() == args.output.resolve():
    parser.error("Input and output must differ")
if args.iterations < 1:
    parser.error("--iterations must be positive")


def main():
    import mujoco
    import numpy as np
    import torch
    from retarget_backend.retarget import RobotSource, K1Retargeter
    from retarget_backend.robot_spec import K1
    from motion_math import angular_velocity

    torch.set_num_threads(4)
    if not args.g1_model.exists():
        model_source = args.g1_model_source
        tree = ET.parse(model_source)
        meshdir = tree.getroot().find("compiler").get("meshdir", "")
        assets = {Path(model_source.name): model_source}
        for mesh in tree.getroot().findall("asset/mesh"):
            relative = Path(meshdir) / mesh.get("file")
            assets[relative] = model_source.parent / relative
        args.g1_model.parent.mkdir(parents=True, exist_ok=True)
        for relative, source in assets.items():
            target = args.g1_model.parent / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        if model_source.name != args.g1_model.name:
            shutil.copy2(model_source, args.g1_model)
    original_hash = hashlib.sha256(args.input.read_bytes()).hexdigest()
    source = RobotSource("g1", args.g1_model)
    p, rotations, q, info = source.load(args.input)
    print(f"[IK] Original G1: {len(q)} frames, {q.shape[1]} joints; source FK verified", flush=True)
    solver = K1Retargeter(args.device)
    converted, metrics = solver.convert(source, p, rotations, q, iterations=args.iterations, batch_size=256)
    model = mujoco.MjModel.from_xml_path(str(K1.mjcf_path))
    state = mujoco.MjData(model)
    columns = [model.jnt_qposadr[model.joint(name).id] for name in K1.joint_names]
    all_p, all_quat = [], []
    for frame in converted:
        state.qpos[:3] = frame[:3]
        state.qpos[3:7] = frame[[6, 3, 4, 5]]
        state.qpos[columns] = frame[7:]
        mujoco.mj_kinematics(model, state)
        all_p.append(state.xpos[1:].copy())
        all_quat.append(state.xquat[1:].copy())
    all_p, all_quat = np.array(all_p, dtype=np.float32), np.array(all_quat, dtype=np.float32)
    joint_pos = converted[:, 7:].astype(np.float32)
    joint_vel = np.gradient(joint_pos, 0.02, axis=0).astype(np.float32)
    caps = np.array([motor.velocity for motor in K1.motors])
    speed_ratio = float((np.abs(joint_vel) / caps).max())
    if speed_ratio > 1.0 + 1e-5:
        raise RuntimeError(f"Retargeted reference exceeds joint speed limits: ratio={speed_ratio}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, fps=np.array([50.0], dtype=np.float32), joint_pos=joint_pos, joint_vel=joint_vel,
        body_pos_w=all_p, body_quat_w=all_quat,
        body_lin_vel_w=np.gradient(all_p, 0.02, axis=0).astype(np.float32),
        body_ang_vel_w=angular_velocity(all_quat, 50.0),
        joint_names=np.array(K1.joint_names), body_names=np.array([model.body(i).name for i in range(1, model.nbody)]),
    )
    report = {**info, "source_motion": str(args.input.resolve()), "source_sha256": original_hash,
              "source_model_sha256": hashlib.sha256(args.g1_model.read_bytes()).hexdigest(),
              "target_model_sha256": hashlib.sha256(K1.mjcf_path.read_bytes()).hexdigest(),
              "output": str(args.output.resolve()), "source_joints": q.shape[1], "target_joints": 22,
              "iterations": args.iterations, "retarget_metrics": metrics,
              "max_joint_velocity_limit_ratio": speed_ratio, "training_started": False}
    args.output.with_suffix(".retarget.json").write_text(json.dumps(report, indent=2) + "\n")
    assert original_hash == hashlib.sha256(args.input.read_bytes()).hexdigest()
    print(f"G1_TO_K1_RETARGET_OK frames={len(q)} joints=29->22 speed_limit_ratio={speed_ratio:.4f}", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
