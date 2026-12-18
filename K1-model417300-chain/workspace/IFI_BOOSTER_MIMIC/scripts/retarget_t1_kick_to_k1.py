"""Retarget a T1 tracking NPZ to K1 with bounded, body-space inverse kinematics.

Run in the gmr environment; Isaac Sim and a GPU are not required. The result is
a kinematic training reference, not a trained policy or a dynamics validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "booster_assets-main"
BODY_MAP = {
    "Trunk": "Trunk", "Head_1": "H1", "Head_2": "H2",
    "Left_Arm_1": "AL1", "Left_Arm_2": "AL2", "Left_Arm_3": "AL3",
    "Right_Arm_1": "AR1", "Right_Arm_2": "AR2", "Right_Arm_3": "AR3",
    "left_hand_link": "left_hand_link", "right_hand_link": "right_hand_link",
    "Left_Hip_Pitch": "Hip_Pitch_Left", "Left_Hip_Roll": "Hip_Roll_Left",
    "Left_Hip_Yaw": "Hip_Yaw_Left", "Left_Shank": "Shank_Left",
    "Left_Ankle_Cross": "Ankle_Cross_Left", "left_foot_link": "left_foot_link",
    "Right_Hip_Pitch": "Hip_Pitch_Right", "Right_Hip_Roll": "Hip_Roll_Right",
    "Right_Hip_Yaw": "Hip_Yaw_Right", "Right_Shank": "Shank_Right",
    "Right_Ankle_Cross": "Ankle_Cross_Right", "right_foot_link": "right_foot_link",
}


def foot_vertices(model: mujoco.MjModel, body: int) -> np.ndarray:
    """All foot visual vertices and collision-box corners in the body frame."""
    pieces = []
    for gid in np.flatnonzero(model.geom_bodyid == body):
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[gid]
            start, count = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            vertices = model.mesh_vert[start:start + count].astype(float)
        elif model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
            vertices = np.array(np.meshgrid(*[(-s, s) for s in model.geom_size[gid]])).reshape(3, -1).T
        else:
            raise ValueError(f"Unsupported foot geometry: {model.geom_type[gid]}")
        rot = Rotation.from_quat(model.geom_quat[gid][[1, 2, 3, 0]]).as_matrix()
        pieces.append(vertices @ rot.T + model.geom_pos[gid])
    if not pieces:
        raise ValueError(f"Foot {model.body(body).name} has no geometry")
    return np.concatenate(pieces)


def sole_heights(data: mujoco.MjData, feet: dict[int, np.ndarray]) -> np.ndarray:
    return np.array([(v @ data.xmat[b].reshape(3, 3)[2] + data.xpos[b, 2]).min()
                     for b, v in feet.items()])


def angular_velocity(quaternions: np.ndarray, fps: float) -> np.ndarray:
    """World-frame angular velocities, with one-sided endpoint differences."""
    count, bodies = quaternions.shape[:2]
    rotations = Rotation.from_quat(quaternions[..., [1, 2, 3, 0]].reshape(-1, 4))
    matrices = rotations.as_matrix().reshape(count, bodies, 3, 3)
    before = np.maximum(np.arange(count) - 1, 0)
    after = np.minimum(np.arange(count) + 1, count - 1)
    relative = matrices[after] @ matrices[before].swapaxes(-1, -2)
    angles = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec().reshape(count, bodies, 3)
    return angles * (fps / (after - before))[:, None, None]


def retarget(args: argparse.Namespace) -> dict:
    with np.load(args.input, allow_pickle=False) as archive:
        source = {name: archive[name] for name in archive.files}
    fps = float(source["fps"].reshape(-1)[0])
    frames = len(source["joint_pos"])
    if frames < 3 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("The source must have at least three frames and a positive FPS")
    source_bodies = source["body_names"].tolist()
    source_joints = source["joint_names"].tolist()
    for name in ("joint_pos", "body_pos_w", "body_quat_w"):
        if not np.isfinite(source[name]).all():
            raise ValueError(f"Source contains non-finite {name}")
    quat = source["body_quat_w"].astype(float)
    norms = np.linalg.norm(quat, axis=-1, keepdims=True)
    if (norms < 1e-8).any():
        raise ValueError("Source contains a zero quaternion")
    quat /= norms
    rotations = Rotation.from_quat(quat[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix()
    rotations = rotations.reshape(frames, len(source_bodies), 3, 3)

    target_xml = ASSETS / "robots/K1/K1_22dof.xml"
    target_urdf = ASSETS / "robots/K1/K1_22dof.urdf"
    source_xml = ASSETS / "robots/T1/T1_23dof.xml"
    model = mujoco.MjModel.from_xml_path(str(target_xml))
    data = mujoco.MjData(model)
    t1_model = mujoco.MjModel.from_xml_path(str(source_xml))
    t1_data = mujoco.MjData(t1_model)
    names = [model.joint(i).name for i in range(1, model.njnt)]
    bodies = [model.body(i).name for i in range(1, model.nbody)]
    if len(names) != 22 or len(bodies) != 23 or set(bodies) != set(BODY_MAP):
        raise ValueError("Expected the repository's 22-joint / 23-body K1 model")
    qadr = model.jnt_qposadr[1:]
    # The training URDF and MJCF must describe the same joint frames and limits.
    urdf_joints = {j.attrib["name"]: j for j in ET.parse(target_urdf).findall("joint")}
    for joint_id, name in enumerate(names, start=1):
        joint = urdf_joints[name]
        xyz = np.fromstring(joint.find("origin").get("xyz"), sep=" ")
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        limits = joint.find("limit")
        if not (np.allclose(xyz, model.body_pos[model.jnt_bodyid[joint_id]])
                and np.allclose(axis, model.jnt_axis[joint_id])
                and np.allclose([float(limits.get(k)) for k in ("lower", "upper")], model.jnt_range[joint_id])):
            raise ValueError(f"K1 URDF/MJCF frames or limits disagree at {name}")
        rpy = np.fromstring(joint.find("origin").get("rpy", "0 0 0"), sep=" ")
        if not np.allclose(rpy, 0):
            raise ValueError(f"Unexpected rotated joint frame: {name}")

    feet = {model.body(n).id: foot_vertices(model, model.body(n).id)
            for n in ("left_foot_link", "right_foot_link")}
    t1_feet = {t1_model.body(n).id: foot_vertices(t1_model, t1_model.body(n).id)
               for n in ("left_foot_link", "right_foot_link")}
    data.qpos[:3] = 0
    t1_data.qpos[:3] = 0
    mujoco.mj_forward(model, data)
    mujoco.mj_forward(t1_model, t1_data)
    scale = float(sole_heights(data, feet).min() / sole_heights(t1_data, t1_feet).min())
    root_source = source_bodies.index("Trunk")
    root_pos = source["body_pos_w"][:, root_source].astype(float) * scale
    root_pos[:, :2] -= root_pos[0, :2].copy()
    root_quat = quat[:, root_source]
    # Build a virtual K1 skeleton with K1 offsets and the source body rotations.
    # The virtual hip centre turns with the T1 waist. IK then absorbs the missing
    # K1 waist into the leg chains, instead of deleting that rotation.
    targets = np.zeros((frames, model.nbody, 3))
    targets[:, 1] = root_pos
    waist_rot = rotations[:, source_bodies.index("Waist")]
    trunk_rot = rotations[:, root_source]
    for b in range(2, model.nbody):
        parent = int(model.body_parentid[b])
        offset = model.body_pos[b]
        if bodies[b - 1] in ("Left_Hip_Pitch", "Right_Hip_Pitch"):
            targets[:, b] = root_pos + trunk_rot @ np.array([0.0, 0.0, offset[2]])
            targets[:, b] += waist_rot @ np.array([offset[0], offset[1], 0.0])
        else:
            parent_rotation = rotations[:, source_bodies.index(BODY_MAP[model.body(parent).name])]
            targets[:, b] = targets[:, parent] + parent_rotation @ offset

    aliases = {"ALeft_Shoulder_Pitch": "Left_Shoulder_Pitch", "ARight_Shoulder_Pitch": "Right_Shoulder_Pitch"}
    prior = source["joint_pos"][:, [source_joints.index(aliases.get(n, n)) for n in names]].astype(float)
    center = model.jnt_range[1:].mean(axis=1)
    half = np.diff(model.jnt_range[1:], axis=1)[:, 0] * args.limit_factor / 2
    lower, upper = center - half, center + half
    prior = np.clip(prior, lower + 1e-8, upper - 1e-8)
    leg_indices = np.array([i for i, n in enumerate(names) if any(s in n for s in ("Hip", "Knee", "Ankle"))])
    tracked = ["Left_Shank", "Right_Shank", "left_foot_link", "right_foot_link"]
    track_ids = np.array([model.body(n).id for n in tracked])
    orientation_ids = track_ids[2:]
    position_weights = np.array([6.0, 6.0, 20.0, 20.0])[:, None]
    joint_pos, body_pos, body_quat, heights, shifts, errors = [], [], [], [], [], []
    nonconverged = []
    correction = np.zeros(len(leg_indices))

    for frame in range(frames):
        data.qpos[:3] = root_pos[frame]
        data.qpos[3:7] = root_quat[frame]
        data.qpos[qadr] = prior[frame]
        target_rotations = rotations[frame, [source_bodies.index(BODY_MAP[n]) for n in tracked[2:]]]

        def residual(x):
            data.qpos[qadr[leg_indices]] = x
            mujoco.mj_kinematics(model, data)
            position_error = ((data.xpos[track_ids] - targets[frame, track_ids]) * position_weights).ravel()
            # Chordal SO(3) error is smooth at identity and independent of quat sign.
            rotation_error = 0.6 * (data.xmat[orientation_ids].reshape(-1, 3, 3) - target_rotations).ravel()
            posture_error = 0.025 * (x - prior[frame, leg_indices])
            smooth_error = 0.04 * (x - prior[frame, leg_indices] - correction)
            return np.concatenate((position_error, rotation_error, posture_error, smooth_error))

        result = least_squares(residual, np.clip(prior[frame, leg_indices] + correction,
                                                lower[leg_indices] + 1e-8, upper[leg_indices] - 1e-8),
                               bounds=(lower[leg_indices], upper[leg_indices]), max_nfev=80,
                               ftol=1e-7, xtol=1e-7, gtol=1e-7)
        if not result.success:
            nonconverged.append(frame)
        data.qpos[qadr[leg_indices]] = result.x
        correction = result.x - prior[frame, leg_indices]
        mujoco.mj_forward(model, data)
        errors.append(np.linalg.norm(data.xpos[track_ids] - targets[frame, track_ids], axis=-1))
        shift = args.foot_clearance - float(sole_heights(data, feet).min())
        data.qpos[2] += shift
        mujoco.mj_forward(model, data)
        joint_pos.append(data.qpos[qadr].copy())
        body_pos.append(data.xpos[1:].copy())
        body_quat.append(data.xquat[1:].copy())
        heights.append(sole_heights(data, feet))
        shifts.append(shift)
        if frame % 50 == 0 or frame == frames - 1:
            print(f"Retargeted {frame + 1}/{frames}", flush=True)

    positions = np.asarray(body_pos)
    quaternions = np.asarray(body_quat)
    # Continuous quaternion signs help downstream interpolation and inspection.
    for frame in range(1, frames):
        quaternions[frame, (quaternions[frame] * quaternions[frame - 1]).sum(axis=-1) < 0] *= -1
    joint_pos = np.asarray(joint_pos)
    output = {
        "fps": np.array([fps]), "joint_names": np.array(names), "body_names": np.array(bodies),
        "joint_pos": joint_pos.astype(np.float32),
        "joint_vel": np.gradient(joint_pos, 1 / fps, axis=0).astype(np.float32),
        "body_pos_w": positions.astype(np.float32), "body_quat_w": quaternions.astype(np.float32),
        "body_lin_vel_w": np.gradient(positions, 1 / fps, axis=0).astype(np.float32),
        "body_ang_vel_w": angular_velocity(quaternions, fps).astype(np.float32),
    }
    for key, value in output.items():
        if value.dtype.kind in "fc" and not np.isfinite(value).all():
            raise ValueError(f"Non-finite output: {key}")
    violations = int(((joint_pos < model.jnt_range[1:, 0] - 1e-7)
                      | (joint_pos > model.jnt_range[1:, 1] + 1e-7)).sum())
    speed_limits = np.array([float(urdf_joints[n].find("limit").get("velocity")) for n in names])
    peak_speeds = np.abs(output["joint_vel"]).max(axis=0)
    errors = np.asarray(errors)
    feet_heights = np.asarray(heights)
    report = {
        "input": str(args.input.resolve()), "output": str(args.output.resolve()),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "k1_xml_sha256": hashlib.sha256(target_xml.read_bytes()).hexdigest(),
        "k1_urdf_sha256": hashlib.sha256(target_urdf.read_bytes()).hexdigest(),
        "method": "K1 bone offsets + bounded leg IK + T1 waist compensation + per-frame sole alignment",
        "reference_type": "kinematic reference; no policy training or dynamic feasibility validation",
        "frames": frames, "fps": fps, "duration_s": (frames - 1) / fps,
        "joints": len(names), "bodies": len(bodies), "root_translation_scale": scale,
        "joint_limit_factor": args.limit_factor, "joint_position_limit_violations": violations,
        "ik_nonconverged_frames": nonconverged,
        "ik_position_errors_before_ground_alignment_m": {
            name: {"mean": float(errors[:, i].mean()), "max": float(errors[:, i].max())}
            for i, name in enumerate(tracked)
        },
        "root_z_alignment_shift_range_m": [min(shifts), max(shifts)],
        "minimum_foot_geometry_height_m": float(feet_heights.min()),
        "foot_clearance_m": args.foot_clearance,
        "foot_peak_geometry_height_m": {n: float(feet_heights[:, i].max())
                                         for i, n in enumerate(("left_foot_link", "right_foot_link"))},
        "peak_joint_speed_rad_s": dict(zip(names, peak_speeds.astype(float).tolist())),
        "urdf_speed_limit_exceedances": {
            n: {"peak_rad_s": float(peak), "limit_rad_s": float(limit)}
            for n, peak, limit in zip(names, peak_speeds, speed_limits) if peak > limit
        },
        "ground_alignment_assumption": "At least one supporting foot throughout this kick; not for aerial motions",
        "body_map_k1_to_t1": BODY_MAP,
    }
    if violations or nonconverged:
        raise RuntimeError(f"Invalid retargeting result: {violations} limit violations, {nonconverged=}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)
    report_path = args.output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    # Common replay/conversion layout: root xyz, quaternion xyzw, named MJCF joints.
    csv_path = args.output.with_suffix(".csv")
    np.savetxt(csv_path, np.column_stack((positions[:, 0], quaternions[:, 0, [1, 2, 3, 0]], joint_pos)), delimiter=",")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ASSETS / "motions/T1/video_012.npz")
    parser.add_argument("--output", type=Path, default=ASSETS / "motions/K1/video_012.npz")
    parser.add_argument("--limit-factor", type=float, default=0.9, help="Fraction of the hard joint range, matching K1 training soft limits")
    parser.add_argument("--foot-clearance", type=float, default=0.005)
    args = parser.parse_args()
    if not 0 < args.limit_factor <= 1 or args.foot_clearance < 0:
        parser.error("Require 0 < limit-factor <= 1 and foot-clearance >= 0")
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    retarget(args)


if __name__ == "__main__":
    main()
