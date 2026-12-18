"""Bake a named K1 reference into Isaac order and check a free-base PD rollout.

The full-reference check writes prescribed poses to validate kinematics. The
subsequent gravity-enabled rollout writes position/velocity targets only after
its initial reset. A fall in that rollout is reported separately from reference
validity; no learned balance policy or PPO training is used by this script.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback
import xml.etree.ElementTree as ET

from motion_math import angular_velocity

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/whole_body_tracking"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", type=Path, default=ROOT / "motions/k1_right_kick_ik.npz")
parser.add_argument("--output", type=Path, default=ROOT / "motions/k1_right_kick.npz")
parser.add_argument("--rollout-frames", type=int, default=None, help="Maximum reference frames for the PD rollout")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.rollout_frames is not None and args.rollout_frames < 2:
    parser.error("--rollout-frames must be at least 2")
if args.input.resolve() == args.output.resolve():
    parser.error("Input and output must be different files")
launcher = AppLauncher(args)


def foot_collision_vertices(urdf):
    import numpy as np

    result = {}
    for link in ET.parse(urdf).getroot().findall("link"):
        if link.get("name") not in ("left_foot_link", "right_foot_link"):
            continue
        vertices = []
        for collision in link.findall("collision"):
            box, mesh = collision.find("geometry/box"), collision.find("geometry/mesh")
            if box is not None:
                size = np.fromstring(box.get("size"), sep=" ") / 2
                corners = np.array(np.meshgrid(*[(-s, s) for s in size])).reshape(3, -1).T
            elif mesh is not None:
                path = urdf.parent / mesh.get("filename")
                raw = path.read_bytes()
                triangles = int.from_bytes(raw[80:84], "little")
                if len(raw) == 84 + 50 * triangles:
                    dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
                    corners = np.frombuffer(raw, dtype=dtype, count=triangles, offset=84)["vertices"].reshape(-1, 3)
                else:
                    corners = np.array([list(map(float, line.split()[1:]))
                                        for line in raw.decode("ascii").splitlines() if line.strip().startswith("vertex ")])
                if corners.ndim != 2 or corners.shape[1] != 3 or not len(corners) or not np.isfinite(corners).all():
                    raise ValueError(f"Invalid foot STL: {path}")
                corners = np.unique(corners, axis=0) * np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            else:
                raise ValueError("Foot-ground check supports box and STL mesh colliders")
            origin = collision.find("origin")
            xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            r, p, y = rpy
            rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
            ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
            rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
            vertices.append(corners @ (rz @ ry @ rx).T + xyz)
        if not vertices:
            raise ValueError(f"No foot colliders: {link.get('name')}")
        result[link.get("name")] = np.concatenate(vertices)
    if len(result) != 2:
        raise ValueError("Expected both K1 feet")
    return result


def main():
    import numpy as np
    import torch

    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation
    from whole_body_tracking.robots.k1 import K1_CFG, K1_ROOT_BODY, K1_URDF_PATH, K1_USD_PATH
    from whole_body_tracking.tasks.tracking.mdp.motion_loader import MotionLoader

    with np.load(args.input, allow_pickle=False) as archive:
        source = {key: archive[key] for key in archive.files}
    fps = float(source["fps"].reshape(-1)[0])
    count = len(source["joint_pos"])
    if count < 3 or not math.isclose(fps, 50.0):
        raise ValueError("Expected a K1 motion with at least 3 frames at 50 Hz")
    source_joints, source_bodies = source["joint_names"].tolist(), source["body_names"].tolist()
    for name in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
        if len(source[name]) != count or not np.isfinite(source[name]).all():
            raise ValueError(f"Invalid reference array: {name}")
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=args.device))
    ground = sim_utils.CuboidCfg(
        size=(20.0, 20.0, 0.1), collision_props=sim_utils.CollisionPropertiesCfg(),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
    )
    ground.func("/World/Ground", ground, translation=(0.0, 0.0, -0.05))
    robot = Articulation(K1_CFG.replace(prim_path="/World/K1"))
    sim.reset()
    if robot.is_fixed_base or robot.num_joints != 22 or robot.num_bodies != 23:
        raise RuntimeError("Expected a free-base K1 with 22 joints and 23 rigid bodies")
    if set(source_joints) != set(robot.joint_names) or set(source_bodies) != set(robot.body_names):
        raise ValueError("Source names differ from the loaded K1 articulation")
    joint_order = [source_joints.index(name) for name in robot.joint_names]
    body_order = [source_bodies.index(name) for name in robot.body_names]
    positions = source["joint_pos"][:, joint_order].astype(np.float32)
    expected_pos = source["body_pos_w"][:, body_order].astype(np.float32)
    expected_quat = source["body_quat_w"][:, body_order].astype(np.float32)
    if not np.allclose(np.linalg.norm(expected_quat, axis=-1), 1, atol=1e-5):
        raise ValueError("Source orientations are not normalized wxyz quaternions")
    limits = robot.data.joint_pos_limits[0].cpu().numpy()
    if (positions < limits[:, 0] - 1e-5).any() or (positions > limits[:, 1] + 1e-5).any():
        raise ValueError("Reference joint positions exceed loaded K1 hard limits")
    root_id = robot.body_names.index(K1_ROOT_BODY)
    joint_tensor = torch.as_tensor(positions, device=sim.device)
    root_tensor = torch.as_tensor(np.concatenate((expected_pos[:, root_id], expected_quat[:, root_id]), axis=-1), device=sim.device)
    baked_pos, baked_quat, com_pos = [], [], []
    for frame in range(count):
        root = robot.data.default_root_state.clone()
        root[:, :7] = root_tensor[frame]
        root[:, 7:] = 0
        robot.write_root_state_to_sim(root)
        robot.write_joint_state_to_sim(joint_tensor[frame:frame + 1], torch.zeros_like(joint_tensor[:1]))
        sim.forward()
        robot.update(sim.get_physics_dt())
        baked_pos.append(robot.data.body_pos_w[0].cpu().numpy().copy())
        baked_quat.append(robot.data.body_quat_w[0].cpu().numpy().copy())
        com_pos.append(robot.data.body_com_pos_w[0].cpu().numpy().copy())
        if frame % 200 == 0:
            print(f"[K1] Checking reference frame {frame}/{count}", flush=True)
    baked_pos, baked_quat, com_pos = np.stack(baked_pos), np.stack(baked_quat), np.stack(com_pos)
    position_error = float(np.linalg.norm(baked_pos - expected_pos, axis=-1).max())
    rotation_error = float(np.abs(1 - np.abs((baked_quat * expected_quat).sum(axis=-1))).max())
    if position_error > 3e-5 or rotation_error > 1e-5:
        raise RuntimeError(f"K1 reference and Isaac kinematics disagree: position={position_error}, rotation={rotation_error}")

    sole_heights = {}
    for name, vertices in foot_collision_vertices(K1_URDF_PATH).items():
        index = robot.body_names.index(name)
        w, x, y, z = baked_quat[:, index].T
        local_z_axis = np.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x*x + y*y)), axis=-1)
        sole_heights[name] = (local_z_axis @ vertices.T).min(axis=1) + baked_pos[:, index, 2]
    lowest_sole = float(min(values.min() for values in sole_heights.values()))
    if lowest_sole < -0.01:
        raise RuntimeError(f"Reference foot collider penetrates z=0 by {-lowest_sole:.4f} m")

    # Match Isaac Lab's body_state_w convention: link poses and COM velocities.
    data = {
        "fps": np.array([fps], dtype=np.float32), "joint_pos": positions,
        "joint_vel": np.gradient(positions, 1 / fps, axis=0).astype(np.float32),
        "body_pos_w": baked_pos, "body_quat_w": baked_quat,
        "body_lin_vel_w": np.gradient(com_pos, 1 / fps, axis=0).astype(np.float32),
        "body_ang_vel_w": angular_velocity(baked_quat, fps),
        "joint_names": np.array(robot.joint_names), "body_names": np.array(robot.body_names),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **data)
    temporary.replace(args.output)
    loader = MotionLoader(str(args.output), list(range(robot.num_bodies)), 0, device=str(sim.device))
    if loader.joint_pos.shape != (count, 22) or loader.body_pos_w.shape != (count, 23, 3):
        raise RuntimeError("RoboNaldo MotionLoader returned unexpected tensor shapes")
    print(f"K1_REFERENCE_READY frames={count} fps={fps:g} joints=22 bodies=23 max_fk_error_m={position_error:.8f}", flush=True)

    root = robot.data.default_root_state.clone()
    root[:, :7] = root_tensor[0]
    root[:, 7:10] = torch.as_tensor(data["body_lin_vel_w"][0, root_id], device=sim.device)
    root[:, 10:] = torch.as_tensor(data["body_ang_vel_w"][0, root_id], device=sim.device)
    velocities = torch.as_tensor(data["joint_vel"], device=sim.device)
    robot.write_root_state_to_sim(root)
    robot.write_joint_state_to_sim(joint_tensor[:1], velocities[:1])
    robot.reset()
    sim.forward()
    robot.update(sim.get_physics_dt())
    rollout_count = min(count, args.rollout_frames or count)
    maximum_error, fell_at, completed = 0.0, None, 0
    trajectory = []
    for step in range((rollout_count - 1) * 4):
        frame, substep = divmod(step, 4)
        blend = (substep + 1) / 4
        target = (1 - blend) * joint_tensor[frame:frame + 1] + blend * joint_tensor[frame + 1:frame + 2]
        velocity = (1 - blend) * velocities[frame:frame + 1] + blend * velocities[frame + 1:frame + 2]
        robot.set_joint_position_target(target)
        robot.set_joint_velocity_target(velocity)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(sim.get_physics_dt())
        state = robot.data.root_state_w
        if not (torch.isfinite(state).all() and torch.isfinite(robot.data.joint_pos).all()
                and torch.isfinite(robot.data.applied_torque).all()):
            raise RuntimeError(f"Non-finite free-base physics state at step {step}")
        maximum_error = max(maximum_error, (robot.data.joint_pos - target).abs().max().item())
        trajectory.append(state[0].cpu().numpy().copy())
        completed = step + 1
        q = robot.data.root_quat_w[0]
        up_z = (1 - 2 * (q[1] ** 2 + q[2] ** 2)).item()
        if robot.data.root_pos_w[0, 2].item() < 0.25 or up_z < 0.5:
            fell_at = completed * sim.get_physics_dt()
            break

    excess = np.maximum(np.abs(data["joint_vel"]) - robot.data.joint_vel_limits[0].cpu().numpy(), 0)
    report = {
        "reference_status": "PASS", "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_motion": str(args.input.resolve()), "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "output_motion": str(args.output.resolve()), "usd_path": str(K1_USD_PATH),
        "frames": count, "fps": fps, "joint_names": robot.joint_names, "body_names": robot.body_names,
        "joint_columns_reordered": joint_order, "body_columns_reordered": body_order,
        "all_reference_frames_fk_verified": True, "max_fk_position_error_m": position_error,
        "max_quaternion_dot_error": rotation_error, "minimum_foot_collider_z_m": lowest_sole,
        "max_reference_speed_excess_rad_s": float(excess.max()),
        "velocity_convention": "world-frame COM linear velocity; world angular velocity; wxyz link orientation",
        "robonaldo_motion_loader_verified": True,
        "pd_rollout": {"status": "FELL" if fell_at is not None else "COMPLETED",
                       "gravity_enabled": True, "fixed_base": False, "physics_steps": completed,
                       "seconds": completed * sim.get_physics_dt(), "fall_at_seconds": fell_at,
                       "max_joint_tracking_error_rad": maximum_error, "states_finite": True,
                       "fall_threshold_root_z_m": 0.25, "fall_threshold_up_z": 0.5,
                       "learned_policy_used": False, "root_teleported_after_reset": False},
        "training_started": False,
    }
    report_path = args.output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.output.with_suffix(".pd_rollout.npz"), root_state_w=np.stack(trajectory), dt=sim.get_physics_dt())
    print(f"K1_PD_ROLLOUT status={report['pd_rollout']['status']} seconds={completed * sim.get_physics_dt():.3f} learned_policy=False", flush=True)
    print(f"Report: {report_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    launcher.app.close(skip_cleanup=True)
