"""Translate recorded PhysX states to MotionLab's explicit joint/frame schema."""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def pack_recording(rollout, reference, output, clip, joint_names, failed, reward):
    source_names = list(rollout["joint_names"])
    reference_names = list(reference["joint_names"])
    policy_order = [source_names.index(n) for n in joint_names]
    ref_order = [reference_names.index(n) for n in joint_names]
    root = list(rollout["body_names"]).index("Trunk")
    ref_root = list(reference["body_names"]).index("Trunk")
    f = np.asarray(rollout["reference_frame"], dtype=np.int64)
    if f.ndim != 1 or np.any(f < 0) or np.any(f >= len(reference["joint_pos"])):
        raise ValueError("Recorded reference frames are outside the selected motion")
    if not np.isclose(float(np.asarray(reference["fps"]).reshape(-1)[0]), 50):
        raise ValueError("MotionLab expects 50 Hz recordings")
    ref_quat = reference["body_quat_w"][:, ref_root]
    fields = dict(robot=np.array("k1"), joint_names=np.array(joint_names), names=np.array([clip]),
                  f=f[:, None], failed=np.array([failed]), per_clip_return=np.array([reward]),
                  q=rollout["joint_pos"][:, None, policy_order],
                  qd=rollout["joint_vel"][:, None, policy_order],
                  root_p=rollout["body_pos_w"][:, None, root],
                  root_quat=rollout["body_quat_w"][:, None, root],
                  alive=np.ones((len(f), 1), dtype=bool),
                  ref_root_p=reference["body_pos_w"][:, ref_root],
                  ref_root_R=Rotation.from_quat(ref_quat[:, [1, 2, 3, 0]]).as_matrix(),
                  ref_q=reference["joint_pos"][:, ref_order],
                  ref_qd=reference["joint_vel"][:, ref_order],
                  body_names=rollout["body_names"], body_pos_w=rollout["body_pos_w"],
                  body_quat_w=rollout["body_quat_w"], backend=np.array("Isaac Lab / PhysX"))
    for key in ("body_lin_vel_w", "body_ang_vel_w", "contact_forces_w", "contact_body_names"):
        if key in rollout:
            fields[key] = rollout[key]
    for key in ("ball_pose", "ball_velocity", "ball_foot_peak_force", "scene_json"):
        if key in rollout:
            fields[key] = rollout[key]
    for key in ("applied_torque", "joint_pos_target"):
        if key in rollout:
            fields[key] = rollout[key][:, None, policy_order]
    if failed and len(f):
        fields["alive"][-1] = False
    for key, value in fields.items():
        if value.dtype.kind in "fc" and not np.isfinite(value).all():
            raise ValueError(f"Non-finite recorded state: {key}")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        np.savez_compressed(stream, **fields)

