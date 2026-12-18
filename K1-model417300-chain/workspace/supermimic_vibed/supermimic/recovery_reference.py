"""Prepare native K1 keyframe guides; generated root paths are kinematic targets."""

import numpy as np
from scipy.spatial.transform import Rotation

from .motion_extension import project_recovery_ground
from .robot_spec import K1


def self_contact_diagnostics(model, states):
    import mujoco
    data = mujoco.MjData(model)
    indices = [model.jnt_qposadr[model.joint(n).id] for n in K1.joint_names]
    maximum, frames, pair = 0., 0, None
    for row in states:
        data.qpos[:3], data.qpos[3:7], data.qpos[indices] = row[:3], row[[6, 3, 4, 5]], row[7:]
        mujoco.mj_forward(model, data)
        contacts = [c for c in data.contact[:data.ncon] if c.dist < 0 and model.geom_bodyid[c.geom1] != model.geom_bodyid[c.geom2]]
        frames += bool(contacts)
        for contact in contacts:
            if -contact.dist > maximum:
                maximum = -float(contact.dist)
                pair = [model.body(int(model.geom_bodyid[g])).name for g in (contact.geom1, contact.geom2)]
    return {'maximum_self_penetration_m': maximum, 'contact_frames': frames, 'worst_pair': pair,
            'accepted_mesh_penetration_tolerance_m': .001}


def native_reference(model, block, hold_seconds=2.5, fps=50):
    poses = np.asarray(block['poses'], dtype=float)
    torso = np.asarray(block['torso'], dtype=float)
    durations = np.asarray(block['time'], dtype=float)
    if poses.shape != (7, 22) or torso.shape != (7, 2) or durations.shape != (7,):
        raise ValueError('Expected seven native K1 poses, torso targets and durations')
    if not all(np.isfinite(v).all() for v in (poses, torso, durations)) or np.any(durations <= 0) or hold_seconds < 2:
        raise ValueError('Invalid native keyframes or insufficient final standing hold')
    limits = np.asarray([model.jnt_range[model.joint(n).id] for n in K1.joint_names])
    clipped = np.clip(poses, limits[:, 0], limits[:, 1])
    correction = float(np.max(np.abs(clipped - poses)))
    if correction > .005:
        raise ValueError('Native keyframe requires substantial joint-limit correction')
    # A first-pose hold and a final local flat-foot stance extend the source guide.
    standing = clipped[-1].copy()
    for side in ('Left', 'Right'):
        for joint, angle in (('Hip_Pitch', -.3), ('Knee_Pitch', .6), ('Ankle_Pitch', -.3), ('Hip_Roll', 0.), ('Ankle_Roll', 0.)):
            standing[K1.joint_names.index(f'{side}_{joint}')] = angle
    keys = np.concatenate((clipped[:1], clipped, standing[None]), axis=0)
    orientations = np.concatenate((torso[:1], torso, np.zeros((1, 2))), axis=0)
    boundaries = np.r_[0., np.cumsum(np.r_[durations, 1.])]
    velocity_limits = np.asarray([m.velocity for m in K1.motors])
    # Quintic interpolation peaks at 1.875 times the average velocity.
    dilation = max(1., float(np.max(1.875 * np.abs(np.diff(keys, axis=0)) / np.diff(boundaries)[:, None] / (.6 * velocity_limits))))
    boundaries *= dilation
    move_frames = int(np.ceil(boundaries[-1] * fps))
    times = np.arange(move_frames + 1) / fps
    segment = np.minimum(np.searchsorted(boundaries, times, side='right') - 1, len(keys) - 2)
    ratio = np.clip((times - boundaries[segment]) / (boundaries[segment + 1] - boundaries[segment]), 0, 1)
    smooth = 10 * ratio**3 - 15 * ratio**4 + 6 * ratio**5
    q = keys[segment] + smooth[:, None] * (keys[segment + 1] - keys[segment])
    angles = orientations[segment] + smooth[:, None] * (orientations[segment + 1] - orientations[segment])
    q[-1], angles[-1] = standing, 0.
    q = np.concatenate((q, np.repeat(q[-1:], int(np.ceil(hold_seconds * fps)), axis=0)))
    angles = np.concatenate((angles, np.zeros((len(q) - len(angles), 2))))
    clearance = None
    if torso[0, 1] > 0:
        # Local collision-model adaptation while the legs are deeply folded.
        x = np.clip((-(q[:, 10] + q[:, 16]) / 2 - .5) / 1.2, 0, 1)
        weight = x * x * (3 - 2 * x)
        q[:, 3] += .3 * weight; q[:, 7] -= .3 * weight
        q[:, 2] -= .3 * weight; q[:, 6] -= .3 * weight
        q[:, 11] += .3 * weight; q[:, 17] -= .3 * weight
        clearance = {'shoulder_roll_rad': .3, 'shoulder_pitch_rad': -.3, 'hip_roll_rad': .3,
                     'profile': 'smoothstep((mean_hip_flexion-.5)/1.2), clamped to [0,1]'}
    if np.any(q < limits[:, 0] - 1e-8) or np.any(q > limits[:, 1] + 1e-8):
        raise ValueError('Local clearance adaptation exceeds joint limits')
    if np.max(np.abs(np.diff(q, axis=0)) * fps / velocity_limits) > .601:
        raise ValueError('Adapted guide exceeds the 60% velocity envelope')
    raw = np.zeros((len(q), 29))
    raw[:, 3:7] = Rotation.from_euler('xyz', np.c_[angles, np.zeros(len(angles))]).as_quat()
    raw[:, 7:] = q
    raw, ground = project_recovery_ground(model, raw, K1.joint_names)
    contacts = self_contact_diagnostics(model, raw)
    if contacts['maximum_self_penetration_m'] > .001:
        raise ValueError('Native guide contains substantial self penetration')
    return raw, {'movement_end_frame': move_frames, 'hold_seconds': hold_seconds,
                 'standing_root_height': float(raw[-1, 2]), 'time_dilation': dilation,
                 'max_joint_limit_correction_rad': correction, 'source_keyframes': 7,
                 'local_clearance_adaptation': clearance, 'self_contact_check': contacts,
                 'local_settle_transition_seconds': dilation,
                 'root_trajectory': 'kinematic_ground_projection_not_measured_rollout', **ground}
