"""Relax K1 arms during sustained quiet standing, preserving active motion.

This operates on reference data, never on saved policy execution recordings.
Root pose, head and all leg joints remain byte-for-byte unchanged in memory.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .robot_spec import K1

ARM_NEUTRAL = {
    'ALeft_Shoulder_Pitch': 0., 'Left_Shoulder_Roll': -1.35,
    'Left_Elbow_Pitch': 0., 'Left_Elbow_Yaw': 0.,
    'ARight_Shoulder_Pitch': 0., 'Right_Shoulder_Roll': 1.35,
    'Right_Elbow_Pitch': 0., 'Right_Elbow_Yaw': 0.,
}


def smoothstep(value):
    value = np.clip(value, 0, 1)
    return value**3 * (10 - 15 * value + 6 * value**2)


def standing_weights(mask, fps=50, minimum_seconds=.4, transition_seconds=.45):
    """C2 blends entirely inside standing intervals; moving frames stay exact."""
    mask = np.asarray(mask, dtype=bool)
    weights = np.zeros(len(mask), dtype=float)
    edges = np.diff(np.r_[False, mask, False].astype(int))
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        length = end - start
        if length < round(minimum_seconds * fps):
            continue
        ramp = min(transition_seconds * fps, max((length - 1) / 3, 1))
        indices = np.arange(length)
        enter = np.ones(length) if start == 0 else smoothstep(indices / ramp)
        leave = np.ones(length) if end == len(mask) else smoothstep((length - 1 - indices) / ramp)
        weights[start:end] = np.minimum(enter, leave)
    return weights


class StandingArmCorrector:
    def __init__(self, model_path=K1.mjcf_path, joint_names=K1.joint_names):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.names = list(joint_names)
        self.addresses = np.array([self.model.jnt_qposadr[self.model.joint(name).id] for name in self.names])
        self.arm_columns = np.array([self.names.index(name) for name in ARM_NEUTRAL])
        self.leg_columns = np.array([i for i, name in enumerate(self.names) if any(part in name for part in ('Hip_', 'Knee_', 'Ankle_'))])
        self.target = np.array(list(ARM_NEUTRAL.values()))
        self.feet = [self.model.body(name).id for name in ('left_foot_link', 'right_foot_link')]
        self.foot_points = [self._foot_vertices(body) for body in self.feet]

    def _foot_vertices(self, body):
        points = []
        for gid in np.flatnonzero(self.model.geom_bodyid == body):
            if not (self.model.geom_contype[gid] or self.model.geom_conaffinity[gid]):
                continue
            kind = self.model.geom_type[gid]
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * self.model.geom_size[gid]
            elif kind == mujoco.mjtGeom.mjGEOM_MESH:
                mid = self.model.geom_dataid[gid]
                start, count = self.model.mesh_vertadr[mid], self.model.mesh_vertnum[mid]
                v = self.model.mesh_vert[start:start + count]
            else:
                continue
            r = Rotation.from_quat(self.model.geom_quat[gid][[1, 2, 3, 0]]).as_matrix()
            points.append(v @ r.T + self.model.geom_pos[gid])
        if not points:
            raise ValueError('K1 foot collision geometry is missing')
        return np.concatenate(points)

    def detect(self, states, fps):
        q = states[:, 7:]
        data = mujoco.MjData(self.model)
        soles, positions = [], []
        for frame in states:
            data.qpos[:3] = frame[:3]
            data.qpos[3:7] = frame[[6, 3, 4, 5]] / np.linalg.norm(frame[3:7])
            data.qpos[self.addresses] = frame[7:]
            mujoco.mj_kinematics(self.model, data)
            positions.append(data.xpos[self.feet].copy())
            soles.append([(v @ data.xmat[b].reshape(3, 3)[2] + data.xpos[b, 2]).min()
                          for b, v in zip(self.feet, self.foot_points)])
        soles = np.array(soles)
        foot_speed = np.linalg.norm(np.gradient(np.array(positions), 1 / fps, axis=0), axis=-1).max(axis=1)
        root_speed = np.linalg.norm(np.gradient(states[:, :2], 1 / fps, axis=0), axis=-1)
        velocity = np.gradient(q, 1 / fps, axis=0)
        leg_speed = np.sqrt(np.mean(velocity[:, self.leg_columns]**2, axis=1))
        arm_speed = np.sqrt(np.mean(velocity[:, self.arm_columns]**2, axis=1))
        upright = Rotation.from_quat(states[:, 3:7]).as_matrix()[:, 2, 2]
        knees = q[:, [self.names.index('Left_Knee_Pitch'), self.names.index('Right_Knee_Pitch')]]
        mask = ((upright > .90) & (states[:, 2] > .42) & (root_speed < .30)
                & (foot_speed < .25) & (leg_speed < 1.5) & (arm_speed < 1.5)
                & (np.abs(soles).max(axis=1) < .06) & (np.ptp(soles, axis=1) < .035)
                & (np.abs(knees).max(axis=1) < 1.2))
        return mask, {'upright_cos': upright, 'foot_speed_m_s': foot_speed,
                      'leg_speed_rms_rad_s': leg_speed, 'sole_heights_m': soles}

    def correct(self, states, fps=50):
        states = np.array(states, dtype=np.float64, copy=True)
        if states.shape[1] != 29 or len(states) < 3 or not np.isfinite(states).all():
            raise ValueError('Expected finite K1 root + xyzw + 22-joint reference data')
        mask, measurements = self.detect(states, fps)
        weights = standing_weights(mask, fps)
        corrected = states.copy()
        columns = self.arm_columns + 7
        corrected[:, columns] = (1 - weights[:, None]) * states[:, columns] + weights[:, None] * self.target
        joint_ids = [self.model.joint(n).id for n in self.names]
        lo, hi = self.model.jnt_range[joint_ids].T
        if np.max(np.maximum(lo - corrected[:, 7:], corrected[:, 7:] - hi)) > 2e-4:
            raise ValueError('Corrected reference exceeds K1 hard joint limits')
        speed = np.abs(np.diff(corrected[:, columns], axis=0)) * fps
        limit = np.array([K1.motors[self.names.index(n)].velocity for n in ARM_NEUTRAL])
        if np.any(speed > limit + 1e-3):
            raise ValueError('Standing blend exceeds an arm velocity limit')
        untouched = [i for i in range(29) if i not in columns]
        assert np.array_equal(states[:, untouched], corrected[:, untouched])
        assert np.array_equal(states[weights == 0], corrected[weights == 0])
        report = {'version': 'natural_standing_arms_v1', 'quiet_standing_frames': int(mask.sum()),
                  'corrected_frames': int((weights > 0).sum()), 'full_rest_frames': int((weights > .999).sum()),
                  'max_arm_change_rad': float(np.abs(corrected[:, columns] - states[:, columns]).max()),
                  'max_arm_speed_rad_s': float(speed.max()), 'root_head_legs_unchanged': True,
                  'moving_frames_unchanged': True, 'neutral_joints_rad': ARM_NEUTRAL,
                  'standing_minimum_seconds': .4, 'transition_seconds': .45}
        return corrected, weights, report
