"""Small, zero-phase reference filtering with explicit kinematic safeguards.

This processes reference poses only. It does not run simulation or training.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, minimum_filter1d
from scipy.spatial.transform import Rotation

from .robot_spec import K1
from .standing_arms import StandingArmCorrector, smoothstep


def roughness(values, fps):
    return {name: float(np.sqrt(np.mean(np.diff(values, n=order, axis=0)**2)) * fps**order)
            for name, order in [('acceleration_rms', 2), ('jerk_rms', 3)]}


def improving_delta(original, delta):
    """Choose a constant gain per coordinate that improves both derivative norms.

    A time-varying amplitude clamp would create fresh velocity discontinuities.
    Coordinates that are already smooth can therefore remain unchanged.
    """
    gains = np.ones(original.shape[1])
    for order in (2, 3):
        before = np.diff(original, n=order, axis=0)
        change = np.diff(delta, n=order, axis=0)
        dot = np.sum(before * change, axis=0)
        norm = np.sum(change**2, axis=0)
        optimum = np.divide(-dot, norm, out=np.zeros_like(dot), where=norm > 1e-28)
        gains = np.minimum(gains, np.clip(optimum, 0, 1))
    return delta * gains


def quaternion_series(quaternions):
    result = np.asarray(quaternions, dtype=float).copy()
    norms = np.linalg.norm(result, axis=1, keepdims=True)
    if np.any(norms < 1e-8):
        raise ValueError('Zero root quaternion')
    result /= norms
    flips = np.r_[1., np.where(np.sum(result[1:] * result[:-1], axis=1) < 0, -1., 1.)]
    return result * np.cumprod(flips)[:, None]


def angular_roughness(quaternions):
    rotations = Rotation.from_quat(quaternions)
    velocity = (rotations[1:] * rotations[:-1].inv()).as_rotvec()
    return np.array([np.sum(np.diff(velocity, n=n, axis=0)**2) for n in (1, 2)])


def filter_poses(states, weights, fps=50., sigma_seconds=.02):
    """Filter all coordinates, fixing endpoints and fully relaxed standing arms."""
    states = np.array(states, dtype=float, copy=True)
    if states.ndim != 2 or states.shape[1] != 29 or len(states) < 7 or not np.isfinite(states).all():
        raise ValueError('Expected at least 7 finite K1 poses')
    if len(weights) != len(states) or fps <= 0 or sigma_seconds <= 0:
        raise ValueError('Invalid smoothing time axis or standing weights')
    sigma = sigma_seconds * fps
    radius = max(1, int(np.ceil(3 * sigma)))
    distance = np.minimum(np.arange(len(states)), np.arange(len(states))[::-1])
    taper = smoothstep((distance - 1) / max(1, min(radius * 2, (len(states) - 3) / 2)))
    columns = np.r_[0:3, 7:29]
    values = states[:, columns]
    delta = (gaussian_filter1d(values, sigma=sigma, axis=0, radius=radius, mode='nearest') - values) * taper[:, None]
    # Stay close to the reference: <= 5 mm root, 0.08 rad upper body, 0.04 rad legs.
    caps = np.r_[np.full(3, .005), np.full(10, .08), np.full(12, .04)]
    gains = np.minimum(1, caps / np.maximum(np.max(np.abs(delta), axis=0), 1e-30))
    delta *= gains
    arms = np.array([K1.joint_names.index(name) for name in (
        'ALeft_Shoulder_Pitch', 'Left_Shoulder_Roll', 'Left_Elbow_Pitch', 'Left_Elbow_Yaw',
        'ARight_Shoulder_Pitch', 'Right_Shoulder_Roll', 'Right_Elbow_Pitch', 'Right_Elbow_Yaw')])
    relaxed = np.asarray(weights) >= 1 - 1e-12
    if relaxed.any():
        # Feather outside a locked plateau, so pinning the rest pose adds no sharp seam.
        freedom = smoothstep(distance_transform_edt(~relaxed) / (radius + 1))
        delta[:, arms + 3] *= freedom[:, None]
    delta = improving_delta(values, delta)
    delta[np.abs(delta) < 1e-14] = 0
    result = states.copy()
    result[:, columns] += delta
    quats = quaternion_series(states[:, 3:7])
    filtered = quaternion_series(gaussian_filter1d(quats, sigma=sigma, axis=0, radius=radius, mode='nearest'))
    rotations = Rotation.from_quat(quats)
    turns = (Rotation.from_quat(filtered) * rotations.inv()).as_rotvec() * taper[:, None]
    turns *= min(1., .015 / max(float(np.linalg.norm(turns, axis=1).max()), 1e-30))
    baseline = angular_roughness(quats)
    # Rotations live on SO(3); reject changes that increase angular roughness.
    result[:, 3:7] = quats
    for gain in (1., .5, .25, .125):
        candidate = (Rotation.from_rotvec(turns * gain) * rotations).as_quat()
        if np.all(angular_roughness(candidate) <= baseline + 1e-20):
            result[:, 3:7] = quaternion_series(candidate)
            break
    return result


class GeometryGuard:
    """Compare each pose with its input on a single compiled K1 model."""
    def __init__(self, label, path):
        self.label = label
        self.corrector = StandingArmCorrector(model_path=path)
        self.model = self.corrector.model
        self.data = mujoco.MjData(self.model)

    def measure(self, states):
        feet, rotations, soles, contacts = [], [], [], []
        for row in states:
            self.data.qpos[:3] = row[:3]
            self.data.qpos[3:7] = row[[6, 3, 4, 5]]
            self.data.qpos[self.corrector.addresses] = row[7:]
            mujoco.mj_forward(self.model, self.data)
            feet.append(self.data.xpos[self.corrector.feet].copy())
            rotations.append(self.data.xmat[self.corrector.feet].reshape(2, 3, 3).copy())
            soles.append([(v @ self.data.xmat[b].reshape(3, 3)[2] + self.data.xpos[b, 2]).min()
                          for b, v in zip(self.corrector.feet, self.corrector.foot_points)])
            pairs = {}
            for contact in self.data.contact[:self.data.ncon]:
                if contact.dist < 0:
                    pair = tuple(sorted(int(self.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)))
                    pairs[pair] = max(pairs.get(pair, 0.), -float(contact.dist))
            contacts.append(pairs)
        return {'feet': np.array(feet), 'rotations': np.array(rotations), 'soles': np.array(soles), 'contacts': contacts}

    def compare(self, original, candidate, states, fps):
        speed = np.linalg.norm(np.gradient(original['feet'], 1 / fps, axis=0), axis=-1)
        upright = Rotation.from_quat(states[:, 3:7]).as_matrix()[:, 2, 2]
        stance = ((original['soles'] > -.02) & (original['soles'] < .035) & (speed < .45)
                  & (states[:, 2, None] > .4) & (upright[:, None] > .6))
        displacement = np.linalg.norm(candidate['feet'] - original['feet'], axis=-1)
        relative = candidate['rotations'] @ original['rotations'].transpose(0, 1, 3, 2)
        angles = Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude().reshape(-1, 2)
        penetration = np.array([max((depth - before.get(pair, 0.) for pair, depth in after.items()), default=0.)
                                for before, after in zip(original['contacts'], candidate['contacts'])])
        height_change = np.abs(candidate['soles'] - original['soles'])
        failures = ((displacement > .01).any(axis=1)
                    | ((displacement > .003) & stance).any(axis=1)
                    | ((height_change > .0015) & stance).any(axis=1)
                    | ((angles > .01) & stance).any(axis=1) | (penetration > .0005))
        report = {'model': self.label, 'checked_frames': len(states),
                  'max_foot_displacement_m': float(displacement.max()),
                  'max_stance_foot_displacement_m': float(displacement[stance].max(initial=0)),
                  'max_stance_sole_height_change_m': float(height_change[stance].max(initial=0)),
                  'max_stance_foot_rotation_rad': float(angles[stance].max(initial=0)),
                  'max_added_self_penetration_m': float(penetration.max(initial=0.)),
                  'violating_frames': np.flatnonzero(failures).tolist()}
        report['passed'] = not failures.any()
        return report


class MotionSmoother:
    def __init__(self, model_paths):
        self.guards = [GeometryGuard(label, path) for label, path in model_paths]

    def smooth(self, states, weights, fps=50.):
        original = np.array(states, dtype=float, copy=True)
        original[:, 3:7] = quaternion_series(original[:, 3:7])
        filtered = filter_poses(original, weights, fps)
        baselines = [guard.measure(original) for guard in self.guards]
        turns = (Rotation.from_quat(filtered[:, 3:7]) * Rotation.from_quat(original[:, 3:7]).inv()).as_rotvec()
        columns = np.r_[0:3, 7:29]
        motor_limits = np.array([motor.velocity for motor in K1.motors])
        profile = np.ones(len(original))
        root_rotations = Rotation.from_quat(original[:, 3:7])
        angular_baseline = angular_roughness(original[:, 3:7])
        for attempt in range(24):
            candidate = original.copy()
            delta = improving_delta(original[:, columns], (filtered[:, columns] - original[:, columns]) * profile[:, None])
            candidate[:, columns] += delta
            for gain in (1., .5, .25, .125, 0.):
                quats = (Rotation.from_rotvec(turns * profile[:, None] * gain) * root_rotations).as_quat()
                if np.all(angular_roughness(quats) <= angular_baseline + 1e-20):
                    candidate[:, 3:7] = quaternion_series(quats)
                    break
            reports = [guard.compare(baseline, guard.measure(candidate), original, fps)
                       for guard, baseline in zip(self.guards, baselines)]
            speed = np.abs(np.diff(candidate[:, 7:], axis=0)) * fps
            if all(report['passed'] for report in reports) and np.all(speed <= motor_limits + 1e-4):
                break
            # Reduce smoothing only around constrained poses. Erode before the
            # symmetric Gaussian blend so the gain changes smoothly across time.
            failures = np.zeros(len(original), dtype=bool)
            for report in reports:
                failures[report['violating_frames']] = True
            bad_speed = np.flatnonzero(np.any(speed > motor_limits + 1e-4, axis=1))
            failures[bad_speed] = True
            failures[bad_speed + 1] = True
            envelope = np.where(failures, .5, 1.)
            envelope = minimum_filter1d(envelope, size=13, mode='nearest')
            envelope = gaussian_filter1d(envelope, sigma=1.5, radius=6, mode='nearest')
            profile *= envelope
        else:
            raise ValueError('Could not find a smooth trajectory satisfying K1 geometry and velocity bounds')
        before, after = roughness(original[:, 7:], fps), roughness(candidate[:, 7:], fps)
        if any(after[key] > before[key] * (1 + 1e-10) + 1e-8 for key in before):
            raise ValueError('Smoothing increased joint derivative roughness')
        limits = self.guards[0].model.jnt_range[[self.guards[0].model.joint(n).id for n in K1.joint_names]]
        if np.max(np.maximum(limits[:, 0] - candidate[:, 7:], candidate[:, 7:] - limits[:, 1])) > 2e-4:
            raise ValueError('Smoothing exceeded joint limits')
        arms = self.guards[0].corrector.arm_columns + 7
        relaxed = np.asarray(weights) >= 1 - 1e-12
        np.testing.assert_array_equal(candidate[relaxed][:, arms], original[relaxed][:, arms])
        np.testing.assert_array_equal(candidate[[0, 1, -2, -1]][:, columns], original[[0, 1, -2, -1]][:, columns])
        if (Rotation.from_quat(candidate[[0, -1], 3:7]) * root_rotations[[0, -1]].inv()).magnitude().max() > 1e-10:
            raise ValueError('Smoothing moved an endpoint orientation')
        report = {'version': 'natural_standing_smoothed_v2', 'method': 'symmetric_gaussian_guarded',
                  'sigma_seconds': .02, 'radius_seconds': .06, 'strength': float(np.median(profile)),
                  'strength_min': float(profile.min()), 'strength_max': float(profile.max()),
                  'geometry_adaptation_iterations': attempt,
                  'frames': len(states), 'fps': fps, 'duration_preserved': True,
                  'endpoint_poses_preserved': True, 'standing_arm_plateaus_preserved': True,
                  'joint_roughness_before': before, 'joint_roughness_after': after,
                  'max_joint_change_rad': float(np.abs(candidate[:, 7:] - original[:, 7:]).max()),
                  'max_root_translation_change_m': float(np.linalg.norm(candidate[:, :3] - original[:, :3], axis=1).max()),
                  'max_root_rotation_change_rad': float((Rotation.from_quat(candidate[:, 3:7]) * Rotation.from_quat(original[:, 3:7]).inv()).magnitude().max()),
                  'max_motor_velocity_ratio': float((speed / motor_limits).max()), 'geometry': reports}
        return candidate, report
