"""Motion-coupled K1 arm references, with stationary/support poses protected.

The added swing is a reference edit, not a passive-dynamics simulation or policy.
It follows the actual hip and torso trajectory rather than an independent clock.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.spatial.transform import Rotation

from .motion_smoothing import GeometryGuard, roughness
from .robot_spec import K1
from .standing_arms import ARM_NEUTRAL, smoothstep, standing_weights

ARM_COLUMNS = np.array([7 + K1.joint_names.index(name) for name in ARM_NEUTRAL])
NON_ARM_COLUMNS = np.array([i for i in range(29) if i not in ARM_COLUMNS])
NEUTRAL = np.array(list(ARM_NEUTRAL.values()))


def lowpass(values, fps, seconds=.06):
    sigma = max(.5, fps * seconds)
    return gaussian_filter1d(values, sigma=sigma, axis=0, radius=int(np.ceil(sigma * 3)), mode='nearest')


def movement_measurements(states, raw_arms, geometry, fps):
    qd = np.gradient(states[:, 7:], 1 / fps, axis=0)
    legs = [i for i, name in enumerate(K1.joint_names) if any(part in name for part in ('Hip_', 'Knee_', 'Ankle_'))]
    leg_speed = np.sqrt(np.mean(qd[:, legs]**2, axis=1))
    root_speed = np.linalg.norm(np.gradient(states[:, :2], 1 / fps, axis=0), axis=1)
    foot_speed = np.linalg.norm(np.gradient(geometry['feet'], 1 / fps, axis=0), axis=-1).max(axis=1)
    rotations = Rotation.from_quat(states[:, 3:7])
    angular = (rotations[1:] * rotations[:-1].inv()).as_rotvec() * fps
    angular = np.r_[angular[:1], angular]
    arm_speed = np.sqrt(np.mean(np.gradient(raw_arms, 1 / fps, axis=0)**2, axis=1))
    upright = rotations.as_matrix()[:, 2, 2]
    soles = geometry['soles']
    knees = states[:, [7 + K1.joint_names.index(name) for name in ('Left_Knee_Pitch', 'Right_Knee_Pitch')]]
    quiet = ((upright > .92) & (states[:, 2] > .42) & (root_speed < .04)
             & (foot_speed < .075) & (leg_speed < .28) & (arm_speed < .35)
             & (np.linalg.norm(angular, axis=1) < .18)
             & (np.abs(soles).max(axis=1) < .05) & (np.ptp(soles, axis=1) < .03)
             & (np.abs(knees).max(axis=1) < 1.2))
    weights = standing_weights(quiet, fps, minimum_seconds=.5, transition_seconds=.5)
    energy = np.maximum.reduce([root_speed / .08, foot_speed / .12, leg_speed / .35,
                                np.linalg.norm(angular, axis=1) / .3])
    activity = lowpass(smoothstep((energy - .15) / .9), fps)
    return weights, {'leg_speed': leg_speed, 'root_speed': root_speed, 'foot_speed': foot_speed,
                     'angular': angular, 'upright': upright, 'activity': activity, 'quiet': quiet}


def swing_target(states, source_states, weights, measurements, locomotion, fps):
    """Keep source arm detail and supply contralateral, lower-body-driven swing."""
    raw = lowpass(source_states[:, ARM_COLUMNS], fps, .06)
    active = (measurements['activity'] > .3) & (weights < .01)
    if active.sum() < 5:
        active = np.ones(len(states), dtype=bool)
    center = np.median(raw[active], axis=0)
    hips = states[:, [7 + K1.joint_names.index(name) for name in ('Left_Hip_Pitch', 'Right_Hip_Pitch')]]
    difference = lowpass(hips[:, 0] - hips[:, 1], fps)
    difference -= np.median(difference[active])
    # Same-side arm opposes the leg; the opposite arm comes forward with that leg.
    left_drive = -.55 * np.tanh(difference / .6) + .035 * np.tanh(lowpass(measurements['angular'][:, 2], fps))
    drives = [left_drive, -left_drive]
    activity = measurements['activity']
    matrices = Rotation.from_quat(states[:, 3:7]).as_matrix()
    roll = lowpass(np.arctan2(matrices[:, 2, 1], matrices[:, 2, 2]), fps)
    pitch = lowpass(np.arctan2(-matrices[:, 2, 0], np.hypot(matrices[:, 2, 1], matrices[:, 2, 2])), fps)
    target = np.empty_like(raw)
    spans = []
    time = np.arange(len(states)) / fps
    for arm, side in enumerate((-1., 1.)):
        start = arm * 4
        residual = raw[:, start:start + 4] - center[start:start + 4]
        source_range = float(np.ptp(raw[active, start]))
        spans.append(source_range)
        source_gain = .25 if locomotion else .25 + .5 * float(smoothstep((source_range - .12) / .45))
        drive_gain = .8 if locomotion else 1. - .7 * float(smoothstep((source_range - .12) / .45))
        drive = drives[arm]
        delayed = np.interp(time - .06, time, drive)
        target[:, start] = .9 * np.tanh((-.25 * pitch + source_gain * residual[:, 0] + drive_gain * drive) / .9)
        # Keep clearance from the pelvis, with small lateral balance movements.
        target[:, start + 1] = side * (1.28 - .045 * activity) + .2 * np.tanh((.3 * residual[:, 1] - .2 * roll) / .2)
        target[:, start + 2] = .5 * np.tanh((.45 * residual[:, 2] + .14 * delayed) / .5)
        flexion = .13 + .16 * activity + .08 * delayed + .12 * np.tanh(side * residual[:, 3])
        target[:, start + 3] = side * np.clip(flexion, .04, .55)
    # Leave floor support/large torso excursions to the original trajectory.
    upright_gate = lowpass(smoothstep((measurements['upright'] - .70) / .22)
                           * smoothstep((states[:, 2] - .30) / .15), fps)
    # Arm endpoints follow the motion too. Keeping the old IK seed at the first
    # two frames would retain large, unrelated arm velocity spikes in T1 clips.
    desired = states[:, ARM_COLUMNS] + upright_gate[:, None] * (target - states[:, ARM_COLUMNS])
    desired = (1 - weights[:, None]) * desired + weights[:, None] * NEUTRAL
    return desired, {'source_shoulder_pitch_range_rad': spans, 'locomotion': bool(locomotion)}


class NaturalArmSwing:
    def __init__(self, model_paths):
        self.guards = [GeometryGuard(label, path) for label, path in model_paths]

    def process(self, states, source_states, category, old_weights, fps=50.):
        original = np.asarray(states, dtype=float)
        source_states = np.asarray(source_states, dtype=float)
        if original.shape != source_states.shape or original.shape[1] != 29 or not np.isfinite(original).all() or not np.isfinite(source_states).all():
            raise ValueError('Expected aligned, finite K1 source and smooth reference poses')
        support = '跌倒恢复' in category
        base_report = {'version': 'natural_arm_swing_v3', 'method': 'source_and_motion_coupled_reference',
                       'support_motion_preserved': support, 'root_head_legs_unchanged': True,
                       'duration_preserved': True, 'frames': len(original), 'fps': fps,
                       'training_started': False, 'dynamic_validation': 'not_performed'}
        if support:
            return original.copy(), np.asarray(old_weights), {**base_report, 'changed_frames': 0,
                'geometry': [], 'shoulder_pitch_range_rad': np.ptp(original[:, ARM_COLUMNS[[0, 4]]], axis=0).tolist()}
        baselines = [guard.measure(original) for guard in self.guards]
        weights, measurements = movement_measurements(original, source_states[:, ARM_COLUMNS], baselines[0], fps)
        desired, source_report = swing_target(original, source_states, weights, measurements, '移动 /' in category, fps)
        profile = np.ones(len(original))
        motor_limits = np.array([K1.motors[column - 7].velocity for column in ARM_COLUMNS])
        joint_ids = [self.guards[0].model.joint(K1.joint_names[column - 7]).id for column in ARM_COLUMNS]
        limits = self.guards[0].model.jnt_range[joint_ids]
        if np.max(np.maximum(limits[:, 0] - desired, desired - limits[:, 1])) > 2e-4:
            raise ValueError('Natural swing target exceeds a joint limit')
        for attempt in range(24):
            candidate = original.copy()
            candidate[:, ARM_COLUMNS] += profile[:, None] * (desired - original[:, ARM_COLUMNS])
            reports = [guard.compare(before, guard.measure(candidate), original, fps)
                       for guard, before in zip(self.guards, baselines)]
            speed = np.abs(np.diff(candidate[:, ARM_COLUMNS], axis=0)) * fps
            if all(report['passed'] for report in reports) and np.all(speed <= motor_limits + 1e-4):
                break
            failures = np.zeros(len(original), dtype=bool)
            for report in reports:
                failures[report['violating_frames']] = True
            bad = np.flatnonzero(np.any(speed > motor_limits + 1e-4, axis=1))
            failures[bad] = True
            failures[bad + 1] = True
            envelope = gaussian_filter1d(minimum_filter1d(np.where(failures, .5, 1.), size=21, mode='nearest'),
                                         sigma=2.5, radius=10, mode='nearest')
            profile *= envelope
        else:
            raise ValueError('Natural arm swing did not pass geometry/velocity checks')
        np.testing.assert_array_equal(candidate[:, NON_ARM_COLUMNS], original[:, NON_ARM_COLUMNS])
        active = (weights < .01) & (measurements['activity'] > .3)
        if active.sum() < 2:
            active = np.ones(len(original), dtype=bool)
        locked_motion_before = ((np.asarray(old_weights) > .999) & (measurements['leg_speed'] >= .28))
        shoulder = candidate[active][:, ARM_COLUMNS[[0, 4]]]
        report = {**base_report, **source_report, 'geometry': reports,
            'changed_frames': int(np.any(np.abs(candidate[:, ARM_COLUMNS] - original[:, ARM_COLUMNS]) > 1e-8, axis=1).sum()),
            'quiet_standing_frames': int(measurements['quiet'].sum()),
            'old_standing_frames_with_leg_motion': int(locked_motion_before.sum()),
            'full_rest_frames': int((weights > .999).sum()),
            'shoulder_pitch_range_rad': np.ptp(shoulder, axis=0).tolist(),
            'shoulder_pitch_std_rad': np.std(shoulder, axis=0).tolist(),
            'max_arm_speed_rad_s': float(speed.max()), 'max_motor_velocity_ratio': float((speed / motor_limits).max()),
            'geometry_adaptation_iterations': attempt, 'minimum_swing_gain': float(profile.min()),
            'median_swing_gain': float(np.median(profile)),
            'arm_roughness': roughness(candidate[:, ARM_COLUMNS], fps)}
        return candidate, weights, report
