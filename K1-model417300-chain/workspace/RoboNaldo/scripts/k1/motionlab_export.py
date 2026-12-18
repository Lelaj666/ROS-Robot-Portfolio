"""Export real policy states, rotating the +Y training field to MotionLab +X."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

WORKSPACE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKSPACE / "supermimic_vibed"))
sys.path.insert(0, str(WORKSPACE / "IFI_BOOSTER_MIMIC/scripts"))
from supermimic.robot_spec import K1
from supermimic.football import FootballConfig
from motionlab_recording import pack_recording

TURN = Rotation.from_euler("z", -90, degrees=True)


def rotate_vectors(value):
    return TURN.apply(value.reshape(-1, 3)).reshape(value.shape)


def rotate_quaternions(value):
    shape = value.shape
    xyzw = value.reshape(-1, 4)[:, [1, 2, 3, 0]]
    return (TURN * Rotation.from_quat(xyzw)).as_quat()[:, [3, 0, 1, 2]].reshape(shape)


class PolicyRecording:
    def __init__(self, env, command, motion):
        self.env, self.command = env, command
        with np.load(motion, allow_pickle=False) as source:
            self.reference = {key: source[key].copy() for key in source.files}
        self.rows = []
        self.reward = 0.
        self.target = rotate_vectors((command.target_pos[0] - env.scene.env_origins[0]).cpu().numpy())

    def capture(self):
        robot = self.command.robot
        row = {key: getattr(robot.data, key)[0].cpu().numpy().copy() for key in (
            "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")}
        row["body_pos_w"] -= self.env.scene.env_origins[0].cpu().numpy()
        row["reference_frame"] = int(self.command.time_steps[0])
        row["ball"] = self.env.scene["soccer"].data.root_state_w[0].cpu().numpy().copy()
        row["ball"][:3] -= self.env.scene.env_origins[0].cpu().numpy()
        self.rows.append(row)

    def save(self, output, trial, report):
        rollout = {key: np.stack([row[key] for row in self.rows]) for key in self.rows[0]}
        rollout.update(joint_names=np.array(self.command.robot.joint_names),
                       body_names=np.array(self.command.robot.body_names))
        for states in (rollout, self.reference):
            for key in ("body_pos_w", "body_lin_vel_w", "body_ang_vel_w"):
                if key in states:
                    states[key] = rotate_vectors(states[key])
            states["body_quat_w"] = rotate_quaternions(states["body_quat_w"])
        ball = rollout.pop("ball")
        ball[:, :3] = rotate_vectors(ball[:, :3])
        ball[:, 3:7] = rotate_quaternions(ball[:, 3:7])
        ball[:, 7:10] = rotate_vectors(ball[:, 7:10])
        ball[:, 10:13] = rotate_vectors(ball[:, 10:13])
        rollout["ball_pose"] = ball[:, [0, 1, 2, 4, 5, 6, 3]][:, None]
        rollout["ball_velocity"] = ball[:, 7:13][:, None]
        goal = self.env.cfg.rewards.ball_loft.params
        scene = FootballConfig(length=2 * float(self.target[0]), width=9,
            goal_width=float(goal["goal_width"]), goal_height=float(goal["goal_height"]),
            ball_radius=float(self.env.cfg.scene.soccer.spawn.radius),
            ball_mass=float(self.env.cfg.scene.soccer.spawn.mass_props.mass),
            ball_x=float(ball[0, 0]), ball_y=float(ball[0, 1])).to_dict()
        scene["goal_centers"] = [[float(self.target[0]), -float(goal["goal_center_x"]), 0]]
        rollout["scene_json"] = np.array(json.dumps(scene))
        failed = not trial["completed_remaining_motion"]
        pack_recording(rollout, self.reference, output, "k1_right_kick", list(K1.joint_names), failed, self.reward)
        report.update(backend="Isaac Lab / PhysX", recording_frames=len(self.rows),
            coordinate_transform="Rigid -90 degree world Z rotation; +Y to +X; joints unchanged",
            scene=scene, recorded_trial=trial)
        Path(output).with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
