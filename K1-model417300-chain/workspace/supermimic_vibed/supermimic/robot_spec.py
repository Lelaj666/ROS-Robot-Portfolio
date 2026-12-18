"""Simulator-independent robot definitions. Select one robot per process with SUPERMIMIC_ROBOT."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re


@dataclass(frozen=True)
class Motor:
    effort: float
    velocity: float
    armature: float
    frequency: float = 10.0
    damping_ratio: float = 2.0

    @property
    def stiffness(self) -> float:
        return self.armature * (2 * math.pi * self.frequency) ** 2

    @property
    def damping(self) -> float:
        return 2 * self.damping_ratio * self.armature * (2 * math.pi * self.frequency)


@dataclass(frozen=True)
class RobotSpec:
    name: str
    label: str
    joint_names: tuple[str, ...]
    tracked_bodies: tuple[str, ...]
    root_body: str
    com_body: str
    height: float
    urdf_name: str
    mjcf_name: str
    default_q: tuple[float, ...]
    motors: tuple[Motor, ...]

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @property
    def data_dir(self) -> Path:
        return Path(__file__).resolve().parents[1] / "data"

    @property
    def description_dir(self) -> Path:
        return self.data_dir / f"{self.name}_description"

    @property
    def mjcf_path(self) -> Path:
        return self.description_dir / self.mjcf_name

    @property
    def usd_dir(self) -> Path:
        return self.data_dir / f"{self.name}_usd"

    @property
    def usd_path(self) -> Path:
        stem = Path(self.mjcf_name).stem
        return self.usd_dir / stem / f"{stem}.usda"

    @property
    def motion_dir(self) -> Path:
        return self.data_dir / ("lafan1_g1" if self.name == "g1" else "k1_motions")


G1_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
_G1_MOTORS = {
    "hip_pitch": Motor(88, 32, 0.010177520), "hip_roll": Motor(139, 20, 0.025101925),
    "hip_yaw": Motor(88, 32, 0.010177520), "knee": Motor(139, 20, 0.025101925),
    "ankle_pitch": Motor(50, 37, 2 * 0.003609725), "ankle_roll": Motor(50, 37, 2 * 0.003609725),
    "waist_yaw": Motor(88, 32, 0.010177520),
    "waist_roll": Motor(50, 37, 2 * 0.003609725), "waist_pitch": Motor(50, 37, 2 * 0.003609725),
    "shoulder_pitch": Motor(25, 37, 0.003609725), "shoulder_roll": Motor(25, 37, 0.003609725),
    "shoulder_yaw": Motor(25, 37, 0.003609725), "elbow": Motor(25, 37, 0.003609725),
    "wrist_roll": Motor(25, 37, 0.003609725),
    "wrist_pitch": Motor(5, 22, 0.00425), "wrist_yaw": Motor(5, 22, 0.00425),
}
_G1_DEFAULTS = {"hip_pitch": -0.312, "knee": 0.669, "ankle_pitch": -0.363, "elbow": 0.6, "shoulder_pitch": 0.2}


def _g1_key(name: str) -> str:
    return name.replace("left_", "").replace("right_", "").replace("_joint", "")


G1 = RobotSpec(
    name="g1", label="Unitree G1", joint_names=G1_JOINT_NAMES,
    tracked_bodies=(
        "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
        "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
        "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
        "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
    ),
    root_body="pelvis", com_body="torso_link", height=0.76,
    urdf_name="g1_29dof_rev_1_0.urdf", mjcf_name="g1_29dof.xml",
    default_q=tuple(
        (0.2 if n.startswith("left_") else -0.2) if _g1_key(n) == "shoulder_roll"
        else _G1_DEFAULTS.get(_g1_key(n), 0.0) for n in G1_JOINT_NAMES
    ),
    motors=tuple(_G1_MOTORS[_g1_key(n)] for n in G1_JOINT_NAMES),
)

K1_JOINT_NAMES = (
    "AAHead_yaw", "Head_pitch",
    "ALeft_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw",
    "ARight_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw",
    "Left_Hip_Pitch", "Left_Hip_Roll", "Left_Hip_Yaw", "Left_Knee_Pitch", "Left_Ankle_Pitch", "Left_Ankle_Roll",
    "Right_Hip_Pitch", "Right_Hip_Roll", "Right_Hip_Yaw", "Right_Knee_Pitch", "Right_Ankle_Pitch", "Right_Ankle_Roll",
)
# From the existing IFI_BOOSTER_MIMIC booster.py / actuator.py configurations.
# This is an implicit PD approximation, without transport delay or a torque-speed curve.
_K1_LEG_MOTORS = {
    "Hip_Pitch": Motor(68, 14.66, 0.0478125, 4.0, 1.5),
    "Hip_Roll": Motor(76, 12.57, 0.0339552, 4.0, 1.5),
    "Hip_Yaw": Motor(38.3, 17.59, 0.0282528, 4.0, 1.5),
    "Knee_Pitch": Motor(112, 12.57, 0.095625, 4.0, 1.0),
    "Ankle_Pitch": Motor(38.3, 17.59, 2 * 0.0282528, 4.0, 1.5),
    "Ankle_Roll": Motor(38.3, 17.59, 2 * 0.0282528, 4.0, 1.5),
}


def _k1_motor(name: str) -> Motor:
    if "Head" in name:
        return Motor(6, 7.85, 0.001)
    key = name.replace("Left_", "").replace("Right_", "")
    return _K1_LEG_MOTORS.get(key, Motor(14, 33.51, 0.001))


K1 = RobotSpec(
    name="k1", label="Booster K1", joint_names=K1_JOINT_NAMES,
    tracked_bodies=(
        "Trunk", "Head_2", "Left_Hip_Roll", "Left_Shank", "left_foot_link",
        "Right_Hip_Roll", "Right_Shank", "right_foot_link",
        "Left_Arm_2", "Left_Arm_3", "left_hand_link", "Right_Arm_2", "Right_Arm_3", "right_hand_link",
    ),
    root_body="Trunk", com_body="Trunk", height=0.57,
    urdf_name="K1_22dof.urdf", mjcf_name="k1_22dof.xml",
    default_q=tuple(-1.3 if n == "Left_Shoulder_Roll" else 1.3 if n == "Right_Shoulder_Roll" else 0.0
                    for n in K1_JOINT_NAMES),
    motors=tuple(_k1_motor(n) for n in K1_JOINT_NAMES),
)

ROBOTS = {"g1": G1, "k1": K1}


def get_robot(name: str | None = None) -> RobotSpec:
    name = name or os.environ.get("SUPERMIMIC_ROBOT", "g1")
    if name not in ROBOTS:
        raise ValueError(f"Unknown robot {name!r}; choose from {tuple(ROBOTS)}")
    return ROBOTS[name]


ROBOT = get_robot()


def joint_selector(name: str) -> str:
    """USD importers suffix joints that share a prim name with a body."""
    return re.escape(name) + r"(?:_\d+)?"


def canonical_joint_name(name: str) -> str:
    if name in ROBOT.joint_names:
        return name
    prefix, separator, suffix = name.rpartition("_")
    return prefix if separator and suffix.isdigit() and prefix in ROBOT.joint_names else name


NUM_J = ROBOT.num_joints
STATE_DIM = 13 + 2 * NUM_J
OBS_DIM = 3 * NUM_J + 12
XI_DIM = NUM_J + 4
INV_DIM = 13 + 2 * NUM_J
GOAL_FRAME_DIM = 15 + 2 * NUM_J
CRITIC_EXTRA = NUM_J + 3 * len(ROBOT.tracked_bodies) + 9 + XI_DIM
