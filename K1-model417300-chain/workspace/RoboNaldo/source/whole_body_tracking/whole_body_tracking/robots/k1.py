"""Free-base K1 baseline for reference validation and subsequent RL adaptation.

Equivalent inertias and gain frequencies follow the K1 motor assignments in
BoosterRobotics/booster_train (assets/robots/booster.py and actuator.py).
This baseline uses Isaac Lab implicit PD, capped by the local URDF effort and
velocity limits. It does not implement the vendor's delay or torque-speed model.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from whole_body_tracking.assets import ASSET_DIR

K1_ASSET_DIR = ASSET_DIR / "booster_k1"
K1_URDF_PATH = K1_ASSET_DIR / "K1_22dof.urdf"
K1_USD_PATH = K1_ASSET_DIR / "usd/K1_22dof.usd"
K1_ROOT_BODY = "Trunk"
K1_FOOT_BODIES = ("left_foot_link", "right_foot_link")

# armature [kg m^2], natural frequency [Hz], damping ratio
_MOTOR_GAINS = {
    "Hip_Pitch": (0.0478125, 4.0, 1.5),
    "Hip_Roll": (0.0339552, 4.0, 1.5),
    "Hip_Yaw": (0.0282528, 4.0, 1.5),
    "Knee_Pitch": (0.095625, 4.0, 1.0),
    "Ankle_Pitch": (2.0 * 0.0282528, 4.0, 1.5),
    "Ankle_Roll": (2.0 * 0.0282528, 4.0, 1.5),
}
K1_JOINT_NAMES = ("AAHead_yaw", "Head_pitch") + tuple(
    name for side in ("Left", "Right") for name in
    (f"A{side}_Shoulder_Pitch", f"{side}_Shoulder_Roll", f"{side}_Elbow_Pitch", f"{side}_Elbow_Yaw")
) + tuple(f"{side}_{part}" for side in ("Left", "Right") for part in
          ("Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Knee_Pitch", "Ankle_Pitch", "Ankle_Roll"))
# Conservative caps from K1_22dof.urdf, independent of asset availability on import.
_URDF_CAPS = {"Hip_Pitch": (30.0, 7.1), "Hip_Roll": (35.0, 12.9), "Hip_Yaw": (20.0, 18.1),
              "Knee_Pitch": (40.0, 12.5), "Ankle_Pitch": (20.0, 18.1), "Ankle_Roll": (20.0, 18.1)}
_stiffness, _damping, _armature, _effort, _velocity = {}, {}, {}, {}, {}
for _name in K1_JOINT_NAMES:
    _motor = next((values for suffix, values in _MOTOR_GAINS.items() if _name.endswith(suffix)), None)
    if _motor is None:
        if not ("Head" in _name or "Shoulder" in _name or "Elbow" in _name):
            raise ValueError(f"Unknown K1 motor assignment: {_name}")
        _motor = (0.001, 10.0, 2.0)
    _inertia, _frequency, _ratio = _motor
    _omega = 2.0 * math.pi * _frequency
    _armature[_name] = _inertia
    _stiffness[_name] = _inertia * _omega**2
    _damping[_name] = 2.0 * _ratio * _inertia * _omega
    _effort[_name], _velocity[_name] = next(
        (caps for suffix, caps in _URDF_CAPS.items() if _name.endswith(suffix)),
        (6.0 if "Head" in _name else 14.0, 18.0),
    )

K1_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(K1_USD_PATH),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, linear_damping=0.0, angular_damping=0.0,
            max_linear_velocity=100.0, max_angular_velocity=100.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            fix_root_link=False, enabled_self_collisions=False,
            solver_position_iteration_count=8, solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.57),
        joint_pos={
            "Left_Shoulder_Roll": -1.3, "Right_Shoulder_Roll": 1.3,
            "Left_Elbow_Yaw": -0.5, "Right_Elbow_Yaw": 0.5,
            ".*_Hip_Pitch": -0.2, ".*_Knee_Pitch": 0.4, ".*_Ankle_Pitch": -0.2,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=1.0,
    actuators={
        "k1": ImplicitActuatorCfg(
            joint_names_expr=[".*"], stiffness=_stiffness, damping=_damping,
            armature=_armature, effort_limit_sim=_effort, velocity_limit_sim=_velocity,
        ),
    },
)

K1_ACTION_SCALE = {name: 0.25 * _effort[name] / _stiffness[name] for name in K1_JOINT_NAMES}
