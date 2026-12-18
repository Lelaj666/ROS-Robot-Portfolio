"""K1 equivalents of the G1 tracking and body-frame soccer environments."""

from dataclasses import fields, is_dataclass
import os
import xml.etree.ElementTree as ET

from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg

from whole_body_tracking.robots.k1 import K1_ACTION_SCALE, K1_CFG, K1_URDF_PATH
from whole_body_tracking.tasks.tracking import mdp
from whole_body_tracking.tasks.tracking.tracking_env_cfg import MySceneCfg, RewardsCfg, TrackingEnvCfg, TrackingWorldPosEnvCfg

K1_TRACKED_BODY_NAMES = [
    "Trunk", "Left_Hip_Roll", "Left_Shank", "left_foot_link",
    "Right_Hip_Roll", "Right_Shank", "right_foot_link", "Head_2",
    "Left_Arm_2", "Left_Arm_3", "left_hand_link", "Right_Arm_2", "Right_Arm_3", "right_hand_link",
]
_NAMES = {
    "torso_link": "Trunk", "pelvis": "Trunk",
    "left_ankle_roll_link": "left_foot_link", "right_ankle_roll_link": "right_foot_link",
    "left_wrist_yaw_link": "left_hand_link", "right_wrist_yaw_link": "right_hand_link",
    "left_shoulder_pitch_joint": "ALeft_Shoulder_Pitch", "right_shoulder_pitch_joint": "ARight_Shoulder_Pitch",
}


def _remap(value):
    if isinstance(value, str):
        for old, new in _NAMES.items():
            value = value.replace(old, new)
        return value
    if isinstance(value, dict):
        return {_remap(key): _remap(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_remap(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            setattr(value, field.name, _remap(getattr(value, field.name)))
    return value


def _apply_k1_robot_settings(cfg):
    # The supplied kick is 612 frames at 50 Hz; leave room for a complete pass.
    cfg.episode_length_s = max(cfg.episode_length_s, 15.0)
    if getattr(getattr(cfg.scene.robot, "spawn", None), "usd_path", None) != K1_CFG.spawn.usd_path:
        cfg.scene.robot = K1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        cfg.actions.joint_pos.scale = K1_ACTION_SCALE
        cfg.actions.joint_pos.clip = {
            joint.get("name"): (float(joint.find("limit").get("lower")), float(joint.find("limit").get("upper")))
            for joint in ET.parse(K1_URDF_PATH).getroot().findall("joint") if joint.get("type") != "fixed"
        }
    cfg.commands.motion.anchor_body_name = "Trunk"
    cfg.commands.motion.body_names = list(K1_TRACKED_BODY_NAMES)
    main_foot = _remap(cfg.commands.motion.main_foot_name)
    cfg.commands.motion.main_foot_name = main_foot
    cfg.commands.motion.ball_enabled = cfg.training_stage != "tracking" or cfg.tracking_ball_enabled
    if cfg.commands.motion.ball_enabled:
        # A config can be reapplied from tracking to a later task stage.
        defaults = MySceneCfg()
        if cfg.scene.soccer is None:
            cfg.scene.soccer = defaults.soccer
        if cfg.scene.ball_contact_forces is None:
            cfg.scene.ball_contact_forces = defaults.ball_contact_forces
        cfg.scene.ball_contact_forces.filter_prim_paths_expr = [f"{{ENV_REGEX_NS}}/Robot/{main_foot}"]
    else:
        cfg.scene.soccer = None
        cfg.scene.ball_contact_forces = None
    default_observations = type(cfg.observations)()
    for group_name in ("policy", "critic"):
        group = getattr(cfg.observations, group_name)
        defaults = getattr(default_observations, group_name)
        for name, term in vars(group).items():
            if term is not None and name.startswith(("soccer_robot_", "target_robot_")):
                term.noise = getattr(defaults, name).noise if cfg.commands.motion.ball_enabled else None
    for group in (cfg.rewards, cfg.terminations, cfg.events):
        for term in vars(group).values():
            if term is not None and hasattr(term, "params"):
                term.params = _remap(term.params)
    cfg.rewards.penalize_weak_foot_contact.params["weak_foot_name"] = (
        "left_foot_link" if main_foot == "right_foot_link" else "right_foot_link"
    )
    cfg.rewards.arm_default_pose.params["arm_joint_names"] = [".*_Shoulder_.*", ".*_Elbow_.*"]
    # The flat tracking stage learns balance without external velocity pushes.
    if cfg.training_stage == "tracking":
        cfg.events.push_robot = None


@configclass
class K1RewardsCfg(RewardsCfg):
    measured_contact_direction = RewTerm(func=mdp.MeasuredContactDirectionReward, weight=0.0,
        params={"command_name": "motion", "window_s": .16, "min_speed": .5, "target_speed": 6.})
    # Power-adaptation terms are opt-in; historical paper experiments stay unchanged.
    strike_power = RewTerm(func=mdp.StrikePowerReward, weight=0.0,
        params={"command_name": "motion", "target_speed": 6.0, "window_s": .16,
                "first_frame": None, "last_frame": None})
    main_foot_speed_to_ball = RewTerm(func=mdp.main_foot_speed_to_ball, weight=0.0,
        params={"command_name": "motion", "target_speed": 3.0, "max_distance": .4,
                "first_frame": 220, "last_frame": 290})
    # Opt-in paper rewards. Existing policies/presets retain zero weights.
    predicted_error_ball_to_target = RewTerm(
        func=mdp.predicted_error_ball_to_target, weight=0.0,
        params={"command_name": "motion", "std": 0.5, "ball_radius": 0.115, "gravity": 9.81})
    paper_error_ball_to_target = RewTerm(
        func=mdp.paper_error_ball_to_target, weight=0.0,
        params={"command_name": "motion", "std": 0.25, "success_threshold": 0.5})
    paper_ball_velocity = RewTerm(
        func=mdp.paper_ball_velocity, weight=0.0, params={"command_name": "motion", "std": 1.0})
    paper_contact_orientation = RewTerm(
        func=mdp.paper_contact_orientation, weight=0.0, params={"command_name": "motion"})
    paper_alive = RewTerm(func=mdp.paper_alive, weight=0.0, params={"command_name": "motion"})
    # Opt-in: old tracking/static-ball presets keep exactly their previous reward terms.
    ball_loft = RewTerm(func=mdp.BallLoftReward, weight=0.0,
                       params={"command_name": "motion", "ball_radius": 0.115,
                               "target_clearance": 0.15,
                               "target_progress_weight": 0.0,
                               "launch_speed_weight": 0.0,
                               "launch_speed_target": 6.0,
                               "goal_width": 0.0, "goal_height": 0.0,
                               "goal_min_clearance": 0.10, "goal_score_weight": 0.0,
                               "goal_range_weight": 0.0,
                               "goal_center_x": None,
                               "target_distance_scale": 3.0,
                               "aim_precision_weight": 0.0,
                               "aim_precision_std_deg": 6.0})
    # Disabled in existing presets; enabled explicitly by tracking_legs_params.yaml.
    joint_target_rate_l2 = RewTerm(func=mdp.joint_position_target_rate_l2, weight=0.0)
    arm_raw_action_l2 = RewTerm(func=mdp.arm_raw_action_l2, weight=0.0)
    # Follow the time-varying counterbalance swing instead of fixing the arms
    # at a standing pose. Opt-in so existing checkpoints keep their rewards.
    motion_arm_joint_pos = RewTerm(
        func=mdp.motion_joint_position_error_exp,
        weight=0.0,
        params={"command_name": "motion", "std": 0.65,
                "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_Shoulder_.*", ".*_Elbow_.*"])},
    )
    motion_leg_joint_pos = RewTerm(
        func=mdp.motion_joint_position_error_exp,
        weight=0.0,
        params={"command_name": "motion", "std": 0.35,
                "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_Hip_Pitch", ".*_Knee_Pitch"])},
    )
    motion_feet_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=0.0,
        params={"command_name": "motion", "std": 0.1, "error_threshold": 0.0,
                "body_names": ["left_foot_link", "right_foot_link"]},
    )


@configclass
class K1FlatEnvCfg(TrackingEnvCfg):
    task_params_path: str | None = os.environ.get("WBT_TASK_PARAMS_YAML") or "k1_right_kick/tracking_params.yaml"
    tracking_ball_enabled: bool = False
    local_terrain_material: bool = True
    rewards: K1RewardsCfg = K1RewardsCfg()

    def configure_robot(self):
        _apply_k1_robot_settings(self)


@configclass
class K1FlatBodyFrameEnvCfg(TrackingWorldPosEnvCfg):
    task_params_path: str | None = os.environ.get("WBT_TASK_PARAMS_YAML") or "k1_right_kick/tracking_params.yaml"
    tracking_ball_enabled: bool = False
    local_terrain_material: bool = True
    rewards: K1RewardsCfg = K1RewardsCfg()

    def configure_robot(self):
        _apply_k1_robot_settings(self)
