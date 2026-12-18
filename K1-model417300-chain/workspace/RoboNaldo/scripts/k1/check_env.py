"""Check a K1 curriculum stage with finite observations, rewards and resets."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

from motion_defaults import DEFAULT_MOTION

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/whole_body_tracking"))
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--yaml", default="k1_right_kick/tracking_params.yaml")
parser.add_argument("--task", default="Tracking-Body-Frame-Flat-K1-v0")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=12)
parser.add_argument("--motion_file", type=Path, default=DEFAULT_MOTION)
parser.add_argument("--report", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
os.environ["WBT_TASK_PARAMS_YAML"] = args.yaml
launcher = AppLauncher(args)


def main():
    import gymnasium as gym
    import torch
    import whole_body_tracking.tasks  # noqa: F401
    from isaaclab_tasks.utils import load_cfg_from_registry
    from whole_body_tracking.tasks.runtime import apply_task_runtime_config

    cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
    apply_task_runtime_config(cfg, args.yaml)
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.commands.motion.motion_file = str(args.motion_file.resolve())
    env = gym.make(args.task, cfg=cfg).unwrapped
    obs, _ = env.reset()
    command = env.command_manager.get_term("motion")
    ball_present = "soccer" in env.scene.rigid_objects
    sensor_present = "ball_contact_forces" in env.scene.sensors
    if ball_present != cfg.commands.motion.ball_enabled or sensor_present != ball_present:
        raise AssertionError("Ball and contact sensor presence do not match the training stage")
    ball_prim_present = env.sim.stage.GetPrimAtPath("/World/envs/env_0/soccer").IsValid()
    if ball_prim_present != ball_present:
        raise AssertionError("The USD scene still contains an unexpected ball prim")
    ball_observations_zero = None
    if not ball_present:
        from whole_body_tracking.tasks.tracking import mdp
        ball_observations_zero = bool(
            torch.count_nonzero(mdp.soccer_robot_relative_pos_b_strided_hist(env)) == 0
            and torch.count_nonzero(mdp.target_robot_relative_pos_b(env, "motion")) == 0)
        if not ball_observations_zero or command.soccer is not None:
            raise AssertionError("Ball-free tracking exposes nonzero ball/goal observations")
    tracking_reward_checks = None
    if "motion_leg_joint_pos" in env.reward_manager.active_terms:
        from types import SimpleNamespace
        term = env.reward_manager.get_term_cfg("motion_leg_joint_pos")
        reference = torch.zeros((1, 22), device=env.device)
        actual = reference.clone()
        command = SimpleNamespace(joint_pos=reference, robot_joint_pos=actual)
        mock_env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: command))
        exact = float(term.func(mock_env, **term.params)[0])
        selected = term.params["asset_cfg"].joint_ids
        unselected = next(i for i in range(22) if i not in selected)
        actual[0, unselected] = 1.0
        upper_body_only = float(term.func(mock_env, **term.params)[0])
        actual.zero_()
        actual[0, selected[0]] = 1.0
        leg_error = float(term.func(mock_env, **term.params)[0])
        if not (exact == upper_body_only == 1.0 and 0.0 < leg_error < exact):
            raise AssertionError("Leg tracking reward did not isolate the selected joints")
        tracking_reward_checks = {"exact_reference": exact, "unselected_joint_error": upper_body_only,
            "one_leg_joint_error_rad": 1.0, "leg_error_reward": leg_error,
            "selected_joint_names": [env.scene["robot"].joint_names[i] for i in selected]}
    if "joint_target_rate_l2" in env.reward_manager.active_terms:
        from types import SimpleNamespace
        term = env.reward_manager.get_term_cfg("joint_target_rate_l2")
        scale = torch.as_tensor(env.action_manager.get_term("joint_pos")._scale, device=env.device)
        if scale.ndim == 2:
            scale = scale[:1]
        else:
            scale = scale.unsqueeze(0)
        delta = torch.zeros_like(scale)
        action_manager = SimpleNamespace(action=delta, prev_action=torch.zeros_like(delta),
            get_term=lambda _: SimpleNamespace(_scale=scale))
        mock_env = SimpleNamespace(action_manager=action_manager)
        names = env.scene["robot"].joint_names
        shoulder = names.index("ALeft_Shoulder_Pitch")
        knee = names.index("Right_Knee_Pitch")
        delta[0, shoulder] = 0.1 / scale[0, shoulder]
        shoulder_cost = float(term.func(mock_env)[0])
        delta.zero_()
        delta[0, knee] = 0.1 / scale[0, knee]
        knee_cost = float(term.func(mock_env)[0])
        if abs(shoulder_cost - knee_cost) > 1e-6 or abs(knee_cost - 0.01) > 1e-6:
            raise AssertionError("Same physical angle change must have equal regularization cost")
        tracking_reward_checks = tracking_reward_checks or {}
        tracking_reward_checks["position_target_rate_checks"] = {
            "angle_delta_rad": 0.1, "shoulder_cost": shoulder_cost, "knee_cost": knee_cost}
    expected_actions = 22 if "K1" in args.task else 29
    if env.action_manager.total_action_dim != expected_actions:
        raise RuntimeError("Unexpected action dimension")
    action = torch.zeros((args.num_envs, expected_actions), device=env.device)
    reward = None
    for step in range(args.steps):
        obs, reward, _, _, _ = env.step(action)
        if not torch.isfinite(reward).all() or not all(torch.isfinite(value).all() for value in obs.values()):
            raise RuntimeError(f"Non-finite observations or rewards at step {step}")
    contact_reward_checks = {}
    contact_sensor = env.scene.sensors["contact_forces"]
    command = env.command_manager.get_term("motion")
    for name in ("feet_air_time", "feet_contact_time"):
        term = env.reward_manager.get_term_cfg(name)
        sensor_cfg = term.params["sensor_cfg"]
        selected = [contact_sensor.body_names[i] for i in sensor_cfg.body_ids]
        expected = term.params["body_names"]
        if len(selected) != 2 or set(selected) != set(expected):
            raise AssertionError(f"{name} includes nonfoot bodies: {selected}")
        contact_reward_checks[name] = {"selected_bodies": selected, "body_ids": sensor_cfg.body_ids}
    air_time_shapes = {",".join(names): list(state["air_time_buf"].shape)
                       for names, state in command._feet_air_time_state.items()}
    if not air_time_shapes or any(shape != [args.num_envs, 2] for shape in air_time_shapes.values()):
        raise AssertionError(f"Foot-air-time buffers must contain exactly two feet: {air_time_shapes}")
    contact_reward_checks["air_time_buffer_shapes"] = air_time_shapes
    obs, _ = env.reset()
    report = {"status": "PASS", "task": args.task, "yaml": args.yaml, "num_envs": args.num_envs,
              "motion_file": str(args.motion_file.resolve()),
              "actions": expected_actions, "observation_shapes": {key: list(value.shape) for key, value in obs.items()},
              "steps": args.steps, "reset_verified": True, "observations_and_rewards_finite": True,
              "reward_mean": reward.mean().item(), "main_foot_name": cfg.commands.motion.main_foot_name,
              "tracked_body_names": cfg.commands.motion.body_names}
    report.update(ball_enabled=cfg.commands.motion.ball_enabled, ball_rigid_object_present=ball_present,
                  ball_contact_sensor_present=sensor_present, ball_usd_prim_present=ball_prim_present,
                  ball_and_goal_observations_zero=ball_observations_zero)
    report["contact_reward_checks"] = contact_reward_checks
    if tracking_reward_checks:
        report["tracking_reward_checks"] = tracking_reward_checks
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    env.close()
    print("K1_ENV_OK " + json.dumps(report), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    launcher.app.close(skip_cleanup=True)
