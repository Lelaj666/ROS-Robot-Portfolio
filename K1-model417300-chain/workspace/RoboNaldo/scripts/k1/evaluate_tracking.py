"""Evaluate actual K1 policy tracking from fixed reference frames, without pose replay."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback
from types import MethodType

from motion_defaults import DEFAULT_MOTION

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/whole_body_tracking"))
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--motion", type=Path, default=DEFAULT_MOTION)
parser.add_argument("--yaml", default="k1_right_kick/tracking_params.yaml")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=650)
parser.add_argument("--start_frames", default="0", help="Comma-separated frames assigned cyclically to environments")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--with_dr", action="store_true", help="Retain training domain and reset randomization")
parser.add_argument("--video", type=Path, help="Record the actual policy in env 0, including resets")
parser.add_argument("--diagnostics", action="store_true", help="Capture pre-reset joint commands, motion and actuator torque")
parser.add_argument("--ball_trace", action="store_true", help="Save pre-reset ball/target trajectories in local world axes")
parser.add_argument("--continue_after_goal", action="store_true", help="Check the full remaining motion even after a goal")
parser.add_argument("--record", type=Path, help="Export env 0 actual policy and ball states for MotionLab")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.steps < 1 or args.num_envs < 1 or not args.checkpoint.is_file():
    parser.error("Use positive steps/environments and an existing checkpoint")
start_frames = [int(value) for value in args.start_frames.split(",")]
if not start_frames or min(start_frames) < 0:
    parser.error("Start frames must be nonnegative")
if args.video:
    if args.device != "cuda:0":
        parser.error("Video requires cuda:0 in this Isaac Sim 5.1 environment")
    args.enable_cameras = True
os.environ["WBT_TASK_PARAMS_YAML"] = args.yaml
launcher = AppLauncher(args)


def main():
    import gymnasium as gym
    import numpy as np
    import torch
    import whole_body_tracking.tasks  # noqa: F401
    from isaaclab_tasks.utils import load_cfg_from_registry
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from whole_body_tracking.tasks.runtime import apply_task_runtime_config
    from whole_body_tracking.tasks.tracking.mdp.ball_flight import BallFlightTracker

    task = "Tracking-Body-Frame-Flat-K1-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    apply_task_runtime_config(cfg, args.yaml)
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.sim.device = args.device
    cfg.commands.motion.motion_file = str(args.motion.resolve())
    with np.load(args.motion, allow_pickle=False) as archive:
        total = len(archive["joint_pos"])
        fps = float(archive["fps"].reshape(-1)[0])
    if max(start_frames) >= total:
        raise ValueError(f"Start frame must be smaller than {total}")
    # The inherited ten-second timeout is shorter than the 12.24-second motion.
    cfg.episode_length_s = max(cfg.episode_length_s, (total + 2) / fps)
    cfg.commands.motion.debug_vis = False
    if not args.with_dr:
        for name, term in vars(cfg.events).items():
            if term is not None and (getattr(term, "mode", "") == "interval"
                                     or "randomize" in getattr(getattr(term, "func", None), "__name__", "")):
                setattr(cfg.events, name, None)
        cfg.observations.policy.enable_corruption = False
        cfg.observations.critic.enable_corruption = False
        cfg.commands.motion.pose_range = {key: (0.0, 0.0) for key in cfg.commands.motion.pose_range}
        cfg.commands.motion.velocity_range = {key: (0.0, 0.0) for key in cfg.commands.motion.velocity_range}
        cfg.commands.motion.joint_position_range = (0.0, 0.0)

    cfg.viewer.resolution = (640, 480)
    terminal_diagnostics = {}
    diagnostic_samples = []
    ball_trace = []
    capture_diagnostics = False
    ball_trials = None
    flight_tracker = None
    original_ee = cfg.terminations.ee_body_pos.func

    def record_ee(env, command_name, threshold, body_names=None):
        command = env.command_manager.get_term(command_name)
        selected = body_names or command.cfg.body_names
        ids = [command.cfg.body_names.index(name) for name in selected]
        terminal_diagnostics["ee_names"] = selected
        terminal_diagnostics["ee_height_errors"] = torch.abs(
            command.body_pos_relative_w[:, ids, 2] - command.robot_body_pos_w[:, ids, 2]).clone()
        if capture_diagnostics and ball_trials is not None:
            # Capture before automatic reset clears shot/contact state.
            ball_trials["registered_contact"][alive] |= command.contacted_flag[alive]
            ball_trials["goal_success"][alive] |= command.episode_shot_success_count[alive] > 0
            speed = command.ball_velocity[:, :2].norm(dim=-1)
            ball_trials["peak_speed"][alive] = torch.maximum(ball_trials["peak_speed"][alive], speed[alive])
            position = command.ball_pos - env.scene.env_origins
            displacement = (position[:, :2] - ball_trials["initial_pos"][:, :2]).norm(dim=-1)
            ball_trials["displacement"][alive] = torch.maximum(ball_trials["displacement"][alive], displacement[alive])
            distance = command.ball_to_target_dist_current
            ball_trials["best_goal_distance"][alive] = torch.minimum(
                ball_trials["best_goal_distance"][alive], distance[alive])
            forces = command.ball_contact_forces.data.force_matrix_w
            contact_force = torch.zeros(env.num_envs, device=env.device)
            if forces is not None:
                contact_force = forces.norm(dim=-1).reshape(env.num_envs, -1).amax(dim=-1)
                ball_trials["measured_foot_contact"][alive] |= contact_force[alive] > 1.0
            history = command.ball_contact_forces.data.force_matrix_w_history
            peak = (history.norm(dim=-1).reshape(env.num_envs, -1).amax(dim=-1)
                    if history is not None else contact_force)
            ball_trials["measured_foot_contact_history"][alive] |= peak[alive] > 1.0
            # A separate trial clock preserves first-flight statistics even when
            # the command automatically resamples at the end of the reference.
            flight_tracker.update(position[:, 2], command.ball_velocity, peak > 1.0,
                                  contact_force > 1.0,
                                  torch.full_like(command.real_time_steps, env.common_step_counter), alive,
                                  ball_position=position,
                                  target_position=command.target_pos-env.scene.env_origins,
                                  goal_radius=command.cfg.shot_success_threshold)
            if args.ball_trace:
                ball_trace.append({
                    "active": alive.cpu().numpy().copy(),
                    "frame": command.time_steps.cpu().numpy().copy(),
                    "ball_pos": position.cpu().numpy().copy(),
                    "ball_velocity": command.ball_velocity.cpu().numpy().copy(),
                    "target_pos": (command.target_pos-env.scene.env_origins).cpu().numpy().copy(),
                    "registered_contact": command.contacted_flag.cpu().numpy().copy(),
                    "contact_force_history_peak": peak.cpu().numpy().copy(),
                    "main_foot_pos": (command.robot_body_pos_w[:, command.cfg.body_names.index(
                        command.cfg.main_foot_name)] - env.scene.env_origins).cpu().numpy().copy(),
                    "main_foot_quat": command.robot_body_quat_w[:, command.cfg.body_names.index(
                        command.cfg.main_foot_name)].cpu().numpy().copy(),
                })
        if args.diagnostics and capture_diagnostics:
            robot = command.robot
            term = env.action_manager.get_term("joint_pos")
            diagnostic_samples.append({
                "active": alive.cpu().numpy().copy(),
                "frame": command.time_steps.cpu().numpy().copy(),
                "reference": command.joint_pos.cpu().numpy().copy(),
                "actual": robot.data.joint_pos.cpu().numpy().copy(),
                "target": term.processed_actions.cpu().numpy().copy(),
                "raw_action": term.raw_actions.cpu().numpy().copy(),
                "torque": robot.data.applied_torque.cpu().numpy().copy(),
                "root_z": command.robot_anchor_pos_w[:, 2].cpu().numpy().copy(),
                "reference_root_z": command.anchor_pos_w[:, 2].cpu().numpy().copy(),
                "root_pos": command.robot_anchor_pos_w.cpu().numpy().copy(),
                "reference_root_pos": command.anchor_pos_w.cpu().numpy().copy(),
                "root_quat": command.robot_anchor_quat_w.cpu().numpy().copy(),
                "reference_root_quat": command.anchor_quat_w.cpu().numpy().copy(),
                "root_lin_vel": command.robot_anchor_lin_vel_w.cpu().numpy().copy(),
                "contact_forces": env.scene.sensors["contact_forces"].data.net_forces_w.cpu().numpy().copy(),
            })
        return original_ee(env, command_name, threshold, body_names)

    cfg.terminations.ee_body_pos.func = record_ee
    base = gym.make(task, cfg=cfg, render_mode="rgb_array" if args.video else None).unwrapped
    cmd = base.command_manager.get_term("motion")
    assigned = torch.tensor([start_frames[i % len(start_frames)] for i in range(args.num_envs)],
                            device=base.device, dtype=torch.long)

    def fixed_start(self, env_ids):
        self.time_steps[env_ids] = assigned[env_ids]
        self.real_time_steps[env_ids] = assigned[env_ids]
        self.warmup_time_steps[env_ids] = assigned[env_ids]

    # Evaluation-only: initialize every trial at its requested frame. The normal
    # command reset writes the reference state once; no pose is written per step.
    cmd._adaptive_sampling = MethodType(fixed_start, cmd)
    env = RslRlVecEnvWrapper(base)
    agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args.device
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(str(args.checkpoint.resolve()), load_optimizer=False, map_location=args.device)
    policy = runner.get_inference_policy(device=base.device)
    env.reset()
    cmd.refresh_reference_targets()
    # Reset clears history; refill it from the synchronized initial target.
    base.observation_manager.reset()
    obs = env.get_observations()
    if not torch.all(cmd.time_steps == assigned):
        raise RuntimeError("Fixed-frame initialization failed")
    initial_terms = {name: int(base.termination_manager.get_term_cfg(name).func(
        base, **base.termination_manager.get_term_cfg(name).params).sum())
        for name in base.termination_manager.active_terms if name != "finite_check"}
    if any(initial_terms.values()):
        raise RuntimeError(f"Reference initialization already violates a termination: {initial_terms}")
    dt = base.step_dt
    if abs(dt * fps - 1.0) > 1e-5:
        raise ValueError("Reference frame rate must equal the control frequency")

    writer = None
    if args.video:
        import imageio.v2 as imageio
        from PIL import Image, ImageDraw
        # The viewer render product uses this framing; physics still runs normally.
        origin = base.scene.env_origins[0].cpu().numpy()
        base.sim.set_camera_view(origin + [2.2, -2.0, 1.5], origin + [0.0, 0.55, 0.48])
        for _ in range(8):
            base.sim.render()
            base.render()
        args.video.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(args.video), fps=fps, codec="libx264", quality=7)

    alive = torch.ones(args.num_envs, dtype=torch.bool, device=base.device)
    if cfg.commands.motion.ball_enabled:
        goal_params = cfg.rewards.ball_loft.params
        flight_tracker = BallFlightTracker(args.num_envs, base.device, dt,
                                          ball_radius=cfg.scene.soccer.spawn.radius,
                                          goal_width=goal_params.get("goal_width", 0.0),
                                          goal_center_x=goal_params.get("goal_center_x"),
                                          goal_height=goal_params.get("goal_height", 0.0),
                                          goal_min_clearance=goal_params.get("goal_min_clearance", 0.10))
        ball_trials = {"initial_pos": cmd.ball_pos.clone() - base.scene.env_origins,
                       "initial_vel": cmd.ball_velocity.clone(),
                       "initial_target": cmd.target_pos.clone() - base.scene.env_origins,
                       "registered_contact": torch.zeros_like(alive),
                       "measured_foot_contact": torch.zeros_like(alive),
                       "measured_foot_contact_history": torch.zeros_like(alive),
                       "goal_success": torch.zeros_like(alive),
                       "peak_speed": torch.zeros(args.num_envs, device=base.device),
                       "displacement": torch.zeros(args.num_envs, device=base.device),
                       "best_goal_distance": torch.full((args.num_envs,), float("inf"), device=base.device)}
    lengths = torch.zeros(args.num_envs, dtype=torch.long, device=base.device)
    resets = torch.zeros_like(lengths)
    records = [None] * args.num_envs
    errors = {name: [] for name in ("anchor_position_m", "anchor_rotation_rad", "joint_position_rad")}
    trace = []
    capture_diagnostics = True
    recording = None
    if args.record:
        from motionlab_export import PolicyRecording
        recording = PolicyRecording(base, cmd, args.motion)
    try:
        for step in range(args.steps):
            if recording is not None and bool(alive[0]):
                recording.capture()
            previous = cmd.real_time_steps.clone()
            with torch.inference_mode():
                action = policy(obs)
                if not torch.isfinite(action).all():
                    raise FloatingPointError("Nonfinite policy output")
                obs, reward, done, _ = env.step(action)
            if recording is not None and bool(alive[0]):
                recording.reward += float(reward[0])
            if args.diagnostics:
                # RewardManager retains the just-computed weighted rates after
                # autoreset. Do not call reward functions again: some update state.
                diagnostic_samples[-1]["reward_rates"] = base.reward_manager._step_reward.cpu().numpy().copy()
            done = done.bool()
            if not torch.isfinite(reward).all():
                raise FloatingPointError("Nonfinite reward")
            lengths[alive] += 1
            completed = (previous + 1 >= total) & ~done
            goal_success = ball_trials["goal_success"] if ball_trials is not None else torch.zeros_like(alive)
            finished = alive & (done | completed | (goal_success & (not args.continue_after_goal)))
            for i in finished.nonzero(as_tuple=False).flatten().tolist():
                reasons = [name for name in base.termination_manager.active_terms
                           if base.termination_manager.get_term(name)[i].item()]
                records[i] = {"env_id": i, "start_frame": int(assigned[i]),
                              "steps": int(lengths[i]), "duration_s": float(lengths[i]) * dt,
                              "completed_remaining_motion": bool(completed[i]), "termination_reasons": reasons,
                              "terminal_ee_height_errors_m": dict(zip(terminal_diagnostics["ee_names"],
                                  terminal_diagnostics["ee_height_errors"][i].cpu().tolist()))}
            valid = alive & ~done & ~completed
            if valid.any():
                errors["anchor_position_m"].extend(torch.linalg.vector_norm(
                    cmd.anchor_pos_w[valid] - cmd.robot_anchor_pos_w[valid], dim=-1).cpu().tolist())
                from isaaclab.utils.math import quat_error_magnitude
                errors["anchor_rotation_rad"].extend(quat_error_magnitude(
                    cmd.anchor_quat_w[valid], cmd.robot_anchor_quat_w[valid]).cpu().tolist())
                errors["joint_position_rad"].extend((cmd.joint_pos[valid] - cmd.robot_joint_pos[valid]).square()
                                                     .mean(dim=-1).sqrt().cpu().tolist())
            alive[finished] = False
            resets += done.long()
            trace.append({"step": step + 1, "env0_frame_after_step": int(cmd.time_steps[0]),
                          "env0_reset": bool(done[0]), "env0_root_z": float(cmd.robot_anchor_pos_w[0, 2])})
            if writer:
                rgb = base.render()
                image = Image.fromarray(rgb[:, :, :3])
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, image.width, 24), fill=(20, 25, 30))
                draw.text((8, 6), f"K1 learned policy | frame {int(cmd.time_steps[0])} | resets {int(resets[0])}",
                          fill="white")
                writer.append_data(np.asarray(image))
            if step % 100 == 0:
                print(f"[K1 EVAL] step={step + 1} first_trials_remaining={int(alive.sum())}", flush=True)
    finally:
        if writer:
            writer.close()
    for i in alive.nonzero(as_tuple=False).flatten().tolist():
        records[i] = {"env_id": i, "start_frame": int(assigned[i]), "steps": int(lengths[i]),
                      "duration_s": float(lengths[i]) * dt, "completed_remaining_motion": False,
                      "termination_reasons": ["evaluation_horizon"], "censored": True}
    if ball_trials is not None:
        for i, record in enumerate(records):
            record["ball_metrics"] = {
                "initial_ball_speed_mps": float(ball_trials["initial_vel"][i, :2].norm()),
                "registered_contact": bool(ball_trials["registered_contact"][i]),
                "measured_foot_contact": bool(ball_trials["measured_foot_contact"][i]),
                "measured_foot_contact_history": bool(ball_trials["measured_foot_contact_history"][i]),
                "goal_success": bool(ball_trials["goal_success"][i]),
                "peak_ball_speed_mps": float(ball_trials["peak_speed"][i]),
                "max_ball_displacement_m": float(ball_trials["displacement"][i]),
                "best_goal_distance_m": float(ball_trials["best_goal_distance"][i])}
            record["ball_metrics"].update(flight_tracker.trial_metrics(i))
    grouped = {}
    for frame in sorted(set(start_frames)):
        group = [row for row in records if row["start_frame"] == frame]
        if group:
            grouped[str(frame)] = {"trials": len(group), "completion_rate": float(np.mean(
                [row["completed_remaining_motion"] for row in group])),
                "mean_duration_s": float(np.mean([row["duration_s"] for row in group]))}
            if ball_trials is not None:
                grouped[str(frame)].update({key + "_rate": float(np.mean([
                    row["ball_metrics"][key] for row in group]))
                    for key in ("registered_contact", "measured_foot_contact",
                                "measured_foot_contact_history", "goal_success", "lift_success",
                                "aimed_lift_success", "airborne_goal_success")})
    report = {"checkpoint": str(args.checkpoint.resolve()), "motion": str(args.motion.resolve()),
              "ball_enabled": cfg.commands.motion.ball_enabled,
              "yaml": args.yaml, "seed": args.seed, "domain_randomization": args.with_dr,
              "mode": "learned policy; gravity/free base; fixed-frame reset; no per-step pose writes",
              "num_envs": args.num_envs, "steps": args.steps, "control_dt": dt, "motion_frames": total,
              "by_start_frame": grouped, "first_trials": records,
              "errors_before_first_reset": {name: {"mean": float(np.mean(values)) if values else None,
                  "p95": float(np.percentile(values, 95)) if values else None, "samples": len(values)}
                  for name, values in errors.items()}, "resets": resets.cpu().tolist(), "trace_env0": trace}
    if ball_trials is not None:
        report["ball_task"] = {
            "trials": args.num_envs,
            "registered_contact_rate": float(ball_trials["registered_contact"].float().mean()),
            "measured_foot_contact_rate": float(ball_trials["measured_foot_contact"].float().mean()),
            "measured_foot_contact_history_rate": float(ball_trials["measured_foot_contact_history"].float().mean()),
            "goal_success_rate": float(ball_trials["goal_success"].float().mean()),
            "mean_peak_ball_speed_mps": float(ball_trials["peak_speed"].mean()),
            "lift_success_rate": float(flight_tracker.lift_success.float().mean()),
            "aimed_lift_success_rate": float(flight_tracker.aimed_lift_success.float().mean()),
            "airborne_goal_success_rate": float(flight_tracker.airborne_goal_success.float().mean()),
            "goal_line_success_rate": float(flight_tracker.goal_line_success.float().mean()),
            "mean_peak_ball_bottom_clearance_m": float(flight_tracker.peak_clearance.mean()),
            "mean_peak_launch_upward_speed_mps": float(flight_tracker.peak_launch_vz.mean()),
            "mean_max_consecutive_airborne_s": float(flight_tracker.max_air_steps.float().mean()) * dt,
            "lift_success_definition": ("first flight after measured main-foot contact: ball-bottom clearance "
                                        ">=0.10 m, >=0.06 s consecutive clearance >=0.03 m without current "
                                        "main-foot contact, launch vz>=1.0 m/s and horizontal speed>=0.5 m/s"),
            "airborne_goal_success_definition": ("lift success, launch horizontal angle error <=10 degrees, "
                "and ball-center distance to target below the configured goal radius during that first flight; "
                "uses measured main-foot contact, separate from heuristic registered-shot goal success"),
            "initial_ball_positions_m": ball_trials["initial_pos"].cpu().tolist(),
            "initial_ball_velocities_mps": ball_trials["initial_vel"].cpu().tolist(),
            "initial_target_positions_m": ball_trials["initial_target"].cpu().tolist(),
            "target_pos_range": cmd.cfg.target_pos_range,
            "goal_success_definition": f"registered shot within {cmd.cfg.shot_success_threshold} m of configured target",
            "limits": "Fixed starts, seed and evaluation randomization setting; does not establish general shooting robustness."}
        rate_keys = ("measured_foot_contact_history", "goal_success", "lift_success",
                     "aimed_lift_success", "airborne_goal_success", "goal_line_success")
        moving = [row for row in records if row["ball_metrics"]["initial_ball_speed_mps"] >= 0.05]
        static = [row for row in records if row["ball_metrics"]["initial_ball_speed_mps"] < 0.05]
        report["ball_task"]["by_initial_ball_motion"] = {
            name: {"trials": len(group), **{key + "_rate": float(np.mean(
                [row["ball_metrics"][key] for row in group])) if group else None for key in rate_keys}}
            for name, group in (("moving", moving), ("static", static))}
    if ball_trace:
        path = args.output.with_suffix(".ball_trace.npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{key: np.stack([row[key] for row in ball_trace])
                                    for key in ball_trace[0]})
        report["ball_trace"] = str(path.resolve())
    if args.diagnostics:
        data = {name: np.stack([row[name] for row in diagnostic_samples]) for name in diagnostic_samples[0]}
        data["joint_names"] = np.array(cmd.robot.joint_names)
        data["contact_body_names"] = np.array(base.scene.sensors["contact_forces"].body_names)
        data["reward_names"] = np.array(base.reward_manager.active_terms)
        data["reward_weights"] = np.array([
            base.reward_manager.get_term_cfg(name).weight for name in base.reward_manager.active_terms])
        report["feet_air_time_buffers"] = {
            ",".join(names): list(state["air_time_buf"].shape)
            for names, state in cmd._feet_air_time_state.items()}
        action_term = base.action_manager.get_term("joint_pos")
        if action_term._joint_names != cmd.robot.joint_names:
            raise ValueError("Joint action order differs from robot order; diagnostic comparison needs remapping")
        data["action_scale"] = torch.as_tensor(action_term._scale).cpu().numpy()
        data["action_offset"] = torch.as_tensor(action_term._offset).cpu().numpy()
        data["effort_limits"] = cmd.robot.data.joint_effort_limits.cpu().numpy()
        data["position_limits"] = cmd.robot.data.joint_pos_limits.cpu().numpy()
        path = args.output.with_suffix(".diagnostics.npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **data)
        diagnostic_summary = []
        for i in range(args.num_envs):
            active = data["active"][:, i]
            reference, actual, target = (data[key][active, i] for key in ("reference", "actual", "target"))
            torque = data["torque"][active, i]
            joint_summary = []
            for j, name in enumerate(cmd.robot.joint_names):
                joint_summary.append({"joint": name, "reference_span_rad": float(np.ptp(reference[:, j])),
                    "actual_span_rad": float(np.ptp(actual[:, j])), "target_span_rad": float(np.ptp(target[:, j])),
                    "target_actual_rmse_rad": float(np.sqrt(np.mean((target[:, j] - actual[:, j]) ** 2))),
                    "reference_actual_rmse_rad": float(np.sqrt(np.mean((reference[:, j] - actual[:, j]) ** 2))),
                    "peak_abs_torque_nm": float(np.max(np.abs(torque[:, j]))),
                    "torque_saturation_fraction": float(np.mean(np.abs(torque[:, j]) >= .95 * data["effort_limits"][i, j]))})
            diagnostic_summary.append({"env_id": i, "start_frame": int(assigned[i]), "joints": joint_summary})
        report["joint_diagnostics"] = diagnostic_summary
        report["diagnostic_arrays"] = str(path.resolve())
    if recording is not None:
        recording.save(args.record, records[0], report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    env.close()
    print("K1_TRACKING_EVAL " + json.dumps(grouped), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    launcher.app.close(skip_cleanup=True)
