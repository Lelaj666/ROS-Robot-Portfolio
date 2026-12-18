"""Opt-in shooting terms from RoboNaldo v3 Appendix B (Tables B.1/B.2, Eq. 3).

The K1 paper preset enables these terms explicitly; legacy presets keep zero
weights. Functions accept batches and never gate one environment by another's
contact state. The goal line is the world +Y plane used by this project.
"""

import math

import torch


def ballistic_target_reward(position, velocity, target, contacted, std=0.5,
                            ball_radius=0.115, gravity=9.81):
    """Eq. 3: extrapolate under gravity, floor at radius, gate future crossing.

    Once a ball has passed the goal line, use its actual position as prescribed
    in Appendix B. Work in float64 for the extrapolation to keep small forward
    velocities finite; the returned score has the input dtype.
    """
    if not math.isfinite(std) or std <= 0 or ball_radius <= 0 or gravity <= 0:
        raise ValueError("std, ball radius and gravity must be positive and finite")
    p, v, goal = position.double(), velocity.double(), target.double()
    dy = goal[:, 1] - p[:, 1]
    forward = v[:, 1] > 1e-6
    time = dy / torch.where(forward, v[:, 1], torch.ones_like(v[:, 1]))
    future = (time > 0) & forward
    predicted = p + v * time[:, None]
    predicted[:, 2] = (predicted[:, 2] - 0.5 * gravity * time.square()).clamp_min(ball_radius)
    crossed = p[:, 1] >= goal[:, 1]
    predicted = torch.where(crossed[:, None], p, predicted)
    score = torch.exp(-((predicted - goal).square().sum(-1)) / std**2)
    return torch.where(contacted & (future | crossed), score, torch.zeros_like(score)).to(position.dtype)


def _active(reward, command):
    return torch.where(command.stand_still_env_mask, torch.zeros_like(reward), reward)


def predicted_error_ball_to_target(env, command_name: str, std: float = 0.5,
                                   ball_radius: float = 0.115, gravity: float = 9.81):
    command = env.command_manager.get_term(command_name)
    state = env.scene["soccer"].data.root_state_w
    reward = ballistic_target_reward(state[:, :3], state[:, 7:10], command.target_pos,
                                     command.contacted_flag, std, ball_radius, gravity)
    return _active(reward, command)


def paper_error_ball_to_target(env, command_name: str, std: float = 0.25,
                               success_threshold: float = 0.5):
    command = env.command_manager.get_term(command_name)
    distance = command.round_min_distance_to_target
    reward = torch.exp(-distance.square() / std**2)
    reward = torch.where(distance <= success_threshold, torch.ones_like(reward), reward)
    return _active(torch.where(command.contacted_flag, reward, torch.zeros_like(reward)), command)


def paper_ball_velocity(env, command_name: str, std: float = 1.0):
    command = env.command_manager.get_term(command_name)
    speed = env.scene["soccer"].data.root_state_w[:, 7:10].norm(dim=-1)
    speed = (speed - abs(command.cfg.ball_velocity_range[1])).clamp_min(0)
    reward = 1 - 1 / (1 + speed / std)
    return _active(torch.where(command.contacted_flag, reward, torch.zeros_like(reward)), command)


def paper_contact_orientation(env, command_name: str):
    """Cosine between the main ankle's velocity and the ball-to-target direction."""
    command = env.command_manager.get_term(command_name)
    index = command.cfg.body_names.index(command.cfg.main_foot_name)
    velocity = command.robot_body_lin_vel_w[:, index]
    direction = command.target_pos - command.ball_pos
    denominator = velocity.norm(dim=-1) * direction.norm(dim=-1)
    cosine = (velocity * direction).sum(-1) / denominator.clamp_min(1e-6)
    return _active(cosine.clamp(-1, 1), command)


def paper_alive(env, command_name: str):
    command = env.command_manager.get_term(command_name)
    return _active(torch.ones(env.num_envs, device=env.device), command)
