"""Bounded first-contact speed credit for K1 power adaptation (not a paper term)."""

import math
import torch


def measured_contact_in_strike_phase(contact, frame, first_frame=None, last_frame=None):
    """Optional timing gate; early soft taps do not consume the strike window."""
    if first_frame is None and last_frame is None:
        return contact
    if first_frame is None or last_frame is None or not 0 <= first_frame <= last_frame:
        raise ValueError('Specify an ordered nonnegative strike-frame interval')
    return contact & (frame >= first_frame) & (frame <= last_frame)


class StrikePowerTracker:
    """Credit only new forward-speed progress during the first measured strike."""

    def __init__(self, count, device, dt, target_speed=6.0, window_s=0.16):
        if not all(math.isfinite(v) and v > 0 for v in (dt, target_speed, window_s)) or target_speed <= 0.5:
            raise ValueError("Require positive finite dimensions and target speed >0.5 m/s")
        self.dt, self.target_speed, self.window_s = dt, target_speed, window_s
        self.last_clock = torch.full((count,), -1, dtype=torch.long, device=device)
        self.contact_clock = torch.zeros_like(self.last_clock)
        self.contact_seen = torch.zeros(count, dtype=torch.bool, device=device)
        self.direction = torch.zeros(count, 2, device=device)
        self.score = torch.zeros(count, device=device)
        self.peak_forward_speed = torch.zeros_like(self.score)

    def reset(self, ids=None):
        ids = slice(None) if ids is None else ids
        self.last_clock[ids] = -1
        self.contact_clock[ids] = 0
        self.contact_seen[ids] = False
        self.direction[ids] = 0
        self.score[ids] = 0
        self.peak_forward_speed[ids] = 0

    def update(self, position, velocity, target, measured_contact, clock, active=None):
        if not all(torch.isfinite(x).all() for x in (position, velocity, target)):
            raise FloatingPointError("Nonfinite strike state")
        active = torch.ones_like(self.contact_seen) if active is None else active
        self.reset(active & (self.last_clock >= 0) & (clock < self.last_clock))
        fresh = active & (clock != self.last_clock)
        first = fresh & measured_contact & ~self.contact_seen
        delta = target[:, :2] - position[:, :2]
        direction = delta / delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self.direction[first] = direction[first]
        self.contact_clock[first] = clock[first]
        self.contact_seen[first] = True
        age = (clock - self.contact_clock).float() * self.dt
        eligible = fresh & self.contact_seen & (age >= 0) & (age <= self.window_s + 1e-6)
        forward = (velocity[:, :2] * self.direction).sum(-1).clamp_min(0)
        speed = velocity[:, :2].norm(dim=-1)
        alignment = (forward / speed.clamp_min(1e-6)).clamp(0, 1)
        candidate = ((forward - .5) / (self.target_speed - .5)).clamp(0, 1) * alignment.square()
        updated = torch.where(eligible, torch.maximum(self.score, candidate), self.score)
        reward = torch.where(eligible, updated - self.score, torch.zeros_like(self.score))
        self.score.copy_(updated)
        self.peak_forward_speed.copy_(torch.maximum(self.peak_forward_speed,
            torch.where(eligible, forward, torch.zeros_like(forward))))
        self.last_clock[fresh] = clock[fresh]
        return reward


def main_foot_speed_to_ball(env, command_name: str, target_speed: float = 3.0,
                            max_distance: float = 0.4, first_frame: int = 220, last_frame: int = 290):
    """Shape closing velocity near the ball during the reference's strike window."""
    command = env.command_manager.get_term(command_name)
    foot = command.cfg.body_names.index(command.cfg.main_foot_name)
    offset = command.ball_pos - command.robot_body_pos_w[:, foot]
    distance = offset.norm(dim=-1)
    direction = offset / distance[:, None].clamp_min(1e-6)
    closing = (command.robot_body_lin_vel_w[:, foot] * direction).sum(-1).clamp_min(0)
    phase = (command.time_steps >= first_frame) & (command.time_steps <= last_frame)
    proximity = (1 - ((distance - .115).clamp_min(0) / max_distance)).clamp(0, 1)
    reward = (closing / target_speed).clamp(0, 1) * proximity * phase.float()
    return torch.where(command.stand_still_env_mask | command.contacted_flag, torch.zeros_like(reward), reward)
