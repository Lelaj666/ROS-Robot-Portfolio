"""K1 engineering term: directed ball speed during the first measured strike.

This is deliberately separate from the paper preset. Foot motion without an
actual main-foot ball contact cannot earn credit, nor can late rolling/pushing.
"""

import math

import torch


class ContactDirectionTracker:
    def __init__(self, count, device, dt, window_s=.16, min_speed=.5, target_speed=6.):
        if not all(math.isfinite(x) for x in (dt, window_s, min_speed, target_speed)):
            raise ValueError("Direction parameters must be finite")
        if dt <= 0 or window_s <= 0 or not 0 <= min_speed < target_speed:
            raise ValueError("Require positive timing and 0 <= min_speed < target_speed")
        self.dt, self.window_s = dt, window_s
        self.min_speed, self.target_speed = min_speed, target_speed
        self.last_clock = torch.full((count,), -1, dtype=torch.long, device=device)
        self.contact_clock = torch.zeros_like(self.last_clock)
        self.contact_seen = torch.zeros(count, dtype=torch.bool, device=device)
        self.direction = torch.zeros(count, 2, device=device)

    def reset(self, ids=None):
        ids = slice(None) if ids is None else ids
        self.last_clock[ids] = -1
        self.contact_clock[ids] = 0
        self.contact_seen[ids] = False
        self.direction[ids] = 0

    def update(self, position, velocity, target, measured_contact, clock, active=None):
        if not all(torch.isfinite(x).all() for x in (position, velocity, target)):
            raise FloatingPointError("Nonfinite direction reward state")
        active = torch.ones_like(self.contact_seen) if active is None else active
        self.reset(active & (self.last_clock >= 0) & (clock < self.last_clock))
        fresh = active & (clock != self.last_clock)
        first = fresh & measured_contact & ~self.contact_seen
        offset = target[:, :2] - position[:, :2]
        direction = offset / offset.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self.direction[first] = direction[first]
        self.contact_clock[first] = clock[first]
        self.contact_seen[first] = True
        age = (clock - self.contact_clock).float() * self.dt
        eligible = fresh & self.contact_seen & (age >= 0) & (age <= self.window_s + 1e-6)
        speed = velocity[:, :2].norm(dim=-1)
        cosine = ((velocity[:, :2] * self.direction).sum(-1) / speed.clamp_min(1e-6)).clamp(-1, 1)
        magnitude = ((speed - self.min_speed) / (self.target_speed - self.min_speed)).clamp(0, 1)
        self.last_clock[fresh] = clock[fresh]
        return torch.where(eligible, cosine * magnitude, torch.zeros_like(speed))
