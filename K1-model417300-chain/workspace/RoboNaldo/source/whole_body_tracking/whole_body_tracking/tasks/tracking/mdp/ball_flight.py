"""First-flight measurements for a ball kicked from a flat ground plane.

This module deliberately has no Isaac dependency, so flight accounting can be
checked on recorded or synthetic trajectories as well as in the simulator.
"""

import math

import torch


class BallFlightTracker:
    def __init__(self, num_envs, device, step_dt, ball_radius=0.115, target_clearance=0.15,
                 target_progress_weight=0.0, target_distance_scale=3.0,
                 aim_precision_weight=0.0, aim_precision_std_deg=6.0,
                 launch_speed_weight=0.0, launch_speed_target=6.0,
                 goal_width=0.0, goal_height=0.0, goal_min_clearance=0.10,
                 goal_score_weight=0.0, goal_range_weight=0.0, goal_center_x=None):
        if not all(math.isfinite(v) and v > 0 for v in
                   (step_dt, ball_radius, target_clearance, target_distance_scale,
                    aim_precision_std_deg, launch_speed_target)):
            raise ValueError("Flight dimensions and timestep must be finite and positive")
        if target_clearance <= 0.03:
            raise ValueError("Target clearance must exceed the 0.03 m airborne threshold")
        if launch_speed_target <= 0.5:
            raise ValueError("Launch speed target must exceed the 0.5 m/s minimum")
        if goal_width < 0 or goal_height < 0 or goal_score_weight < 0 or goal_range_weight < 0:
            raise ValueError("Goal dimensions and score weight must be nonnegative")
        if goal_width and (goal_width <= 2 * ball_radius or goal_height <= 2 * ball_radius + goal_min_clearance):
            raise ValueError("Goal mouth must clear the ball and requested flight height")
        if any(not math.isfinite(v) or v < 0 for v in
               (target_progress_weight, aim_precision_weight, launch_speed_weight)):
            raise ValueError("Flight reward weights must be finite and nonnegative")
        self.step_dt, self.ball_radius, self.target_clearance = step_dt, ball_radius, target_clearance
        self.target_progress_weight = target_progress_weight
        self.target_distance_scale = target_distance_scale
        self.aim_precision_weight = aim_precision_weight
        self.aim_precision_std = math.radians(aim_precision_std_deg)
        self.launch_speed_weight = launch_speed_weight
        self.launch_speed_target = launch_speed_target
        self.goal_width = goal_width
        self.goal_center_x = goal_center_x
        self.goal_height = goal_height
        self.goal_min_clearance = goal_min_clearance
        self.goal_score_weight = goal_score_weight
        self.goal_range_weight = goal_range_weight
        self.contact_seen = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.flight_started = torch.zeros_like(self.contact_seen)
        self.closed = torch.zeros_like(self.contact_seen)
        self.lift_success = torch.zeros_like(self.contact_seen)
        self.aimed_lift_success = torch.zeros_like(self.contact_seen)
        self.airborne_goal_success = torch.zeros_like(self.contact_seen)
        self.goal_line_success = torch.zeros_like(self.contact_seen)
        self.last_clock = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        self.contact_clock = torch.zeros_like(self.last_clock)
        self.air_steps = torch.zeros_like(self.last_clock)
        self.max_air_steps = torch.zeros_like(self.last_clock)
        self.peak_clearance = torch.zeros(num_envs, device=device)
        self.peak_launch_vz = torch.zeros_like(self.peak_clearance)
        self.peak_launch_speed_xy = torch.zeros_like(self.peak_clearance)
        self.peak_speed_alignment = torch.zeros_like(self.peak_clearance)
        self.goal_distance_at_contact = torch.zeros_like(self.peak_clearance)
        self.predicted_goal_range_score = torch.zeros_like(self.peak_clearance)
        self.score = torch.zeros_like(self.peak_clearance)
        self.launch_alignment = torch.zeros_like(self.peak_clearance)
        self.shot_direction_xy = torch.zeros(num_envs, 2, device=device)
        self.prev_ball_position = torch.zeros(num_envs, 3, device=device)
        self.best_airborne_goal_distance = torch.full_like(self.peak_clearance, float("inf"))
        self.first_airborne_goal_distance = torch.full_like(self.peak_clearance, float("inf"))

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for name in ("contact_seen", "flight_started", "closed", "lift_success", "aimed_lift_success",
                     "airborne_goal_success", "goal_line_success", "launch_alignment", "shot_direction_xy",
                     "prev_ball_position", "contact_clock",
                     "air_steps", "max_air_steps", "peak_clearance", "peak_launch_vz",
                     "peak_launch_speed_xy", "peak_speed_alignment", "goal_distance_at_contact",
                     "predicted_goal_range_score", "score"):
            getattr(self, name)[ids] = 0
        self.last_clock[ids] = -1
        self.best_airborne_goal_distance[ids] = float("inf")
        self.first_airborne_goal_distance[ids] = float("inf")

    def update(self, height, velocity, contact_history, contact_now, clock, active=None,
               ball_position=None, target_position=None, goal_radius=0.5):
        """Return bounded *new* launch/height progress, once per control step.

        Contact masks must come from the ball/main-foot filtered force sensor.
        A takeoff must start within 0.20 s of that first measured contact. Only
        the first flight is credited; later ground bounces cannot add rewards.
        Heights are ball-centre heights above the environment's ground origin.
        """
        if not torch.isfinite(height).all() or not torch.isfinite(velocity).all():
            raise FloatingPointError("Non-finite ball flight state")
        active = torch.ones_like(self.contact_seen) if active is None else active
        self.reset(active & (self.last_clock >= 0) & (clock < self.last_clock))
        fresh = active & (clock != self.last_clock)
        first_contact = fresh & contact_history & ~self.contact_seen
        self.contact_clock[first_contact] = clock[first_contact]
        self.contact_seen[first_contact] = True
        aiming = ball_position is not None and target_position is not None
        if (ball_position is None) != (target_position is None):
            raise ValueError("Ball and target positions must be supplied together")
        if aiming:
            if not torch.isfinite(ball_position).all() or not torch.isfinite(target_position).all():
                raise FloatingPointError("Non-finite shooting target or ball position")
            direction = target_position[:, :2] - ball_position[:, :2]
            direction = direction / direction.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            self.shot_direction_xy[first_contact] = direction[first_contact]
            self.goal_distance_at_contact[first_contact] = (
                target_position[first_contact, :2] - ball_position[first_contact, :2]).norm(dim=-1)
        age = (clock - self.contact_clock) * self.step_dt
        eligible = fresh & self.contact_seen & ~self.closed
        launch = eligible & (age <= 0.20)
        clearance = (height - self.ball_radius).clamp(min=0)
        upward = velocity[:, 2].clamp(min=0)
        speed_xy = velocity[:, :2].norm(dim=-1)
        new_launch_peak = launch & (speed_xy >= 0.5) & (upward > self.peak_launch_vz)
        if aiming:
            alignment = (velocity[:, :2] * self.shot_direction_xy).sum(dim=-1) / speed_xy.clamp(min=1e-6)
            self.launch_alignment[new_launch_peak] = alignment.clamp(-1, 1)[new_launch_peak]
        else:
            self.launch_alignment[new_launch_peak] = 1.0
        self.peak_launch_vz.copy_(torch.maximum(self.peak_launch_vz, torch.where(
            launch & (speed_xy >= 0.5), upward, torch.zeros_like(upward))))
        new_speed_peak = launch & (upward >= 0.3) & (speed_xy > self.peak_launch_speed_xy)
        if aiming:
            speed_alignment = (velocity[:, :2] * self.shot_direction_xy).sum(dim=-1) / speed_xy.clamp(min=1e-6)
            self.peak_speed_alignment[new_speed_peak] = speed_alignment.clamp(-1, 1)[new_speed_peak]
        else:
            self.peak_speed_alignment[new_speed_peak] = 1.0
        self.peak_launch_speed_xy.copy_(torch.maximum(self.peak_launch_speed_xy, torch.where(
            launch & (upward >= 0.3), speed_xy, torch.zeros_like(speed_xy))))
        if aiming and self.goal_range_weight > 0:
            # Ballistic first-flight range gives a dense signal before the
            # policy can reach a distant goal. Only forward flight counts.
            forward_speed = (velocity[:, :2] * self.shot_direction_xy).sum(dim=-1).clamp(min=0)
            flight_time = (upward + torch.sqrt(upward.square() + 2 * 9.81 * height.clamp(min=0))) / 9.81
            range_ratio = (forward_speed * flight_time / self.goal_distance_at_contact.clamp(min=1e-6)).clamp(0, 1)
            self.predicted_goal_range_score.copy_(torch.maximum(self.predicted_goal_range_score,
                torch.where(launch & (upward >= 0.3), range_ratio, torch.zeros_like(range_ratio))))
        self.flight_started |= launch & (clearance >= 0.03) & (velocity[:, 2] > 0)
        landed = eligible & self.flight_started & (clearance <= 0.015) & (velocity[:, 2] <= 0)
        self.closed |= landed | (eligible & (age > 0.20) & ~self.flight_started)
        airborne = eligible & self.flight_started & ~self.closed & (clearance >= 0.03) & ~contact_now
        self.air_steps[fresh] = torch.where(airborne, self.air_steps + 1, 0)[fresh]
        self.max_air_steps.copy_(torch.maximum(self.max_air_steps, self.air_steps))
        self.peak_clearance.copy_(torch.maximum(self.peak_clearance, torch.where(
            airborne, clearance, torch.zeros_like(clearance))))
        self.lift_success |= (self.contact_seen & (self.peak_clearance >= 0.10)
                              & (self.max_air_steps * self.step_dt >= 0.06 - 1e-6)
                              & (self.peak_launch_vz >= 1.0) & (self.peak_launch_speed_xy >= 0.5))
        self.aimed_lift_success |= self.lift_success & (self.launch_alignment >= math.cos(math.radians(10)))
        if aiming:
            distance = (ball_position - target_position).norm(dim=-1)
            first_airborne = airborne & torch.isinf(self.first_airborne_goal_distance)
            self.first_airborne_goal_distance[first_airborne] = distance[first_airborne]
            self.best_airborne_goal_distance.copy_(torch.minimum(self.best_airborne_goal_distance,
                torch.where(airborne, distance, torch.full_like(distance, float("inf")))))
        old_airborne_goal = self.airborne_goal_success.clone()
        self.airborne_goal_success |= (self.aimed_lift_success
                                      & (self.best_airborne_goal_distance < goal_radius))
        old_goal_line = self.goal_line_success.clone()
        if aiming and self.goal_width > 0:
            # Score the first upward flight as the ball center crosses the
            # vertical plane of the goal, with its whole sphere inside.
            previous = self.prev_ball_position
            dy = ball_position[:, 1] - previous[:, 1]
            fraction = ((target_position[:, 1] - previous[:, 1]) / dy.clamp(min=1e-6)).clamp(0, 1)
            crossing_x = previous[:, 0] + fraction * (ball_position[:, 0] - previous[:, 0])
            crossing_z = previous[:, 2] + fraction * (ball_position[:, 2] - previous[:, 2])
            crossing = (eligible & self.flight_started & ~self.closed & ~contact_now
                        & (self.last_clock >= 0) & (previous[:, 1] < target_position[:, 1])
                        & (ball_position[:, 1] >= target_position[:, 1])
                        & (self.max_air_steps * self.step_dt >= 0.06 - 1e-6)
                        & (self.peak_launch_vz >= 1.0)
                        & ((crossing_x - (target_position[:, 0] if self.goal_center_x is None else self.goal_center_x)).abs() <= self.goal_width / 2 - self.ball_radius)
                        & (crossing_z >= self.ball_radius + self.goal_min_clearance)
                        & (crossing_z <= self.goal_height - self.ball_radius))
            self.goal_line_success |= crossing
            self.prev_ball_position[fresh] = ball_position[fresh]
        # Height credit starts above small floor chatter and saturates at the
        # requested clearance. Launch-speed credit supplies an earlier signal.
        height_score = ((self.peak_clearance - 0.03) / (self.target_clearance - 0.03)).clamp(0, 1)
        launch_target = math.sqrt(2 * 9.81 * self.target_clearance)
        launch_score = ((self.peak_launch_vz - 0.3) / (launch_target - 0.3)).clamp(0, 1)
        # A perpendicular/backwards launch earns no loft progress. At the same
        # lift, a better aim earns more; credit stays capped at one per flight.
        score = (0.75 * height_score + 0.25 * launch_score) * self.launch_alignment.clamp(0, 1).square()
        # Only the first measured, upward foot-ball launch earns speed credit.
        # Direction and a minimum vertical impulse prevent fast ground rolls
        # from replacing an aimed lofted shot.
        speed_score = ((self.peak_launch_speed_xy - 0.5) / (self.launch_speed_target - 0.5)).clamp(0, 1)
        score += (self.launch_speed_weight * speed_score * self.peak_speed_alignment.clamp(0, 1).square()
                  * (self.peak_launch_vz >= 1.0).float())
        score += self.goal_range_weight * self.predicted_goal_range_score
        if aiming and self.target_progress_weight > 0:
            first = torch.where(torch.isfinite(self.first_airborne_goal_distance),
                                self.first_airborne_goal_distance, torch.zeros_like(score))
            best = torch.where(torch.isfinite(self.best_airborne_goal_distance),
                               self.best_airborne_goal_distance, first)
            target_progress = ((first - best) / self.target_distance_scale).clamp(0, 1)
            score = score + self.target_progress_weight * target_progress * self.lift_success.float()
        if aiming and self.aim_precision_weight > 0:
            launch_error = torch.acos(self.launch_alignment.clamp(-1, 1))
            aim_score = torch.exp(-0.5 * (launch_error / self.aim_precision_std).square())
            score = score + self.aim_precision_weight * aim_score * self.lift_success.float()
        score = torch.maximum(self.score, score)
        reward = torch.where(fresh, (score - self.score).clamp(min=0), torch.zeros_like(score))
        reward += (fresh & self.airborne_goal_success & ~old_airborne_goal).float()
        reward += self.goal_score_weight * (fresh & self.goal_line_success & ~old_goal_line).float()
        self.score[fresh] = score[fresh]
        self.last_clock[fresh] = clock[fresh]
        return reward

    def trial_metrics(self, env_id):
        clearance = float(self.peak_clearance[env_id])
        return {"lift_success": bool(self.lift_success[env_id]),
                "goal_line_success": bool(self.goal_line_success[env_id]),
                "aimed_lift_success": bool(self.aimed_lift_success[env_id]),
                "airborne_goal_success": bool(self.airborne_goal_success[env_id]),
                "launch_direction_error_deg": math.degrees(math.acos(max(-1., min(
                    1., float(self.launch_alignment[env_id])))))
                    if float(self.peak_launch_vz[env_id]) > 0 else None,
                "best_airborne_goal_distance_m": float(self.best_airborne_goal_distance[env_id])
                    if math.isfinite(float(self.best_airborne_goal_distance[env_id])) else None,
                "peak_ball_bottom_clearance_m": clearance,
                "peak_ball_center_height_after_contact_m": clearance + self.ball_radius
                    if bool(self.contact_seen[env_id]) else None,
                "peak_launch_upward_speed_mps": float(self.peak_launch_vz[env_id]),
                "max_consecutive_airborne_s": int(self.max_air_steps[env_id]) * self.step_dt}
