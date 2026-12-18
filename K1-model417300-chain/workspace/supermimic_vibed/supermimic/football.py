"""Compact shooting half-pitch shared by simulation and viewer.

Coordinates: X points toward the positive goal, Z points upward; units are metres.
"""

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class FootballConfig:
    length: float = 12.0
    width: float = 9.0
    goal_width: float = 3.0
    goal_height: float = 1.5
    goal_depth: float = 1.0
    post_radius: float = 0.04
    half_field: bool = True
    ball_radius: float = 0.10
    ball_mass: float = 0.43
    ball_x: float = 3.5
    ball_y: float = 0.0
    layout: str = "empty"
    version: int = 2

    def __post_init__(self):
        if self.layout not in {"empty", "basic", "slalom"}:
            raise ValueError("Unknown football obstacle layout")
        if not all(math.isfinite(v) for v in (self.ball_x, self.ball_y)):
            raise ValueError("Ball position must be finite")
        if abs(self.ball_x) > self.length / 2 or abs(self.ball_y) > self.width / 2:
            raise ValueError("Ball must start inside the field")

    def obstacles(self):
        layouts = {
            "empty": [],
            "basic": [(1.6, -1.0, "cone"), (2.8, .9, "cone"), (4.0, -.8, "cone"), (-2.2, 1.5, "barrier")],
            "slalom": [(1.2, -.5, "cone"), (2.2, .5, "cone"), (3.2, -.5, "cone"),
                       (4.2, .5, "cone"), (-2.2, 1.4, "barrier"), (-2.2, -1.4, "barrier")],
        }
        return [{"id": f"obstacle_{i}", "x": x, "y": y, "kind": kind,
                 "radius": .13 if kind == "cone" else .2,
                 "size": [.24, .24, .4] if kind == "cone" else [.35, .8, .5]}
                for i, (x, y, kind) in enumerate(layouts[self.layout])]

    def to_dict(self):
        markings = ({"penalty_area_depth": 2.0, "penalty_area_width": 5.0,
                     "goal_area_depth": .8, "goal_area_width": 3.8,
                     "penalty_spot_distance": 1.5, "penalty_arc_radius": 1.2,
                     "center_circle_radius": 1.2, "corner_arc_radius": .3,
                     "line_width": .05, "flag_height": 1.0}
                    if self.half_field else
                    {"penalty_area_depth": 16.5, "penalty_area_width": 40.32,
                     "goal_area_depth": 5.5, "goal_area_width": 18.32,
                     "penalty_spot_distance": 11.0, "penalty_arc_radius": 9.15,
                     "center_circle_radius": 9.15, "corner_arc_radius": 1.0,
                     "line_width": .10, "flag_height": 1.5})
        return {**asdict(self),
                **markings,
                "obstacles": self.obstacles(), "units": "m",
                "goal_centers": [[side * self.length / 2, 0, 0]
                                 for side in ((1,) if self.half_field else (-1, 1))]}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Football scene must be an object")
        allowed = {"ball_x", "ball_y", "layout"}
        if set(data) - allowed:
            raise ValueError(f"Unsupported scene options: {sorted(set(data) - allowed)}")
        return cls(**{k: float(v) if k != "layout" else v for k, v in data.items()})


def add_football_assets(scene_cfg, config: FootballConfig):
    """Add actual dynamic ball and static colliders to an Isaac Lab 3 scene."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg

    scene_cfg.ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Football",
        spawn=sim_utils.SphereCfg(radius=config.ball_radius,
                                 rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                                 mass_props=sim_utils.MassCfg(mass=config.ball_mass),
                                 collision_props=sim_utils.UsdPhysicsCollisionCfg()),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(config.ball_x, config.ball_y, config.ball_radius + .005)),
    )
    for obstacle in config.obstacles():
        setattr(scene_cfg, obstacle["id"], AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/" + obstacle["id"],
            init_state=AssetBaseCfg.InitialStateCfg(pos=(obstacle["x"], obstacle["y"], obstacle["size"][2] / 2)),
            spawn=(sim_utils.CylinderCfg(radius=obstacle["radius"], height=obstacle["size"][2],
                                        collision_props=sim_utils.UsdPhysicsCollisionCfg())
                   if obstacle["kind"] == "cone" else
                   sim_utils.CuboidCfg(size=tuple(obstacle["size"]), collision_props=sim_utils.UsdPhysicsCollisionCfg())),
        ))
    for side in ((1,) if config.half_field else (-1, 1)):
        x, half, height, thickness = (side * config.length / 2, config.goal_width / 2,
                                      config.goal_height, 2 * config.post_radius)
        post_center_z = (height + thickness / 2) / 2
        posts = [(x, -half - thickness / 2, post_center_z, thickness, thickness, height + thickness / 2),
                 (x, half + thickness / 2, post_center_z, thickness, thickness, height + thickness / 2),
                 (x, 0, height + thickness / 2, thickness, config.goal_width + 2 * thickness, thickness)]
        for index, (px, py, pz, sx, sy, sz) in enumerate(posts):
            name = f"goal_{'positive' if side == 1 else 'negative'}_{index}"
            setattr(scene_cfg, name, AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/" + name,
                init_state=AssetBaseCfg.InitialStateCfg(pos=(px, py, pz)),
                spawn=sim_utils.CuboidCfg(size=(sx, sy, sz), collision_props=sim_utils.UsdPhysicsCollisionCfg()),
            ))
    return scene_cfg


def center_motion_clips(motion):
    """Place each clip's initial root XY at the field's kickoff origin."""
    for start, length in zip(motion.clip_start.tolist(), motion.clip_len.tolist()):
        shift = motion.root_p[start, :2].clone()
        motion.root_p[start:start + length, :2] -= shift
        motion.body_p[start:start + length, :, :2] -= shift


def place_kick_clips_for_goal(motion, config: FootballConfig, shot_distance: float | None = None):
    """Translate each centered kick clip to a fixed, reachable free-kick spot."""
    if shot_distance is None:
        shot_distance = 1.5 if config.half_field else 11.0
    if shot_distance <= 0 or shot_distance >= config.length:
        raise ValueError("shot_distance must be inside the field")
    goal_x = config.length / 2
    desired_x = goal_x - shot_distance
    for start, length in zip(motion.clip_start.tolist(), motion.clip_len.tolist()):
        shift_x = desired_x - motion.root_p[start, 0].item()
        motion.root_p[start:start + length, 0] += shift_x
        motion.body_p[start:start + length, :, 0] += shift_x


def goal_plane_crossing(ball_before, ball_after, ball_velocity, config: FootballConfig):
    """Return per-environment true-goal events for one physics step."""
    import torch

    goal_x = config.length / 2
    crossed = (ball_before[:, 0] < goal_x) & (ball_after[:, 0] >= goal_x)
    fraction = ((goal_x - ball_before[:, 0]) /
                (ball_after[:, 0] - ball_before[:, 0]).clamp_min(1e-6)).clamp(0, 1)
    crossing_y = ball_before[:, 1] + fraction * (ball_after[:, 1] - ball_before[:, 1])
    crossing_z = ball_before[:, 2] + fraction * (ball_after[:, 2] - ball_before[:, 2])
    return (crossed & (crossing_y.abs() <= config.goal_width / 2 - config.ball_radius)
            & (crossing_z >= config.ball_radius)
            & (crossing_z <= config.goal_height - config.ball_radius)
            & (ball_velocity[:, 0] > .5))
