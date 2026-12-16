"""GoToPoint: drive a wheeled robot to a point on the ground and stay there.

Scenario   {"start": [x, y, yaw_deg], "goal": [x, y], "friction": scale}
Observation (7 numbers)  goal distance (m), sin and cos of the goal bearing, forward speed (m/s),
           turn rate (rad/s), the previous action (2). Bearing and turn rate are positive to the
           right, like the turn action, so "turn towards the goal" is turn = +bearing.
Action     [-1, 1] x 2: speed and turn (turn rate, or steering angle for Ackermann robots) as a
           fraction of the robot's drive limits; positive turn = right.
Success    within `radius` of the goal for `dwell` seconds without a break.
Failure    flipped (tilted more than 60 deg), collision (contact with anything but the ground at
           `collision_force` N or more), out of bounds.
Time limit 30 s.
"""

from __future__ import annotations

import math

import numpy as np

from . import metrics, rewards
from .base import Box, LevelInfo, Outcome, Reward, StepContext, Task, heading_deg, up_z, wrap_deg


class GoToPoint(Task):
    name = "go_to_point"
    version = 1
    control_dt = 0.05
    time_limit = 30.0

    def __init__(self, robot: str = "Rover", radius: float = 0.5, dwell: float = 2.0, collision_force: float = 20.0,
                 area: float = 7.0, distance: tuple[float, float] = (3.0, 8.0), friction: tuple[float, float] = (0.6, 1.2),
                 keep_out: float = 1.5, max_tilt_deg: float = 60.0):
        self.robot = robot
        self.radius = radius
        self.dwell = dwell
        self.collision_force = collision_force
        self.area = area                  # scenarios are drawn in [-area, area]^2 (m)
        self.distance = distance          # start-to-goal distance range (m)
        self.friction = friction
        self.keep_out = keep_out          # clearance from other robots' starting places (m)
        self.max_tilt_deg = max_tilt_deg
        self._drive: dict | None = None

    # --- episode start ---------------------------------------------------------------------

    def sample_scenario(self, rng: np.random.Generator, level: LevelInfo) -> dict:
        others = [p[:2] for name, p in level.robot_start.items() if name != self.robot]

        def clear(p: np.ndarray) -> bool:
            return np.all(np.abs(p) <= self.area) and all(np.linalg.norm(p - o) >= self.keep_out for o in others)

        for _ in range(1000):
            start = rng.uniform(-self.area, self.area, size=2)
            angle = rng.uniform(-math.pi, math.pi)
            goal = start + rng.uniform(*self.distance) * np.array([math.cos(angle), math.sin(angle)])
            if clear(start) and clear(goal):
                return {"start": [float(start[0]), float(start[1]), float(rng.uniform(-180.0, 180.0))],
                        "goal": [float(goal[0]), float(goal[1])],
                        "friction": float(rng.uniform(*self.friction))}
        raise RuntimeError("no free start and goal found; reduce keep_out or enlarge area")

    def reset_settings(self, scenario: dict) -> dict:
        x, y, yaw = scenario["start"]
        return {"robots": {self.robot: {"pos": [x, y], "yaw": yaw}},
                "physics": {"friction": scenario.get("friction", 1.0)}}

    def markers(self, scenario: dict) -> list[dict]:
        return [{"name": "goal", "label": "goal", "pos": scenario["goal"], "radius": self.radius, "color": [0.1, 1.0, 0.3, 1.0]}]

    def on_reset(self, ctx: StepContext) -> None:
        robot = next(r for r in ctx.level.info["robots"] if r["name"] == self.robot)
        if not robot.get("drive"):
            raise ValueError(f"{self.robot} has no drive component")
        self._drive = robot["drive"]
        ctx.memory["inside_since"] = None

    # --- spaces -----------------------------------------------------------------------------

    def observation_space(self) -> Box:
        # Finite bounds well beyond anything reachable (the episode fails out of bounds long before).
        return Box.of([0, -1, -1, -20, -30, -1, -1], [50, 1, 1, 20, 30, 1, 1])

    def action_space(self) -> Box:
        return Box.of([-1, -1], [1, 1])

    # --- per step ---------------------------------------------------------------------------

    def goal_distance(self, ctx: StepContext) -> float:
        p = ctx.robot()["root"]["pos"]
        g = ctx.scenario["goal"]
        return math.hypot(g[0] - p[0], g[1] - p[1])

    def bearing_right_deg(self, ctx: StepContext) -> float:
        """Where the goal is relative to the robot's heading, positive to the right (deg)."""
        r = ctx.robot()["root"]
        g = ctx.scenario["goal"]
        to_goal = math.degrees(math.atan2(g[1] - r["pos"][1], g[0] - r["pos"][0]))
        return -wrap_deg(to_goal - heading_deg(r["quat"]))

    def observe(self, ctx: StepContext) -> np.ndarray:
        r = ctx.robot()
        b = math.radians(self.bearing_right_deg(ctx))
        last = ctx.action if ctx.action is not None else np.zeros(2, dtype=np.float32)
        turn_rate_right = -float(r["root"]["ang_vel_body"][2])
        return np.array([self.goal_distance(ctx), math.sin(b), math.cos(b), r["forward_speed"], turn_rate_right,
                         last[0], last[1]], dtype=np.float32)

    def command(self, action: np.ndarray, ctx: StepContext) -> dict:
        d = self._drive or {}
        speed = float(action[0]) * float(d.get("max_speed", 1.0))
        if d.get("type") == "ackermann":
            return {self.robot: {"drive": {"speed": speed, "steer": float(action[1]) * float(d.get("max_steer_deg", 30.0))}}}
        return {self.robot: {"drive": {"speed": speed, "turn": float(action[1]) * float(d.get("max_turn_rate_deg", 90.0))}}}

    def check(self, ctx: StepContext) -> Outcome | None:
        root = ctx.robot()["root"]
        if up_z(root["quat"]) < math.cos(math.radians(self.max_tilt_deg)):
            return Outcome(False, "flipped")
        hits = [c for c in ctx.robot_interval()["contacts"] if c["max_force"] >= self.collision_force]
        if hits:
            return Outcome(False, "collision")
        x, y, z = root["pos"]
        if abs(x) > self.area + 3.0 or abs(y) > self.area + 3.0 or z < -5.0:
            return Outcome(False, "out_of_bounds")
        if self.goal_distance(ctx) <= self.radius:
            if ctx.memory["inside_since"] is None:
                ctx.memory["inside_since"] = ctx.t
            elif ctx.t - ctx.memory["inside_since"] >= self.dwell - 1e-9:
                return Outcome(True, "success")
        else:
            ctx.memory["inside_since"] = None
        return None

    def default_reward(self) -> Reward:
        return default_reward()

    def default_metrics(self) -> list:
        return [metrics.Success(), metrics.TimeToSuccess(), metrics.Duration(), metrics.FinalDistance(),
                metrics.PathLength(), metrics.PathEfficiency(), metrics.Collisions(self.collision_force), metrics.Energy()]


def default_reward() -> Reward:
    """Progress towards the goal, a success bonus, small costs for time and energy."""
    return Reward({"progress": (1.0, rewards.Progress()), "success": (10.0, rewards.SuccessBonus()),
                   "failure": (5.0, rewards.FailurePenalty()), "time": (0.1, rewards.TimePenalty()),
                   "energy": (0.001, rewards.EnergyPenalty())})
