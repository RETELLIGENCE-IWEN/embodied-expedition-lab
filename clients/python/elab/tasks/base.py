"""Tasks, metrics, rewards and the episode loop.

A Task says what an episode is: how it starts (a scenario turned into reset settings), what the
policy may observe, how its actions become commands, and when the episode succeeds or fails.
Metrics measure what happened, independently of any reward. A Reward is optional and only for
learning. TaskEnv runs them against the simulation in external stepping mode.

Built-in tasks use only what is defined here; a task of your own is written the same way in your
own project.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Union

import numpy as np

from ..client import Client


# --- spaces -----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Box:
    """A box of numbers (like gymnasium.spaces.Box, without the dependency). dtype "float32" for
    vectors, "uint8" for images (low 0, high 255). A task may also observe a dict of Boxes."""
    low: np.ndarray
    high: np.ndarray
    dtype: str = "float32"

    @staticmethod
    def of(low: Iterable[float], high: Iterable[float], dtype: str = "float32") -> "Box":
        return Box(np.asarray(list(low), dtype=np.float32), np.asarray(list(high), dtype=np.float32), dtype)

    @staticmethod
    def image(height: int, width: int, channels: int = 3) -> "Box":
        shape = (height, width, channels)
        return Box(np.zeros(shape, dtype=np.float32), np.full(shape, 255.0, dtype=np.float32), "uint8")

    @property
    def shape(self) -> tuple[int, ...]:
        return self.low.shape

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        low = np.where(np.isfinite(self.low), self.low, -1.0)
        high = np.where(np.isfinite(self.high), self.high, 1.0)
        if np.issubdtype(np.dtype(self.dtype), np.integer):
            return rng.integers(low, high, endpoint=True).astype(self.dtype)
        return rng.uniform(low, high).astype(self.dtype)

    def clip(self, x: Any) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).reshape(self.shape)
        return np.clip(x, self.low, self.high).astype(self.dtype)


# --- what a task, metric or reward sees -------------------------------------------------------

@dataclass
class Outcome:
    """How an episode ended before its time limit."""
    success: bool
    reason: str  # "success", or why it failed: "flipped", "collision", "out_of_bounds", ...


@dataclass
class LevelInfo:
    """The level as it starts (read once per TaskEnv): useful to choose scenarios."""
    info: dict
    robot_start: dict[str, np.ndarray]  # robot name -> root position (m) at the level's start


@dataclass
class StepContext:
    """Everything known after a reset or a control step. Tasks, metrics and rewards read it.

    state is the full simulation state (ground truth); what the policy sees is only what
    Task.observe returns from it.
    """
    task: "Task"
    scenario: dict
    applied: dict                 # what the reset actually used (from the simulation)
    seed: int | None
    level: LevelInfo
    t: float = 0.0                # simulation time since the reset (s)
    step: int = 0                 # control steps since the reset
    state: dict = field(default_factory=dict)        # latest state from the simulation
    prev_state: dict | None = None
    interval: dict = field(default_factory=dict)     # per robot: contacts and energy in the last control step
    images: dict = field(default_factory=dict)
    action: np.ndarray | None = None                 # last policy action (after clipping)
    command: dict | None = None                      # what it was turned into
    memory: dict = field(default_factory=dict)       # free space for the task's own episode state

    def robot(self, name: str | None = None) -> dict:
        return self.state["robots"][name or self.task.robot]

    def prev_robot(self, name: str | None = None) -> dict | None:
        return self.prev_state["robots"][name or self.task.robot] if self.prev_state else None

    def robot_interval(self, name: str | None = None) -> dict:
        return self.interval.get("robots", {}).get(name or self.task.robot, {"contacts": [], "energy_j": 0.0})


# --- task ---------------------------------------------------------------------------------------

class Task:
    """Base class. Override what your task needs; the defaults describe an empty task."""

    name: str = "task"
    version: int = 1                 # change it whenever success, failure or the observation changes
    robot: str | None = None         # the robot the task is about (metrics use it)
    control_dt: float = 0.05         # seconds between policy decisions
    time_limit: float = 30.0         # seconds; reaching it truncates the episode
    cameras: tuple[str, ...] = ()    # camera frames the observation needs

    def sample_scenario(self, rng: np.random.Generator, level: LevelInfo) -> dict:
        """A random episode start, for training. Benchmarks pass fixed scenarios instead."""
        return {}

    def reset_settings(self, scenario: dict) -> dict:
        """Keyword arguments for Client.reset (robots, props, physics)."""
        return {}

    def markers(self, scenario: dict) -> list[dict]:
        """Viewport markers for this episode (see Client.set_markers)."""
        return []

    def observation_space(self) -> Any:
        return None

    def action_space(self) -> Box | None:
        return None

    def on_reset(self, ctx: StepContext) -> None:
        """Start of an episode: set up the task's own state in ctx.memory."""

    def observe(self, ctx: StepContext) -> Any:
        return None

    def command(self, action: np.ndarray, ctx: StepContext) -> dict:
        """The policy action as step() actions: {robot: {"drive": ..., "ctrl": ...}}."""
        return {}

    def check(self, ctx: StepContext) -> Outcome | None:
        """After every control step: an Outcome ends the episode, None carries on."""
        return None

    def goal_distance(self, ctx: StepContext) -> float | None:
        """Distance to the goal, for tasks that have one (used by metrics and rewards)."""
        return None

    def default_metrics(self) -> list["Metric"]:
        return []

    def default_reward(self) -> Any:
        """The reward training uses unless it brings its own (a Reward, a function or None)."""
        return None


# --- metrics --------------------------------------------------------------------------------

class Metric:
    """Measures one thing over an episode; independent of rewards."""

    name: str = "metric"

    def reset(self, ctx: StepContext) -> None:
        pass

    def update(self, ctx: StepContext) -> None:
        pass

    def result(self, ctx: StepContext, outcome: Outcome | None) -> Any:
        raise NotImplementedError


# --- rewards --------------------------------------------------------------------------------

class RewardTerm:
    """One part of a reward. Terms are combined with weights by Reward."""

    name: str = "term"

    def reset(self, ctx: StepContext) -> None:
        pass

    def __call__(self, ctx: StepContext, outcome: Outcome | None) -> float:
        raise NotImplementedError


class Reward:
    """A weighted sum of terms. reward(ctx, outcome) -> (total, {term: weighted value})."""

    def __init__(self, terms: dict[str, tuple[float, RewardTerm]] | Iterable[tuple[float, RewardTerm]]):
        if isinstance(terms, dict):
            self.terms = dict(terms)
        else:
            self.terms = {t.name: (w, t) for w, t in terms}

    def reset(self, ctx: StepContext) -> None:
        for _, term in self.terms.values():
            term.reset(ctx)

    def __call__(self, ctx: StepContext, outcome: Outcome | None) -> tuple[float, dict[str, float]]:
        parts = {name: weight * float(term(ctx, outcome)) for name, (weight, term) in self.terms.items()}
        return float(sum(parts.values())), parts


RewardLike = Optional[Union[Reward, Callable[[StepContext, Optional[Outcome]], float]]]


# --- results --------------------------------------------------------------------------------

@dataclass
class EpisodeResult:
    task: str
    task_version: int
    seed: int | None
    scenario: dict
    applied: dict
    outcome: str            # "success", "failure" or "timeout"
    reason: str             # "success", the failure reason, or "time_limit"
    steps: int              # control steps
    sim_time: float
    wall_time: float
    metrics: dict
    total_reward: float | None = None

    def to_dict(self) -> dict:
        return {k: _jsonable(v) for k, v in self.__dict__.items()}


def _jsonable(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


# --- the episode loop -----------------------------------------------------------------------

class TaskEnv:
    """Runs a task on a connected simulation (external stepping).

        env = TaskEnv(sim, GoToPoint(), reward=None)
        obs, info = env.reset(seed=0)
        while True:
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            if terminated or truncated:
                result = info["episode"]       # EpisodeResult
                break
        env.close()

    terminated: success or failure; truncated: the time limit (Gymnasium's convention).
    reward is 0.0 when no reward is given; info["reward_terms"] has the parts of a Reward.
    """

    def __init__(self, sim: Client, task: Task, reward: RewardLike = None, metrics: list[Metric] | None = None,
                 show_markers: bool = True):
        self.sim = sim
        self.task = task
        self.reward = reward
        self.metrics = metrics if metrics is not None else task.default_metrics()
        self.show_markers = show_markers
        self.info = sim.info()
        self.timestep = float(self.info["timestep"])
        self.substeps = max(1, int(round(task.control_dt / self.timestep)))
        self.level: LevelInfo | None = None
        self.ctx: StepContext | None = None
        self._done = True
        self._total = 0.0
        self._wall0 = 0.0
        self.sim.set_mode("external")

    @property
    def observation_space(self) -> Any:
        return self.task.observation_space()

    @property
    def action_space(self) -> Box | None:
        return self.task.action_space()

    def _read_level(self) -> LevelInfo:
        start = self.sim.reset()
        robots = {name: np.asarray(r["root"]["pos"], dtype=float) for name, r in start["robots"].items()}
        return LevelInfo(info=self.info, robot_start=robots)

    def reset(self, seed: int | None = None, scenario: dict | None = None) -> tuple[Any, dict]:
        if self.level is None:
            self.level = self._read_level()
        rng = np.random.default_rng(seed)
        if scenario is None:
            scenario = self.task.sample_scenario(rng, self.level)
        settings = self.task.reset_settings(scenario)
        out = self.sim.reset(seed=seed, cameras=self.task.cameras or None, **settings)
        if self.show_markers:
            self.sim.set_markers(self.task.markers(scenario))
        ctx = StepContext(task=self.task, scenario=scenario, applied=out.get("applied", {}), seed=seed, level=self.level)
        ctx.state = {k: v for k, v in out.items() if k not in ("images", "applied")}
        ctx.images = out.get("images", {})
        self.ctx = ctx
        self.task.on_reset(ctx)
        for m in self.metrics:
            m.reset(ctx)
        if isinstance(self.reward, Reward):
            self.reward.reset(ctx)
        self._done = False
        self._total = 0.0
        self._wall0 = time.perf_counter()
        return self.task.observe(ctx), {"scenario": scenario, "applied": ctx.applied}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict]:
        if self._done or self.ctx is None:
            raise RuntimeError("call reset() first (the episode has ended)")
        ctx = self.ctx
        space = self.task.action_space()
        act = space.clip(action) if space is not None else np.asarray(action)
        command = self.task.command(act, ctx)
        out = self.sim.step(n=self.substeps, actions=command or None, cameras=self.task.cameras or None)
        ctx.prev_state = ctx.state
        ctx.state = {k: v for k, v in out.items() if k not in ("images", "interval")}
        ctx.interval = out.get("interval", {})
        ctx.images = out.get("images", {})
        ctx.action, ctx.command = act, command
        ctx.step += 1
        ctx.t = ctx.step * self.substeps * self.timestep

        outcome = self.task.check(ctx)
        terminated = outcome is not None
        truncated = not terminated and ctx.t >= self.task.time_limit - 1e-9
        for m in self.metrics:
            m.update(ctx)

        info: dict = {}
        reward = 0.0
        if isinstance(self.reward, Reward):
            reward, info["reward_terms"] = self.reward(ctx, outcome)
        elif self.reward is not None:
            reward = float(self.reward(ctx, outcome))
        self._total += reward

        if terminated or truncated:
            self._done = True
            info["episode"] = self._result(outcome)
        return self.task.observe(ctx), reward, terminated, truncated, info

    def _result(self, outcome: Outcome | None) -> EpisodeResult:
        ctx = self.ctx
        assert ctx is not None
        return EpisodeResult(
            task=self.task.name, task_version=self.task.version, seed=ctx.seed, scenario=ctx.scenario,
            applied=ctx.applied,
            outcome="timeout" if outcome is None else ("success" if outcome.success else "failure"),
            reason="time_limit" if outcome is None else outcome.reason,
            steps=ctx.step, sim_time=ctx.t, wall_time=time.perf_counter() - self._wall0,
            metrics={m.name: m.result(ctx, outcome) for m in self.metrics},
            total_reward=self._total if self.reward is not None else None)

    def close(self) -> None:
        """Clears the markers and gives the simulation back to real time."""
        try:
            if self.show_markers:
                self.sim.set_markers([])
            self.sim.set_mode("realtime")
        except (ConnectionError, OSError):
            pass


# --- small helpers for tasks ----------------------------------------------------------------

def heading_deg(quat: Iterable[float]) -> float:
    """Heading of the body x axis, counter-clockwise from +x seen from above (MuJoCo frame)."""
    w, x, y, z = quat
    return math.degrees(math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z)))


def up_z(quat: Iterable[float]) -> float:
    """z component of the body's up axis: 1 upright, 0 on its side, -1 upside down."""
    w, x, y, z = quat
    return 1 - 2 * (x * x + y * y)


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0
