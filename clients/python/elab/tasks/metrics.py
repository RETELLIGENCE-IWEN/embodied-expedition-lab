"""Metrics that many tasks share. Each measures the task's robot (Task.robot)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import Metric, Outcome, StepContext


def _xy(robot_state: dict) -> np.ndarray:
    return np.asarray(robot_state["root"]["pos"][:2], dtype=float)


class Success(Metric):
    """True when the episode ended in success."""
    name = "success"

    def result(self, ctx: StepContext, outcome: Outcome | None) -> bool:
        return bool(outcome is not None and outcome.success)


class Duration(Metric):
    """Simulation time of the episode (s)."""
    name = "duration_s"

    def result(self, ctx: StepContext, outcome: Outcome | None) -> float:
        return ctx.t


class TimeToSuccess(Metric):
    """Simulation time until success (s); None if the episode did not succeed."""
    name = "time_to_success_s"

    def result(self, ctx: StepContext, outcome: Outcome | None) -> float | None:
        return ctx.t if outcome is not None and outcome.success else None


class PathLength(Metric):
    """Distance travelled on the ground plane (m), summed over control steps."""
    name = "path_length_m"

    def reset(self, ctx: StepContext) -> None:
        self.total = 0.0
        self.last = _xy(ctx.robot())

    def update(self, ctx: StepContext) -> None:
        p = _xy(ctx.robot())
        self.total += float(np.linalg.norm(p - self.last))
        self.last = p

    def result(self, ctx: StepContext, outcome: Outcome | None) -> float:
        return self.total


class PathEfficiency(Metric):
    """Success weighted by path length (SPL): start-to-goal distance / max(path, that distance)
    on success, 0 otherwise. 1 means a straight run that succeeded."""
    name = "path_efficiency"

    def reset(self, ctx: StepContext) -> None:
        self.start_distance = ctx.task.goal_distance(ctx) or 0.0
        self.path = PathLength()
        self.path.reset(ctx)

    def update(self, ctx: StepContext) -> None:
        self.path.update(ctx)

    def result(self, ctx: StepContext, outcome: Outcome | None) -> float:
        if outcome is None or not outcome.success or self.start_distance <= 0:
            return 0.0
        return self.start_distance / max(self.path.total, self.start_distance)


class FinalDistance(Metric):
    """Distance to the goal when the episode ended (m)."""
    name = "final_distance_m"

    def result(self, ctx: StepContext, outcome: Outcome | None) -> float | None:
        return ctx.task.goal_distance(ctx)


class Collisions(Metric):
    """How many times the robot ran into something other than the ground: a new contact with an
    object at or above min_force (N) counts once until the robot is free of that object again."""
    name = "collisions"

    def __init__(self, min_force: float = 20.0):
        self.min_force = min_force

    def reset(self, ctx: StepContext) -> None:
        self.count = 0
        self.touching: set[str] = set()
        self.objects: dict[str, int] = {}

    def update(self, ctx: StepContext) -> None:
        now = {c["with"] for c in ctx.robot_interval()["contacts"] if c["max_force"] >= self.min_force}
        for obj in now - self.touching:
            self.count += 1
            self.objects[obj] = self.objects.get(obj, 0) + 1
        self.touching = now

    def result(self, ctx: StepContext, outcome: Outcome | None) -> int:
        return self.count


class Energy(Metric):
    """Actuator work over the episode, sum |force * velocity| dt (J)."""
    name = "energy_j"

    def reset(self, ctx: StepContext) -> None:
        self.total = 0.0

    def update(self, ctx: StepContext) -> None:
        self.total += float(ctx.robot_interval()["energy_j"])

    def result(self, ctx: StepContext, outcome: Outcome | None) -> float:
        return self.total


class Value(Metric):
    """Any number read from the context at the end, e.g. Value("max_tilt", lambda ctx: ...)."""

    def __init__(self, name: str, read: Any):
        self.name = name
        self.read = read

    def result(self, ctx: StepContext, outcome: Outcome | None) -> Any:
        return self.read(ctx)
