"""Reusable reward terms. Combine them with weights in a Reward:

    Reward({"progress": (1.0, Progress()), "success": (10.0, SuccessBonus()),
            "time": (0.05, TimePenalty()), "energy": (0.001, EnergyPenalty())})

Signs are built in (penalties return negative values), so weights stay positive.
"""

from __future__ import annotations

from .base import Outcome, RewardTerm, StepContext


class Progress(RewardTerm):
    """Decrease of the goal distance since the last control step (m)."""
    name = "progress"

    def reset(self, ctx: StepContext) -> None:
        self.last = ctx.task.goal_distance(ctx)

    def __call__(self, ctx: StepContext, outcome: Outcome | None) -> float:
        d = ctx.task.goal_distance(ctx)
        if d is None or self.last is None:
            return 0.0
        gain, self.last = self.last - d, d
        return gain


class SuccessBonus(RewardTerm):
    """1 on the step that succeeds."""
    name = "success"

    def __call__(self, ctx: StepContext, outcome: Outcome | None) -> float:
        return 1.0 if outcome is not None and outcome.success else 0.0


class FailurePenalty(RewardTerm):
    """-1 on the step that fails."""
    name = "failure"

    def __call__(self, ctx: StepContext, outcome: Outcome | None) -> float:
        return -1.0 if outcome is not None and not outcome.success else 0.0


class TimePenalty(RewardTerm):
    """-(seconds per control step): a cost for taking long."""
    name = "time"

    def __call__(self, ctx: StepContext, outcome: Outcome | None) -> float:
        return -ctx.task.control_dt


class EnergyPenalty(RewardTerm):
    """-(actuator work in the last control step, J)."""
    name = "energy"

    def __call__(self, ctx: StepContext, outcome: Outcome | None) -> float:
        return -float(ctx.robot_interval()["energy_j"])
