"""Drawing reset settings at random, reproducibly.

The simulation only takes concrete values; choosing them is the training or evaluation code's
job. Describe the ranges once with these distributions and draw a full reset with a seed:

    from elab.randomize import Choice, Uniform, sample

    space = {
        "robots": {"Rover": {"pos": [Uniform(-5, 5), Uniform(-5, 5)], "yaw": Uniform(-180, 180)}},
        "physics": {"friction": Uniform(0.6, 1.2)},
    }
    settings = sample(space, seed=7)        # same seed, same settings
    obs = sim.reset(seed=7, **settings)

Plain values in the description are kept as they are.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


class Distribution:
    def draw(self, rng: np.random.Generator) -> Any:
        raise NotImplementedError


@dataclass(frozen=True)
class Uniform(Distribution):
    """A number in [low, high)."""
    low: float
    high: float

    def draw(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(self.low, self.high))


@dataclass(frozen=True)
class Normal(Distribution):
    """A number around mean; clipped to [low, high] when given."""
    mean: float
    std: float
    low: float | None = None
    high: float | None = None

    def draw(self, rng: np.random.Generator) -> float:
        value = float(rng.normal(self.mean, self.std))
        if self.low is not None:
            value = max(self.low, value)
        if self.high is not None:
            value = min(self.high, value)
        return value


@dataclass(frozen=True)
class Choice(Distribution):
    """One of the options, equally likely (each option may itself contain distributions)."""
    options: Sequence[Any]

    def draw(self, rng: np.random.Generator) -> Any:
        return self.options[int(rng.integers(len(self.options)))]


def sample(space: Any, seed: int | None = None, rng: np.random.Generator | None = None) -> Any:
    """Returns a copy of space with every distribution replaced by a drawn value.

    Values are drawn in the order of the description (dicts keep insertion order), so the same
    description and seed always give the same settings.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    if isinstance(space, Distribution):
        return sample(space.draw(rng), rng=rng)
    if isinstance(space, dict):
        return {k: sample(v, rng=rng) for k, v in space.items()}
    if isinstance(space, (list, tuple)):
        return [sample(v, rng=rng) for v in space]
    return space
