"""Benchmark definitions and their fixed scenario lists.

A Benchmark is a fixed, versioned protocol: a task with fixed parameters, a level, a frozen list
of scenarios, the number of trials, the metrics and how results are aggregated. Changing any of
these makes a new benchmark name or version.

Scenarios are stored as data (a JSON file next to the definition), not regenerated from the
task's sampler, so later changes to the sampler cannot change the benchmark. make_scenarios()
draws them once from a running level.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..tasks.base import LevelInfo, Metric, Task


class BenchmarkError(RuntimeError):
    """The benchmark cannot run here (wrong level, missing robot, mismatched versions...)."""


@dataclass
class Benchmark:
    name: str
    version: int
    level: str                                   # map name, e.g. "ELab_Hills"
    task: Callable[..., Task]                    # task class (or factory)
    task_params: dict = field(default_factory=dict)
    scenarios: str | Path | list[dict] = ""      # scenario file (relative to source_dir) or the list itself
    trials: int = 1                              # runs per scenario (>1 only matters for stochastic policies)
    metrics: Callable[[Task], list[Metric]] | None = None   # None: the task's default metrics
    primary: str = "success_rate"
    secondary: list[str] = field(default_factory=list)       # "metric" (mean) or "metric:median" etc.
    description: str = ""
    source_dir: str | Path | None = None         # where a relative scenario file is looked up

    _loaded: dict | None = field(default=None, init=False, repr=False)

    @property
    def id(self) -> str:
        return f"{self.name}-v{self.version}"

    def make_task(self) -> Task:
        return self.task(**self.task_params)

    def make_metrics(self, task: Task) -> list[Metric]:
        return self.metrics(task) if self.metrics is not None else task.default_metrics()

    # --- scenarios ---------------------------------------------------------------------------

    def scenario_path(self) -> Path | None:
        if isinstance(self.scenarios, (str, Path)) and str(self.scenarios):
            p = Path(self.scenarios)
            if not p.is_absolute() and self.source_dir is not None:
                p = Path(self.source_dir) / p
            return p
        return None

    def scenario_set(self) -> dict:
        """{"task", "task_version", "generated", "scenarios": [{"id", "seed", "scenario"}]}."""
        if self._loaded is None:
            path = self.scenario_path()
            if path is not None:
                data = json.loads(path.read_text(encoding="utf-8"))
            else:
                data = {"scenarios": list(self.scenarios)}
            for i, s in enumerate(data["scenarios"]):
                if "scenario" not in s:
                    data["scenarios"][i] = {"id": f"s{i:03d}", "seed": None, "scenario": s}
            ids = [s["id"] for s in data["scenarios"]]
            if len(set(ids)) != len(ids):
                raise BenchmarkError(f"{self.id}: scenario ids are not unique")
            self._loaded = data
        return self._loaded

    def load_scenarios(self) -> list[dict]:
        return self.scenario_set()["scenarios"]

    def scenario_hash(self) -> str:
        return canonical_hash(self.load_scenarios())

    def check_task(self, task: Task) -> None:
        data = self.scenario_set()
        if data.get("task") not in (None, task.name):
            raise BenchmarkError(f"{self.id}: scenarios are for task {data['task']}, not {task.name}")
        if data.get("task_version") not in (None, task.version):
            raise BenchmarkError(f"{self.id}: scenarios are for {task.name} v{data['task_version']}, "
                                 f"the installed task is v{task.version}")

    def describe(self) -> dict:
        path = self.scenario_path()
        return {"name": self.name, "version": self.version, "id": self.id, "description": self.description,
                "level": self.level, "trials": self.trials, "scenario_file": path.name if path else None,
                "scenario_count": len(self.load_scenarios()), "scenario_hash": self.scenario_hash(),
                "scenario_generation": self.scenario_set().get("generated"),
                "primary": self.primary, "secondary": list(self.secondary)}


def canonical_hash(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def level_name(info: dict) -> str:
    """The map name without the editor's PIE prefix (UEDPIE_0_ELab_Hills -> ELab_Hills)."""
    return re.sub(r"^UEDPIE_\d+_", "", str(info.get("level", "")))


def read_level(sim: Any, info: dict | None = None) -> LevelInfo:
    """Resets the level to its start and reads where the robots are (as TaskEnv does)."""
    info = info or sim.info()
    start = sim.reset()
    robots = {name: np.asarray(r["root"]["pos"], dtype=float) for name, r in start["robots"].items()}
    return LevelInfo(info=info, robot_start=robots)


def make_scenarios(sim: Any, task: Task, count: int, seed: int = 100_000, provenance: dict | None = None) -> dict:
    """Draws `count` scenarios from the task's sampler on the running level, seeds seed..seed+count-1
    (default 100000 and up, away from the small seeds training scripts tend to use).
    Returns the scenario-file content; save it with save_scenarios()."""
    info = sim.info()
    level = read_level(sim, info)
    scenarios = []
    for i in range(count):
        s = seed + i
        scenario = _rounded(task.sample_scenario(np.random.default_rng(s), level))
        scenarios.append({"id": f"s{i:03d}", "seed": s, "scenario": scenario})
    generated = {"level": level_name(info), "seed": seed, "count": count, "model_hash": info.get("model_hash"),
                 "lab_version": info.get("lab_version"), "task_params": _task_params(task)}
    generated.update(provenance or {})
    return {"task": task.name, "task_version": task.version, "generated": generated, "scenarios": scenarios}


def save_scenarios(data: dict, path: str | Path) -> None:
    """Writes a scenario file: the header indented, one scenario per line."""
    head = {k: v for k, v in data.items() if k != "scenarios"}
    text = json.dumps(head, indent=1)[:-2]
    rows = ",\n".join("  " + json.dumps(s) for s in data["scenarios"])
    Path(path).write_text(text + ',\n "scenarios": [\n' + rows + "\n ]\n}\n", encoding="utf-8")


def _rounded(value: Any, digits: int = 4) -> Any:
    """Floats to `digits` decimals (0.1 mm, 0.0001 deg) so scenario files stay readable."""
    if isinstance(value, dict):
        return {k: _rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(v, digits) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits)
    return value


def _task_params(task: Task) -> dict:
    out = {}
    for k, v in vars(task).items():
        if k.startswith("_"):
            continue
        out[k] = list(v) if isinstance(v, tuple) else v
    return out
