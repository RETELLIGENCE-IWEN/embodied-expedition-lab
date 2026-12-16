"""Built-in benchmarks. Each entry makes a Benchmark; its scenario file sits in this folder."""

from __future__ import annotations

from pathlib import Path

from ...tasks.go_to_point import GoToPoint
from ..benchmark import Benchmark

HERE = Path(__file__).resolve().parent


def go_to_point_hills() -> Benchmark:
    return Benchmark(
        name="go_to_point_hills", version=1, level="ELab_Hills",
        description="Rover drives to a point 3-8 m away on the hills and stays there for 2 s; "
                    "friction 0.6-1.2; the Go2s and the buggy stand where the level puts them.",
        task=GoToPoint, task_params={"robot": "Rover"},
        scenarios="go_to_point_hills_v1.json", source_dir=HERE, trials=1,
        primary="success_rate", secondary=["path_efficiency", "time_to_success_s:median"])


BUILTIN = {"go_to_point_hills": go_to_point_hills}
