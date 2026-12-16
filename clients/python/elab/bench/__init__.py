"""Benchmarks: fixed, versioned protocols run against a policy, with recorded, comparable results.

    from elab.bench import get, run_benchmark
    summary = run_benchmark(sim, get("go_to_point_hills"), my_policy, out="results")

Command line: python -m elab.bench --help
"""

from __future__ import annotations

from .aggregate import compare, load_run, summarize, summarize_run, wilson_interval
from .benchmark import Benchmark, BenchmarkError, make_scenarios, save_scenarios
from .policy import PolicyAdapter, as_policy, load_policy
from .runner import run_benchmark
from .suites import BUILTIN


def get(name: str) -> Benchmark:
    """A built-in benchmark by name, or one from "file.py:NAME" (a Benchmark or a function making one)."""
    if name in BUILTIN:
        return BUILTIN[name]()
    if ":" in name:
        from .policy import load_object
        obj, _ = load_object(name)
        return obj() if callable(obj) and not isinstance(obj, Benchmark) else obj
    raise KeyError(f"unknown benchmark {name!r}; built-in: {', '.join(BUILTIN)}")


__all__ = ["BUILTIN", "Benchmark", "BenchmarkError", "PolicyAdapter", "as_policy", "compare", "get", "load_policy",
           "load_run", "make_scenarios", "run_benchmark", "save_scenarios", "summarize", "summarize_run",
           "wilson_interval"]
