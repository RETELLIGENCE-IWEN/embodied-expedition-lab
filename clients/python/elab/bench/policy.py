"""What a benchmark runs: anything with act(obs) -> action, or a plain function obs -> action.

    class MyPolicy:
        name = "my_policy"                      # recorded in the results (default: class name)
        def reset(self, seed: int): ...         # optional, start of each episode
        def act(self, obs): ...
        def describe(self) -> dict: ...         # optional: checkpoint path, hash, settings

The policy sees only the task's observation. It never gets the scenario (goal, start) or the
simulation handle from the runner.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import subprocess
import sys
from pathlib import Path
from typing import Any


class PolicyAdapter:
    """Gives functions and objects the same reset / act / describe."""

    def __init__(self, obj: Any, name: str | None = None, source: dict | None = None):
        self.obj = obj
        self.name = name or getattr(obj, "name", None) or getattr(obj, "__name__", None) or type(obj).__name__
        self.source = source or {}

    def reset(self, seed: int) -> None:
        fn = getattr(self.obj, "reset", None)
        if callable(fn) and not inspect.isclass(self.obj):
            try:
                fn(seed)
            except TypeError:
                fn()

    def act(self, obs: Any) -> Any:
        act = getattr(self.obj, "act", None)
        return act(obs) if callable(act) else self.obj(obs)

    def describe(self) -> dict:
        out = {"name": self.name, **self.source}
        fn = getattr(self.obj, "describe", None)
        if callable(fn):
            out.update(fn())
        return out


def as_policy(obj: Any, name: str | None = None) -> PolicyAdapter:
    return obj if isinstance(obj, PolicyAdapter) else PolicyAdapter(obj, name)


def load_object(spec: str) -> tuple[Any, dict]:
    """"path/to/file.py:attr" or "package.module:attr" -> (object, where it came from)."""
    target, _, attr = spec.rpartition(":")
    if not target or not attr:
        raise ValueError(f"expected FILE.py:NAME or MODULE:NAME, got {spec!r}")
    if target.endswith(".py") or "/" in target or "\\" in target:
        path = Path(target).resolve()
        mod_name = f"_elab_user_{abs(hash(str(path)))}"
        module_spec = importlib.util.spec_from_file_location(mod_name, path)
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[mod_name] = module
        module_spec.loader.exec_module(module)
        source = {"spec": spec, "file": str(path), **git_state(path.parent)}
    else:
        module = importlib.import_module(target)
        file = getattr(module, "__file__", None)
        source = {"spec": spec, **(git_state(Path(file).parent) if file else {})}
    obj = module
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj, source


def load_policy(spec: str, name: str | None = None) -> PolicyAdapter:
    """A policy from "file.py:NAME": a function, an object with act(), or a class (made with no
    arguments)."""
    obj, source = load_object(spec)
    if inspect.isclass(obj):
        obj = obj()
    return PolicyAdapter(obj, name or getattr(obj, "name", None) or spec.rpartition(":")[2], source)


def git_state(folder: Path) -> dict:
    """{"git_commit", "git_dirty"} of the repository holding `folder`, or {} outside git."""
    try:
        commit = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=10)
        if commit.returncode != 0:
            return {}
        dirty = subprocess.run(["git", "-C", str(folder), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10)
        return {"git_commit": commit.stdout.strip(), "git_dirty": bool(dirty.stdout.strip())}
    except (OSError, subprocess.SubprocessError):
        return {}
