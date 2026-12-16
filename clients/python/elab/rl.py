"""Training-library adapters: a task as a gym / gymnasium environment.

No training library is a dependency of elab. The environment class is built when it is first
asked for, on top of whichever API is installed:

    api="gymnasium"   gymnasium (any version)                   reset -> (obs, info), step -> 5 values
    api="gym"         gym; 0.26+ like gymnasium, 0.25 and older the classic API:
                                                                reset -> obs, step -> (obs, reward, done, info)
    api="auto"        gymnasium if installed, else gym (default)

One configuration dict describes the environment, so the same values work in a config file, with
RLlib's register_env and with gym(nasium).make:

    env = elab.rl.make_env({"task": "go_to_point", "task_params": {"robot": "Rover"}})
    register_env("elab", lambda cfg: elab.rl.make_env(cfg))            # RLlib
    elab.rl.register(); env = gymnasium.make("elab/GoToPoint-v1")     # gym(nasium).make

Configuration (all optional)
    task          built-in name ("go_to_point") or "module:Class" / "path/file.py:Class"
    task_params   keyword arguments for the task
    reward        "default" (the task's default_reward), None, or "module:function" returning one
    host, port    the world's API address (port default 7600)
    port_per_worker  one world per environment: RLlib rollout worker w (1, 2, ...) with
                  envs_per_worker environments uses ports port + (w - 1) * envs_per_worker +
                  vector_index (see python -m elab.launch)
    seed          seeds the episode sequence (like reset(seed=...) on the first reset)
    scenario      a fixed scenario for every episode (instead of sampling one)
    show_markers  draw the goal in the viewport (default True)
    render_mode   None or "rgb_array" (frames of render_camera, e.g. "Rover.front")
    api           "auto" | "gymnasium" | "gym"

info: "reward_terms" every step; at the end of an episode "is_success", "outcome", "reason" and
"elab_episode" (the EpisodeResult as a dict); the classic API also sets "TimeLimit.truncated".
Each episode gets its own seed, drawn from the seeded sequence and recorded by the world's reset,
so a single episode can be replayed.
"""

from __future__ import annotations

import functools
import importlib
from typing import Any, Optional

import numpy as np

from .client import DEFAULT_PORT, Client
from .tasks.base import Box, Reward, Task, TaskEnv

TASKS = {"go_to_point": "elab.tasks.go_to_point:GoToPoint"}
GYM_IDS = {"elab/GoToPoint-v1": {"task": "go_to_point"}}


# --- the library-free part ---------------------------------------------------------------------

class _Core:
    """Owns the connection and the TaskEnv; the API classes below only reshape its results."""

    def _setup(self, config: Any) -> None:
        cfg = dict(config or {})
        self.config = cfg
        port = int(cfg.get("port") or DEFAULT_PORT)
        if cfg.get("port_per_worker"):
            port += worker_port_offset(config, int(cfg.get("envs_per_worker") or 1))
        self.task = resolve_task(cfg.get("task", "go_to_point"), cfg.get("task_params") or {})
        reward = cfg.get("reward", "default")
        if reward == "default":
            reward = self.task.default_reward()
        elif isinstance(reward, str):
            reward = _load(reward)()
        self.reward = reward
        self.sim = Client(cfg.get("host") or "127.0.0.1", port)
        self.env = TaskEnv(self.sim, self.task, reward=reward, show_markers=bool(cfg.get("show_markers", True)))
        self.render_mode = cfg.get("render_mode")
        self.render_camera = cfg.get("render_camera")
        self.fixed_scenario = cfg.get("scenario")
        self._rng = np.random.default_rng(cfg.get("seed"))
        self._closed = False

    def _seed(self, seed: Optional[int]) -> None:
        self._rng = np.random.default_rng(seed)

    def _reset(self, options: Optional[dict]) -> tuple[Any, dict]:
        scenario = (options or {}).get("scenario", self.fixed_scenario)
        episode_seed = int(self._rng.integers(0, 2**31 - 1))
        obs, info = self.env.reset(seed=episode_seed, scenario=scenario)
        info = dict(info, episode_seed=episode_seed)
        return _obs(obs), info

    def _step(self, action: Any) -> tuple[Any, float, bool, bool, dict]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        result = info.pop("episode", None)
        if result is not None:
            info.update(is_success=result.outcome == "success", outcome=result.outcome, reason=result.reason,
                        elab_episode=result.to_dict())
        return _obs(obs), float(reward), bool(terminated), bool(truncated), info

    def _render(self) -> Optional[np.ndarray]:
        if self.render_mode != "rgb_array":
            return None
        camera = self.render_camera or (self.task.cameras[0] if self.task.cameras else None)
        if camera is None:
            raise ValueError("render_mode 'rgb_array' needs render_camera, e.g. 'Rover.front'")
        return self.sim.images([camera])[camera]["rgb"]

    def _close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        self.env.close()
        self.sim.close()


def _obs(obs: Any) -> Any:
    if isinstance(obs, dict):
        return {k: np.asarray(v) for k, v in obs.items()}
    return np.asarray(obs, dtype=np.float32) if obs is not None else obs


def _space(spaces: Any, s: Any) -> Any:
    if isinstance(s, dict):
        return spaces.Dict({k: _space(spaces, v) for k, v in s.items()})
    if isinstance(s, Box):
        dtype = np.dtype(s.dtype)
        if np.issubdtype(dtype, np.integer):
            return spaces.Box(low=s.low.astype(dtype), high=s.high.astype(dtype), dtype=dtype)
        return spaces.Box(low=s.low, high=s.high, dtype=dtype)
    raise TypeError(f"cannot turn {type(s).__name__} into a space; tasks describe spaces with elab.tasks.Box")


# --- API classes, built on first use ------------------------------------------------------------

_CLASSES: dict = {}


def _library(api: str) -> tuple[Any, bool]:
    """(module, new_api) for "auto" | "gymnasium" | "gym"."""
    if api not in ("auto", "gymnasium", "gym"):
        raise ValueError(f"api must be 'auto', 'gymnasium' or 'gym', not {api!r}")
    if api in ("auto", "gymnasium"):
        try:
            return importlib.import_module("gymnasium"), True
        except ImportError:
            if api == "gymnasium":
                raise ImportError("api='gymnasium' needs the gymnasium package") from None
    try:
        gym = importlib.import_module("gym")
    except ImportError:
        raise ImportError("elab.rl needs gymnasium or gym; install the one your training library uses") from None
    major, minor = (int(p) for p in gym.__version__.split(".")[:2])
    return gym, (major, minor) >= (0, 26)


def env_class(api: str = "auto") -> type:
    lib, new_api = _library(api)
    key = (lib.__name__, new_api)
    if key not in _CLASSES:
        _CLASSES[key] = _build_new(lib) if new_api else _build_classic(lib)
    return _CLASSES[key]


def _build_new(lib: Any) -> type:
    class ELabEnv(_Core, lib.Env):
        """gymnasium / gym 0.26+ API."""
        metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

        def __init__(self, config: Any = None, **kwargs: Any):
            self._setup(_merge(config, kwargs))
            self.observation_space = _space(lib.spaces, self.task.observation_space())
            self.action_space = _space(lib.spaces, self.task.action_space())

        def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
            super().reset(seed=seed)
            if seed is not None:
                self._seed(seed)
            return self._reset(options)

        def step(self, action: Any):
            return self._step(action)

        def render(self):
            return self._render()

        def close(self) -> None:
            self._close()

    ELabEnv.__module__ = __name__
    ELabEnv.__qualname__ = "ELabEnv"
    return ELabEnv


def _build_classic(lib: Any) -> type:
    class ELabClassicEnv(_Core, lib.Env):
        """gym 0.25 and older: reset -> obs, step -> (obs, reward, done, info)."""
        metadata = {"render.modes": ["rgb_array"], "render_modes": ["rgb_array"], "render_fps": 20}

        def __init__(self, config: Any = None, **kwargs: Any):
            self._setup(_merge(config, kwargs))
            self.observation_space = _space(lib.spaces, self.task.observation_space())
            self.action_space = _space(lib.spaces, self.task.action_space())

        def seed(self, seed: Optional[int] = None):
            self._seed(seed)
            return [seed]

        def reset(self, *, seed: Optional[int] = None, return_info: bool = False, options: Optional[dict] = None):
            if seed is not None:
                self._seed(seed)
            obs, info = self._reset(options)
            return (obs, info) if return_info else obs

        def step(self, action: Any):
            obs, reward, terminated, truncated, info = self._step(action)
            if truncated:
                info["TimeLimit.truncated"] = True
            return obs, reward, terminated or truncated, info

        def render(self, mode: str = "rgb_array"):
            return self._render()

        def close(self) -> None:
            self._close()

    ELabClassicEnv.__module__ = __name__
    ELabClassicEnv.__qualname__ = "ELabClassicEnv"
    return ELabClassicEnv


def _merge(config: Any, kwargs: dict) -> Any:
    if not kwargs:
        return config
    merged = dict(config or {}, **kwargs)
    if hasattr(config, "worker_index"):                # keep RLlib's EnvContext field
        merged = _WithWorker(merged, config.worker_index)
    return merged


class _WithWorker(dict):
    def __init__(self, values: dict, worker_index: int):
        super().__init__(values)
        self.worker_index = worker_index


# --- public helpers --------------------------------------------------------------------------------

def make_env(config: Any = None, **kwargs: Any) -> Any:
    """An environment for the configuration (see the module docstring), using config["api"]."""
    api = dict(config or {}, **kwargs).get("api", "auto")
    return env_class(api)(config, **kwargs)


def worker_port_offset(config: Any, envs_per_worker: int = 1) -> int:
    """Which world an RLlib environment uses: remote workers count from 1 (the local worker 0,
    used when there are no remote workers, shares the first world)."""
    worker = int(getattr(config, "worker_index", 0) or 0)
    vector = int(getattr(config, "vector_index", 0) or 0)
    return max(worker - 1, 0) * envs_per_worker + vector


def env_fns(config: Any, ports: list[int]) -> list:
    """One environment maker per world, for vector environments that run each in its own process:
        gymnasium.vector.AsyncVectorEnv(elab.rl.env_fns(cfg, [7600, 7601]))
        stable_baselines3.common.vec_env.SubprocVecEnv(elab.rl.env_fns(cfg, ports))"""
    base = dict(config or {})
    return [functools.partial(make_env, dict(base, port=p, port_per_worker=False)) for p in ports]


def make_gymnasium_env(**kwargs: Any) -> Any:
    return env_class("gymnasium")(kwargs)


def make_gym_env(**kwargs: Any) -> Any:
    return env_class("gym")(kwargs)


def register() -> list[str]:
    """Registers elab/GoToPoint-v1 (and future built-ins) with gymnasium and/or gym, whichever
    are installed. No max_episode_steps: tasks end their episodes themselves."""
    done = []
    for name, entry in (("gymnasium", "elab.rl:make_gymnasium_env"), ("gym", "elab.rl:make_gym_env")):
        try:
            lib = importlib.import_module(name)
        except ImportError:
            continue
        registry = lib.envs.registry
        known = getattr(registry, "env_specs", registry)  # gym <= 0.25 keeps a registry object
        for env_id, kwargs in GYM_IDS.items():
            if env_id not in known:
                lib.register(id=env_id, entry_point=entry, kwargs=dict(kwargs))
        done.append(name)
    return done


def resolve_task(task: Any, params: Optional[dict] = None) -> Task:
    """A Task from an instance, a class, a built-in name or "module:Class" / "file.py:Class"."""
    if isinstance(task, Task):
        return task
    if isinstance(task, str):
        task = _load(TASKS.get(task, task))
    return task(**(params or {}))


def _load(spec: str) -> Any:
    from .bench.policy import load_object
    return load_object(spec)[0]


def policy_from(fn: Any, name: str, **describe: Any) -> Any:
    """Wraps a trained model's action function for run_benchmark, with what to record about it:
        policy_from(lambda obs: model.predict(obs, deterministic=True)[0], "ppo_v1", checkpoint=path)"""
    from .bench.policy import PolicyAdapter
    return PolicyAdapter(fn, name, describe)
