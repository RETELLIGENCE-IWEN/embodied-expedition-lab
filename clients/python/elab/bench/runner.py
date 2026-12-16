"""Runs a policy through a benchmark and writes the results.

    summary = run_benchmark(sim, get("go_to_point_hills"), rule_policy, out="results")

Result folder  <out>/<benchmark>-v<version>/<policy>-<YYYYmmdd-HHMMSS>/
    run.json        what ran where: benchmark, task, policy, lab and client versions, status
    episodes.jsonl  one line per episode, written as soon as it ends
    summary.json    aggregated scores, outcomes, metrics, per-scenario rows
    summary.md      the same as tables

A run that stops (Ctrl+C, lost connection) can be continued with resume=<folder>: finished
episodes are kept and only the rest are run. Episodes that fail are recorded by the world by
default (record="failures") and can be replayed there; episodes.jsonl names each recording and
lists the episode's events (new contacts, the end). With out=None nothing is written and the summary is
returned (evaluation inside a training loop).
"""

from __future__ import annotations

import datetime as _dt
import copy
import hashlib
import inspect
import json
import platform
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .. import __version__ as elab_version
from ..tasks.base import TaskEnv
from .aggregate import load_run, markdown, summarize
from .benchmark import Benchmark, BenchmarkError, level_name
from .policy import PolicyAdapter, as_policy, git_state

RUN_FORMAT = "elab-bench-run-1"


def policy_seed(bench: Benchmark, scenario_id: str, trial: int) -> int:
    """The seed given to policy.reset(): fixed per benchmark, scenario and trial."""
    h = hashlib.sha256(f"{bench.name}|{bench.version}|{scenario_id}|{trial}".encode()).digest()
    return int.from_bytes(h[:4], "little")


def preflight(sim: Any, bench: Benchmark) -> tuple[dict, Any]:
    """Checks that the running level fits the benchmark; returns (info, task)."""
    info = sim.info()
    if level_name(info) != bench.level:
        raise BenchmarkError(f"{bench.id} runs on {bench.level}, but {level_name(info) or 'no level'} is playing")
    task = bench.make_task()
    bench.check_task(task)
    robots = [r["name"] for r in info.get("robots", [])]
    robot = getattr(task, "robot", None)
    if robot is not None and robot not in robots:
        raise BenchmarkError(f"{bench.id} needs robot {robot}; the level has {', '.join(robots) or 'none'}")
    return info, task


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _manifest(bench: Benchmark, task: Any, policy: PolicyAdapter, info: dict, limit: int | None) -> dict:
    lab_git = git_state(Path(__file__).resolve().parent)
    gen = bench.scenario_set().get("generated") or {}
    return {
        "format": RUN_FORMAT,
        "benchmark": bench.describe(),
        "task": {"name": task.name, "version": task.version, "params": bench.task_params,
                 "control_dt": task.control_dt, "time_limit": task.time_limit},
        "policy": policy.describe(),
        "lab": {k: info.get(k) for k in ("api", "lab_version", "mujoco_version", "model_hash", "timestep")}
               | {"level": level_name(info)},
        "client": {"elab_version": elab_version, **lab_git, "python": platform.python_version(),
                   "numpy": np.__version__, "platform": platform.platform()},
        "scene_matches_scenarios": gen.get("model_hash") in (None, info.get("model_hash")),
        "command": sys.argv,
        "limit": limit,
        "started_at": _now(),
        "finished_at": None,
        "status": "running",
    }


def _identity(m: dict) -> tuple:
    b = m["benchmark"]
    return (b["name"], b["version"], b["scenario_hash"], b["trials"], json.dumps(m["task"]["params"], sort_keys=True),
            m["policy"]["name"], m["lab"].get("model_hash"), m.get("limit"), m.get("scenarios_filter"))


def _folder_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "policy"


RECORD_MODES = ("failures", "all", "none")


def run_benchmark(sim: Any, bench: Benchmark, policy: Any, out: str | Path | None = "results",
                  resume: str | Path | None = None, policy_name: str | None = None, limit: int | None = None,
                  scenarios: list[str] | None = None, record: str = "failures", record_every_n: int = 5,
                  pace: float | None = None, show_markers: bool = True,
                  progress: Callable[[str], None] | None = print) -> dict:
    """Runs every scenario x trial of `bench` with `policy` (function obs -> action, or an object
    with act(obs)); see the module docstring for the files. Returns the summary.

    sim                 a connected Client, or a list of them (several worlds of the same level,
                        see elab.launch): the episodes are shared out and run side by side; the
                        results are the same as in one world (each episode is deterministic)
    limit / scenarios   run only the first N episodes / these scenario ids (the run is partial)
    record              "failures" (default) keeps a recording of every episode that did not
                        succeed, "all" keeps every one, "none" records nothing. Recordings are
                        made by the world (Saved/ELabRecordings/bench/<benchmark>/<run>/<scenario>_<trial>),
                        hold the episode (outcome, markers, contacts, end) and replay in its level.
    record_every_n      physics steps per recorded row (5 = 100 Hz)
    pace                1.0 runs at real time (to watch), 2.0 twice as fast; None as fast as possible
    """
    if record not in RECORD_MODES:
        raise ValueError(f"record must be one of {RECORD_MODES}")
    sims = list(sim) if isinstance(sim, (list, tuple)) else [sim]
    policy = as_policy(policy, policy_name)
    checked = [preflight(s, bench) for s in sims]
    info, task = checked[0]
    scenes = {c[0].get("model_hash") for c in checked}
    if len(scenes) > 1:
        raise BenchmarkError(f"the worlds run different scenes (model hashes {sorted(map(str, scenes))})")
    manifest = _manifest(bench, task, policy, info, limit)
    manifest["scenarios_filter"] = list(scenarios) if scenarios else None
    manifest["record"] = {"mode": record, "every_n": record_every_n}
    manifest["worlds"] = len(sims)
    say = progress or (lambda _msg: None)
    if not manifest["scene_matches_scenarios"]:
        say(f"warning: the scene differs from the one {bench.id}'s scenarios were drawn on "
            f"(model hash {info.get('model_hash')})")

    jobs = [(s, t) for s in bench.load_scenarios() for t in range(bench.trials)]
    expected = len(jobs)
    if scenarios:
        unknown = set(scenarios) - {s["id"] for s, _ in jobs}
        if unknown:
            raise BenchmarkError(f"{bench.id} has no scenario {', '.join(sorted(unknown))}")
        jobs = [(s, t) for s, t in jobs if s["id"] in scenarios]
    if limit is not None:
        jobs = jobs[:limit]
    partial = limit is not None or bool(scenarios)
    order = {(s["id"], t): i for i, (s, t) in enumerate(jobs)}

    folder: Path | None = None
    episodes: list[dict] = []
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{_folder_name(policy.name)}-{stamp}"
    if resume is not None:
        folder = Path(resume)
        old, episodes = load_run(folder)
        if _identity(old) != _identity(manifest):
            raise BenchmarkError(f"{folder} was a different run (benchmark, scenarios, task, policy, scene or limit); "
                                 "start a new one instead")
        manifest["started_at"] = old["started_at"]
        manifest["resumed_at"] = old.get("resumed_at", []) + [_now()]
        run_name = folder.name
        say(f"resuming {folder}: {len(episodes)} of {len(jobs)} episodes done")
    elif out is not None:
        folder = Path(out) / bench.id / run_name
        folder.mkdir(parents=True, exist_ok=False)
    manifest["recordings"] = f"bench/{bench.id}/{run_name}" if record != "none" else None
    done = {(e["scenario_id"], e["trial"]) for e in episodes}
    todo = [(i, sc, trial) for i, (sc, trial) in enumerate(jobs) if (sc["id"], trial) not in done]

    def write_manifest() -> None:
        if folder is not None:
            (folder / "run.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")

    def finish() -> dict:
        episodes.sort(key=lambda e: order.get((e["scenario_id"], e["trial"]), len(order)))
        summary = summarize(episodes, bench.primary, bench.secondary, expected=expected)
        if folder is not None:
            (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
            (folder / "summary.md").write_text(markdown(manifest, summary), encoding="utf-8")
        return summary

    write_manifest()
    # One runner per world, each with its own task, metrics and (for stateful policies) policy copy.
    runners = [_WorldRunner(s, k, bench, policy if k == 0 else _copy_policy(policy), show_markers, record,
                            record_every_n, pace, manifest["recordings"], run_name) for k, s in enumerate(sims)]
    log = open(folder / "episodes.jsonl", "a", encoding="utf-8") if folder is not None else None
    lock = threading.Lock()
    queue = list(reversed(todo))
    failure: list[BaseException] = []
    stop = threading.Event()

    def work(runner: "_WorldRunner") -> None:
        while not stop.is_set():
            with lock:
                if not queue:
                    return
                i, sc, trial = queue.pop()
            try:
                line = runner.episode(sc, trial)
            except BaseException as e:            # noqa: BLE001 - handed to the main thread
                with lock:
                    failure.append(e)
                stop.set()
                return
            with lock:
                episodes.append(line)
                if log is not None:
                    log.write(json.dumps(line) + "\n")
                    log.flush()
                where = f" (world {runner.index})" if len(runners) > 1 else ""
                say(f"[{i + 1}/{len(jobs)}] {sc['id']}#{trial}: {line['outcome']:7s} {line['reason']:14s} "
                    f"{line['sim_time']:6.2f} s{where}" + (f"  -> {line['recording']}" if line["recording"] else ""))

    try:
        if len(runners) == 1:
            work(runners[0])
        else:
            threads = [threading.Thread(target=work, args=(r,), daemon=True) for r in runners]
            for th in threads:
                th.start()
            while any(th.is_alive() for th in threads):
                for th in threads:
                    th.join(timeout=0.2)
        if failure:
            raise failure[0]
        manifest["status"] = "partial" if partial else "complete"
    except KeyboardInterrupt:
        stop.set()
        manifest["status"] = "interrupted"
        say("interrupted; continue with resume=" + str(folder))
        raise
    except BaseException:
        stop.set()
        manifest["status"] = "failed"
        raise
    finally:
        manifest["finished_at"] = _now()
        for r in runners:
            r.close()
        if log is not None:
            log.close()
        write_manifest()
        summary = finish()
    if folder is not None:
        say(f"results: {folder}")
    summary["folder"] = str(folder) if folder is not None else None
    return summary


def _copy_policy(policy: PolicyAdapter) -> PolicyAdapter:
    """A stateful policy object gets its own copy per world; plain functions are shared."""
    if inspect.isfunction(policy.obj) or inspect.ismethod(policy.obj) or not hasattr(policy.obj, "act"):
        return policy
    try:
        return PolicyAdapter(copy.deepcopy(policy.obj), policy.name, policy.source)
    except Exception:                         # noqa: BLE001 - e.g. holds a lock or a device handle
        return policy


class _WorldRunner:
    """Runs episodes in one world: reset (recorded), the policy loop, events, the record line."""

    def __init__(self, sim: Any, index: int, bench: Benchmark, policy: PolicyAdapter, show_markers: bool,
                 record: str, record_every_n: int, pace: float | None, recordings: str | None, run_name: str):
        self.sim, self.index, self.bench, self.policy = sim, index, bench, policy
        self.record, self.record_every_n, self.pace = record, record_every_n, pace
        self.recordings, self.run_name = recordings, run_name
        self.task = bench.make_task()
        self.env = TaskEnv(sim, self.task, reward=None, metrics=bench.make_metrics(self.task), show_markers=show_markers)
        if self.env.level is None:
            self.env.level = self.env._read_level()   # before recording starts: only the episode's own reset is recorded
        self.contact_force = float(getattr(self.task, "collision_force", 20.0))
        self.recording = False

    def episode(self, sc: dict, trial: int) -> dict:
        task, env, sim, policy = self.task, self.env, self.sim, self.policy
        seed = policy_seed(self.bench, sc["id"], trial)
        if self.record != "none":
            sim.record_start(every_n=self.record_every_n, cameras=False, name=f"{self.recordings}/{sc['id']}_{trial}")
            self.recording = True
        obs, _ = env.reset(seed=sc["seed"], scenario=sc["scenario"])
        policy.reset(seed)
        events: list[dict] = []
        touching: set = set()
        wall0 = time.perf_counter()
        while True:
            obs, _, terminated, truncated, step_info = env.step(policy.act(obs))
            ctx = env.ctx
            if task.robot is not None:
                now = {}
                for c in ctx.robot_interval().get("contacts", []):
                    if c["max_force"] >= self.contact_force:
                        now[c["with"]] = c["max_force"]
                for other in sorted(set(now) - touching):
                    events.append({"t": ctx.t, "kind": "contact", "label": f"{other} {now[other]:.0f} N"})
                touching = set(now)
            if self.pace:
                ahead = ctx.t / self.pace - (time.perf_counter() - wall0)
                if ahead > 0:
                    time.sleep(ahead)
            if terminated or truncated:
                break
        r = step_info["episode"]
        events.append({"t": r.sim_time, "kind": "end", "label": r.reason})
        rec_path = None
        if self.recording:
            keep = self.record == "all" or r.outcome != "success"
            episode = {"task": task.name, "task_version": task.version, "benchmark": self.bench.id, "run": self.run_name,
                       "scenario_id": sc["id"], "trial": trial, "scenario": sc["scenario"], "policy": policy.name,
                       "outcome": r.outcome, "reason": r.reason, "end_time": r.sim_time,
                       "metrics": r.to_dict()["metrics"], "markers": task.markers(sc["scenario"]), "events": events}
            full = sim.record_stop(discard=not keep, episode=episode)
            self.recording = False
            rec_path = _relative_recording(full) if keep else None
        line = {"scenario_id": sc["id"], "trial": trial, "policy_seed": seed, **r.to_dict(), "events": events,
                "recording": rec_path, "world": self.index}
        line.pop("total_reward", None)
        return line

    def close(self) -> None:
        if self.recording:
            try:
                self.sim.record_stop(discard=True)          # the unfinished episode
            except Exception:                              # noqa: BLE001
                pass
            self.recording = False
        self.env.close()


def _relative_recording(full: str) -> str:
    """A recording folder relative to Saved/ELabRecordings (what replay_start takes)."""
    norm = full.replace("\\", "/")
    marker = "/ELabRecordings/"
    return norm.split(marker, 1)[1] if marker in norm else norm
