"""python -m elab.bench list | run | summarize | compare | failures | replay | clean-recordings | make-scenarios"""

from __future__ import annotations

import argparse
import sys

from .. import connect
from ..launch import ports_from
from .benchmark import level_name
from . import (BUILTIN, compare, get, load_policy, load_run, make_scenarios, run_benchmark, save_scenarios,
               summarize_run)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m elab.bench")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=None)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="built-in benchmarks")

    r = sub.add_parser("run", help="run a policy through a benchmark (the level must be playing)")
    r.add_argument("benchmark", help="built-in name or FILE.py:NAME")
    r.add_argument("--policy", required=True, help="FILE.py:NAME or MODULE:NAME (function, object or class)")
    r.add_argument("--name", default=None, help="policy name in the results (default: NAME)")
    r.add_argument("--out", default="results")
    r.add_argument("--resume", default=None, help="continue the run in this folder")
    r.add_argument("--limit", type=int, default=None, help="only the first N episodes (marked partial)")
    r.add_argument("--no-markers", action="store_true", help="don't show the goal in the viewport")
    r.add_argument("--scenarios", default=None, help="only these scenario ids, comma separated (marked partial)")
    r.add_argument("--record", choices=["failures", "all", "none"], default="failures",
                   help="which episodes the world keeps recordings of (default: failures)")
    r.add_argument("--record-every", type=int, default=5, help="physics steps per recorded row (5 = 100 Hz)")
    r.add_argument("--pace", type=float, default=None, help="1 = real time (to watch), 2 = twice as fast")
    r.add_argument("--worlds", default=None, help="run in several worlds side by side: ports, e.g. 7600-7603 "
                                                  "(see python -m elab.launch)")

    f = sub.add_parser("failures", help="episodes of a run that did not succeed, with their recordings")
    f.add_argument("run")

    rp = sub.add_parser("replay", help="play an episode's recording in the playing level")
    rp.add_argument("run")
    rp.add_argument("scenario", nargs="?", default=None, help="scenario id (default: the first failure)")
    rp.add_argument("--trial", type=int, default=0)
    rp.add_argument("--before", type=float, default=3.0, help="start this many seconds before the end")
    rp.add_argument("--from-start", action="store_true")
    rp.add_argument("--paused", action="store_true")

    cr = sub.add_parser("clean-recordings", help="delete the recordings a run left in the world")
    cr.add_argument("run")

    s = sub.add_parser("summarize", help="recompute summary.json / summary.md of run folders")
    s.add_argument("runs", nargs="+")

    c = sub.add_parser("compare", help="table of runs of the same benchmark")
    c.add_argument("runs", nargs="+")
    c.add_argument("--force", action="store_true", help="compare even different benchmarks or scenario sets")

    m = sub.add_parser("make-scenarios", help="draw a scenario file for a benchmark from the playing level")
    m.add_argument("benchmark")
    m.add_argument("--count", type=int, default=50)
    m.add_argument("--seed", type=int, default=100_000)
    m.add_argument("--out", required=True)

    a = p.parse_args(argv)

    def sim():
        return connect(a.host, a.port) if a.port else connect(a.host)

    if a.cmd == "list":
        for name, make in BUILTIN.items():
            b = make()
            print(f"{name}  v{b.version}  {b.level}  {len(b.load_scenarios())} scenarios x {b.trials}\n    {b.description}")
    elif a.cmd == "run":
        bench = get(a.benchmark)
        policy = load_policy(a.policy, a.name)
        sims = [connect(a.host, p) for p in ports_from(a.worlds)] if a.worlds else [sim()]
        try:
            summary = run_benchmark(sims if len(sims) > 1 else sims[0], bench, policy, out=a.out, resume=a.resume,
                                    limit=a.limit, scenarios=a.scenarios.split(",") if a.scenarios else None,
                                    record=a.record, record_every_n=a.record_every, pace=a.pace,
                                    show_markers=not a.no_markers)
        finally:
            for s in sims:
                s.close()
        lo, hi = summary["success_rate_ci95"]
        print(f"{bench.id} / {policy.name}: " + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
                                                         for k, v in summary["scores"].items())
              + f"  (success 95% CI {lo:.2f}-{hi:.2f})")
    elif a.cmd == "summarize":
        for run in a.runs:
            summarize_run(run)
            print(f"{run}: summary.json, summary.md")
    elif a.cmd == "compare":
        try:
            print(compare(a.runs, force=a.force), end="")
        except ValueError as e:
            print(e, file=sys.stderr)
            return 1
    elif a.cmd == "failures":
        _, episodes = load_run(a.run)
        failed = [e for e in episodes if e["outcome"] != "success"]
        print(f"{len(failed)} of {len(episodes)} episodes did not succeed")
        for e in failed:
            print(f"  {e['scenario_id']}#{e['trial']}  {e['reason']:14s} {e['sim_time']:6.2f} s  "
                  f"{e.get('recording') or '(not recorded)'}")
    elif a.cmd == "replay":
        _, episodes = load_run(a.run)
        if a.scenario is None:
            pick = [e for e in episodes if e["outcome"] != "success" and e.get("recording")]
        else:
            pick = [e for e in episodes if e["scenario_id"] == a.scenario and e["trial"] == a.trial]
        if not pick or not pick[0].get("recording"):
            print("no recording for that episode (run it again with --scenarios ID --record all)", file=sys.stderr)
            return 1
        e = pick[0]
        with sim() as s:
            out = s.replay(e["recording"], before_end=None if a.from_start else a.before, paused=a.paused or None)
        print(f"replaying {e['scenario_id']}#{e['trial']} ({e['reason']}) from {out['time']:.1f} of {out['duration']:.1f} s; "
              "J in the viewport jumps back to 3 s before the end")
    elif a.cmd == "clean-recordings":
        _, episodes = load_run(a.run)
        paths = [e["recording"] for e in episodes if e.get("recording")]
        gone = 0
        with sim() as s:
            for p in paths:
                try:
                    gone += bool(s.call("delete_recording", folder=p).get("deleted"))
                except Exception as err:          # already deleted, or another world
                    print(f"  {p}: {err}", file=sys.stderr)
        print(f"deleted {gone} of {len(paths)} recordings")
    elif a.cmd == "make-scenarios":
        bench = get(a.benchmark)
        with sim() as s:
            playing = level_name(s.info())
            if playing != bench.level:
                print(f"{bench.id} is for {bench.level}, but {playing or 'no level'} is playing", file=sys.stderr)
                return 1
            data = make_scenarios(s, bench.make_task(), a.count, a.seed, {"benchmark": bench.id})
        save_scenarios(data, a.out)
        print(f"{a.count} scenarios -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
