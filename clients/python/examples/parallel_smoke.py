"""Starts several packaged worlds, checks that they agree and measures how fast they run together.

    python examples/parallel_smoke.py --app Builds/Linux --worlds 4 [--no-rendering]

1. starts N headless worlds of ELab_Hills (python -m elab.launch does the same from the shell)
2. runs the first 8 episodes of go_to_point_hills in every world and checks that all worlds give
   the same results (they must: each episode is deterministic)
3. steps all worlds at once for a few seconds: control steps per second in total, with and
   without a camera frame (Rover.front) every step
4. stops the worlds
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import elab
from elab.bench import get, run_benchmark
from elab.launch import Worlds
from go_to_point_rule import rule_policy


def throughput(ports: list[int], seconds: float, camera: str | None) -> float:
    counts = [0] * len(ports)

    def run(i: int, port: int) -> None:
        with elab.connect(port=port) as sim:
            sim.set_mode("external")
            sim.reset()
            end = time.perf_counter() + seconds
            while time.perf_counter() < end:
                sim.step(n=25, cameras=[camera] if camera else None)
                counts[i] += 1
            sim.set_mode("realtime")

    threads = [threading.Thread(target=run, args=(i, p)) for i, p in enumerate(ports)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return sum(counts) / seconds


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--app", required=True, help="packaged build folder, e.g. Builds/Linux")
    p.add_argument("--worlds", type=int, default=2)
    p.add_argument("--base-port", type=int, default=7600)
    p.add_argument("--no-rendering", action="store_true")
    p.add_argument("--seconds", type=float, default=5.0)
    a = p.parse_args()

    bench = get("go_to_point_hills")
    with Worlds(a.worlds, a.app, "ELab_Hills", a.base_port, rendering=not a.no_rendering) as worlds:
        results = []
        for port in worlds.ports:
            with elab.connect(port=port) as sim:
                s = run_benchmark(sim, bench, rule_policy, out=None, limit=8, record="none", progress=None)
            results.append([row["results"] for row in s["per_scenario"].values()])
        same = all(r == results[0] for r in results)
        print(f"{a.worlds} worlds, 8 episodes each: {'identical results' if same else 'RESULTS DIFFER'}")

        t0 = time.perf_counter()
        sims = [elab.connect(port=p) for p in worlds.ports]
        try:
            s = run_benchmark(sims, bench, rule_policy, out=None, record="none", progress=None)
        finally:
            for sim in sims:
                sim.close()
        print(f"benchmark (50 episodes) over {a.worlds} worlds: {time.perf_counter() - t0:.1f} s, "
              f"success {s['success_rate']:.2f}")

        print(f"all worlds stepping: {throughput(worlds.ports, a.seconds, None):.0f} control steps/s (state only)")
        if not a.no_rendering:
            print(f"all worlds stepping: {throughput(worlds.ports, a.seconds, 'Rover.front'):.0f} control steps/s "
                  "(+ Rover.front RGB-D every step)")


if __name__ == "__main__":
    main()
