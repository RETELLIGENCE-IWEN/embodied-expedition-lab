"""External stepping (training-loop style): how fast does the simulation step, with and without a camera?

Play a level with a wheeled robot in Unreal first, then:  python step_benchmark.py [robot] [camera]
"""

import sys
import time

import numpy as np

import elab

robot = sys.argv[1] if len(sys.argv) > 1 else "Rover"

with elab.connect() as sim:
    info = sim.info()
    dt = info["timestep"]
    camera = sys.argv[2] if len(sys.argv) > 2 else next(
        (c["name"] for r in info["robots"] if r["name"] == robot for c in r["cameras"]), None)
    rng = np.random.default_rng(0)

    sim.set_mode("external")
    sim.reset()
    try:
        def run(iterations, n, cameras):
            t0 = time.perf_counter()
            for _ in range(iterations):
                action = {robot: {"drive": [float(rng.uniform(0.3, 1.0)), float(rng.uniform(-40, 40))]}}
                out = sim.step(n=n, actions=action, cameras=cameras)
            wall = time.perf_counter() - t0
            sim_time = iterations * n * dt
            print(f"  {iterations} x step({n}){' + ' + cameras[0] if cameras else '':<20} "
                  f"{iterations / wall:7.1f} calls/s  {iterations * n / wall:9.0f} physics steps/s  "
                  f"x{sim_time / wall:6.2f} real time")
            return out

        print(f"{robot}, timestep {dt} s:")
        run(500, 1, None)
        run(500, 10, None)
        if camera:
            out = run(100, 17, [camera])  # about 30 frames per simulated second
            img = out["images"][camera]
            print(f"  last frame: rgb {img['rgb'].shape} {img['rgb'].dtype}, depth {img['depth'].shape}, "
                  f"step {img['step']} == state step {out['step']}")
        s = sim.state([robot])["robots"][robot]
        print(f"  {robot} ended at {np.round(s['root']['pos'], 2)} m")
    finally:
        sim.set_mode("realtime")
