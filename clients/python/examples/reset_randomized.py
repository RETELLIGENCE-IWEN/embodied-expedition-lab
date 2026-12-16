"""Episodes from random starts: the rover is placed somewhere on the hills with a random heading
and ground friction, drives straight for 3 s, and we report how far it got.

Run while ELab_Hills (or ELab_Flat) is playing:  python examples/reset_randomized.py
"""

import numpy as np

import elab
from elab.randomize import Uniform, sample

ROBOT = "Rover"
SPACE = {
    "robots": {ROBOT: {"pos": [Uniform(-6.0, 6.0), Uniform(-6.0, 6.0)], "yaw": Uniform(-180.0, 180.0)}},
    "physics": {"friction": Uniform(0.4, 1.2)},
}

with elab.connect() as sim:
    sim.set_mode("external")
    steps = int(round(3.0 / sim.info()["timestep"]))
    try:
        for seed in range(5):
            settings = sample(SPACE, seed=seed)
            obs = sim.reset(seed=seed, **settings)
            applied = obs["applied"]
            start = np.array(obs["robots"][ROBOT]["root"]["pos"])
            out = sim.step(n=steps, actions={ROBOT: {"drive": [1.0, 0.0]}})
            end = np.array(out["robots"][ROBOT]["root"]["pos"])
            pose = applied["robots"][ROBOT]
            print(f"seed {seed}: start ({pose['pos'][0]:+.2f}, {pose['pos'][1]:+.2f}, z {pose['pos'][2]:.2f}; "
                  f"ground {pose['ground_z']:.2f}), friction x{applied['physics']['friction']:.2f}"
                  f" -> {np.linalg.norm((end - start)[:2]):.2f} m in 3 s")
    finally:
        sim.set_mode("realtime")
        sim.reset()
