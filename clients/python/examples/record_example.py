"""Record a short drive, then read the recording back with numpy.

Play a level with a wheeled robot in Unreal first, then:  python record_example.py [robot]
To watch it again in Unreal: ELab MuJoCo World > Replay Folder (or StartReplay from Python/Blueprint).
"""

import sys
import time

import numpy as np

import elab

robot = sys.argv[1] if len(sys.argv) > 1 else "Rover"

with elab.connect() as sim:
    folder = sim.record_start(every_n=5)  # 100 rows per simulated second at 2 ms steps
    print("recording to", folder)
    sim.drive(robot, speed=1.0, turn=-25.0)
    time.sleep(4.0)
    sim.drive(robot, speed=0.0, turn=0.0)
    time.sleep(1.0)
    folder = sim.record_stop()

rec = elab.recording.load(folder)
print(f"{rec.rows} rows, {rec.time[0]:.2f}..{rec.time[-1]:.2f} s, nq {rec.qpos.shape[1]}, nu {rec.ctrl.shape[1]}")
root = rec.root(robot)
path = np.linalg.norm(np.diff(root[:, :2], axis=0), axis=1).sum()
print(f"{robot}: from {np.round(root[0, :3], 2)} to {np.round(root[-1, :3], 2)} m, path length {path:.2f} m")
