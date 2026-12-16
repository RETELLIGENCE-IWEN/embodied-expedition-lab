"""Reader for recordings written by an ELab MuJoCo World (Saved/ELabRecordings/<time>/).

    rec = elab.recording.load(folder)
    rec.time, rec.step                     # (rows,)
    rec.qpos, rec.qvel, rec.ctrl           # (rows, nq) / (rows, nv) / (rows, nu)
    rec.joint("Rover/fl_wheel")            # qpos column of a hinge or slide joint
    rec.root("Rover")                      # (rows, 7): x, y, z, qw, qx, qy, qz of a free-floating robot
    rec.actuator("Rover/fl")               # ctrl column
    rec.episode                            # task episode recordings (benchmark runs): task, scenario,
                                           # policy, outcome, reason, end_time, markers, events

model.xml in the folder is the world model as MJCF (load it with the mujoco package to replay or
analyse the states offline; model.mjb, if saved, is the exact compiled model).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Recording:
    folder: str
    meta: dict
    time: np.ndarray
    step: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    _joints: dict = field(default_factory=dict, repr=False)

    @property
    def rows(self) -> int:
        return len(self.time)

    @property
    def episode(self) -> dict | None:
        """What a task-episode recording was (None for plain recordings); times are simulation seconds
        from the episode's reset, like `time`."""
        return self.meta.get("episode")

    def joint(self, name: str) -> np.ndarray:
        """qpos column of a hinge or slide joint (full world name, e.g. 'Rover/fl_wheel')."""
        j = self._joints[name]
        return self.qpos[:, j["qpos_adr"]]

    def joint_velocity(self, name: str) -> np.ndarray:
        j = self._joints[name]
        return self.qvel[:, j["dof_adr"]]

    def actuator(self, name: str) -> np.ndarray:
        return self.ctrl[:, self.meta["actuators"].index(name)]

    def root(self, robot: str) -> np.ndarray:
        """(rows, 7) free-joint pose of a robot's root body: position (m), then quaternion w, x, y, z."""
        r = next(r for r in self.meta["robots"] if r["name"] == robot)
        adr = int(r["root_qpos_adr"])
        if adr < 0:
            raise ValueError(f"{robot} has a fixed base")
        return self.qpos[:, adr:adr + 7]


def load(folder: str) -> Recording:
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    nq, nv, nu = int(meta["nq"]), int(meta["nv"]), int(meta["nu"])
    row = 2 + nq + nv + nu
    data = np.fromfile(os.path.join(folder, "states.bin"), dtype="<f8")
    data = data[: (len(data) // row) * row].reshape(-1, row)
    return Recording(
        folder=folder,
        meta=meta,
        time=data[:, 0],
        step=data[:, 1].astype(np.int64),
        qpos=data[:, 2:2 + nq],
        qvel=data[:, 2 + nq:2 + nq + nv],
        ctrl=data[:, 2 + nq + nv:],
        _joints={j["name"]: j for j in meta["joints"]},
    )
