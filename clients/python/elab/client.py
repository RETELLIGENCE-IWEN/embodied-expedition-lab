"""Client for the Embodied Expedition Lab API (an ELab MuJoCo World playing in Unreal).

Frames on the wire, both directions: uint32 header length, uint32 payload length (little
endian), a UTF-8 JSON header, then the payload. Responses describe arrays packed in the payload
as "blobs" (name, dtype, shape, offset, nbytes); they come back here as numpy arrays.

Frames of reference: positions are in the MuJoCo world (metres, right-handed, z up); Unreal is
(x, -y, z) * 100 cm. Drive turn rates and steering angles: positive = turning right.
"""

from __future__ import annotations

import json
import socket
import struct
from typing import Any, Iterable

import numpy as np

DEFAULT_PORT = 7600


class ELabError(RuntimeError):
    """The simulation refused a request."""


class Client:
    """One connection to the simulation. Only one client may be connected at a time."""

    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_PORT, timeout: float = 120.0):
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._next_id = 1

    # --- plumbing -------------------------------------------------------------------------

    def close(self) -> None:
        self._sock.close()

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray(n)
        view = memoryview(buf)
        got = 0
        while got < n:
            k = self._sock.recv_into(view[got:], n - got)
            if k == 0:
                raise ConnectionError("the simulation closed the connection")
            got += k
        return bytes(buf)

    def call(self, cmd: str, **args: Any) -> dict:
        """Sends a command and returns its result; arrays are under result["arrays"]."""
        req_id = self._next_id
        self._next_id += 1
        header = json.dumps({"id": req_id, "cmd": cmd, "args": args}).encode("utf-8")
        try:
            self._sock.sendall(struct.pack("<II", len(header), 0) + header)
            header_len, payload_len = struct.unpack("<II", self._recv_exact(8))
            reply = json.loads(self._recv_exact(header_len).decode("utf-8"))
            payload = self._recv_exact(payload_len) if payload_len else b""
        except (ConnectionResetError, ConnectionAbortedError) as e:
            raise ConnectionError("the simulation closed the connection "
                                  "(only one client at a time: is another one connected?)") from e
        if not reply.get("ok"):
            raise ELabError(f"{cmd}: {reply.get('error', 'failed')}")
        result = reply.get("result", {}) or {}
        arrays = {}
        for blob in reply.get("blobs", []):
            arr = np.frombuffer(payload, dtype=np.dtype(blob["dtype"]), count=int(np.prod(blob["shape"])), offset=int(blob["offset"]))
            arrays[blob["name"]] = arr.reshape(blob["shape"])
        if arrays:
            result["arrays"] = arrays
        return result

    # --- commands -------------------------------------------------------------------------

    def info(self) -> dict:
        """Robots (joints, actuators, cameras, drive), timestep, mode."""
        return self.call("info")

    def state(self, robots: Iterable[str] | None = None) -> dict:
        """Time, step and per robot: root pose and velocity, joint_pos, joint_vel, ctrl."""
        return self.call("get_state", **({"robots": list(robots)} if robots else {}))

    def set_ctrl(self, robot: str, values: dict[str, float]) -> None:
        """Actuator commands by MJCF name; they stay until changed, released or reset."""
        self.call("set_ctrl", robot=robot, values=values)

    def release_ctrl(self, robot: str, names: Iterable[str] | None = None) -> None:
        self.call("release_ctrl", robot=robot, **({"names": list(names)} if names else {}))

    def drive(self, robot: str, speed: float, turn: float | None = None, steer: float | None = None) -> None:
        """Drive component command: speed in m/s, turn rate in deg/s or steering angle in deg (+ = right)."""
        args: dict[str, Any] = {"robot": robot, "speed": speed}
        if steer is not None:
            args["steer"] = steer
        else:
            args["turn"] = 0.0 if turn is None else turn
        self.call("drive", **args)

    def set_mode(self, mode: str) -> dict:
        """'external': physics only advances on step(). 'realtime': runs on its own."""
        return self.call("set_mode", mode=mode)

    def step(self, n: int = 1, actions: dict | None = None, cameras: Iterable[str] | None = None, state: bool = True) -> dict:
        """External mode: apply actions, advance n physics steps, return the state and camera images.

        actions: {robot: {"ctrl": {actuator: value}, "drive": {"speed": .., "turn": ..} or [speed, turn],
                          "release": True or [names]}}
        Images come back as result["images"][camera] = {"rgb": HxWx3 uint8, "depth": HxW float32 metres, ...}.
        result["interval"]["robots"][robot] tells what happened during these n steps:
        "contacts": [{"with": name, "max_force": N}] (anything but the ground and the robot itself)
        and "energy_j": actuator work sum(|force * velocity|) dt.
        """
        args: dict[str, Any] = {"n": int(n), "state": state}
        if actions:
            args["actions"] = actions
        if cameras:
            args["cameras"] = list(cameras)
        return _with_images(self.call("step", **args))

    def images(self, cameras: Iterable[str] | None = None) -> dict:
        """Latest frames ({camera: {"rgb", "depth", "step", "time", pose...}}). Rendered now when paused or external."""
        return _with_images(self.call("get_images", **({"cameras": list(cameras)} if cameras else {})))["images"]

    def pause(self) -> None:
        self.call("pause")

    def resume(self) -> None:
        self.call("resume")

    def set_speed(self, speed: float) -> None:
        self.call("set_speed", speed=speed)

    def reset(self, seed: int | None = None, robots: dict | None = None, props: dict | None = None,
              physics: dict | None = None, cameras: Iterable[str] | None = None) -> dict:
        """Back to the level's starting state, then the given settings; returns the first observation.

        Every reset starts from the level defaults: whatever is not given here (poses, friction)
        is the level's own, never a leftover from an earlier reset. On any error nothing changes.

        robots:  {name: {"pos": [x, y] or [x, y, z], "yaw": deg or "quat": [w, x, y, z],
                         "lin_vel": [3], "ang_vel_body": [3],
                         "joint_pos": {joint: value}, "joint_vel": {joint: value}}}
                 pos [x, y] places the robot on the ground there, as high above it as at the start.
                 yaw: heading, counter-clockwise from +x seen from above (MuJoCo frame), in degrees.
        props:   {name: {...same pose fields...}} for dynamic props, {name: {"angle": deg}} for hinges.
        physics: {"friction": scale}   sliding friction of every surface, relative to the level.
        seed:    recorded with the result (and in recordings); draw random values with elab.randomize.
        cameras: frames of the starting state, as in step().

        The result has the state, result["images"] and result["applied"]: the values actually used
        (ground height, resulting pose, friction), worth saving with every episode.
        """
        args: dict[str, Any] = {}
        if seed is not None:
            args["seed"] = int(seed)
        if robots:
            args["robots"] = robots
        if props:
            args["props"] = props
        if physics:
            args["physics"] = physics
        if cameras:
            args["cameras"] = list(cameras)
        return _with_images(self.call("reset", **_plain(args)))

    def set_markers(self, markers: Iterable[dict]) -> None:
        """Rings drawn over the viewport and on the mini-map (never in robot cameras); [] clears.

        Each marker: {"name", "pos": [x, y] (on the ground) or [x, y, z], "radius": m (0.5),
        "color": [r, g, b(, a)], "label"}. Markers stay until the next call.
        """
        self.call("set_markers", markers=_plain(list(markers)))

    def record_start(self, every_n: int | None = None, cameras: bool | None = None, name: str | None = None) -> str:
        """Starts recording; returns the folder. name: a path under Saved/ELabRecordings (default
        the date and time; an existing name gets _2, _3...)."""
        args: dict[str, Any] = {}
        if every_n is not None:
            args["every_n"] = every_n
        if cameras is not None:
            args["cameras"] = cameras
        if name is not None:
            args["name"] = name
        return self.call("record_start", **args)["folder"]

    def record_stop(self, discard: bool = False, episode: dict | None = None) -> str:
        """Stops recording; returns the folder ("" when discarded). episode (task, outcome, reason,
        end_time, markers, events...) is kept in meta.json and shown when the recording is replayed."""
        args: dict[str, Any] = {"discard": discard}
        if episode is not None:
            args["episode"] = _plain(episode)
        return self.call("record_stop", **args)["folder"]

    def replay(self, folder: str, time: float | None = None, before_end: float | None = None,
               paused: bool | None = None) -> dict:
        """Plays a recording made in the playing level, from `time` (s) or `before_end` seconds
        before the episode's end. folder: relative to Saved/ELabRecordings, or full."""
        args: dict[str, Any] = {"folder": folder}
        if time is not None:
            args["time"] = time
        if before_end is not None:
            args["before_end"] = before_end
        if paused is not None:
            args["paused"] = paused
        return self.call("replay_start", **args)

    def replay_stop(self) -> None:
        self.call("replay_stop")


def _plain(value: Any) -> Any:
    """numpy scalars and arrays to plain Python, so settings drawn with numpy can be sent as JSON."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _with_images(result: dict) -> dict:
    """Moves camera arrays and per-camera info into result["images"][camera]."""
    arrays = result.pop("arrays", {})
    cams = result.pop("cameras", {})
    images = {}
    for name, info in cams.items():
        entry = dict(info)
        entry["rgb"] = arrays.get(f"{name}/rgb")
        entry["depth"] = arrays.get(f"{name}/depth")
        images[name] = entry
    if images:
        result["images"] = images
    elif "images" not in result:
        result["images"] = {}
    return result


def connect(host: str = "127.0.0.1", port: int = DEFAULT_PORT, timeout: float = 120.0) -> Client:
    return Client(host, port, timeout)
