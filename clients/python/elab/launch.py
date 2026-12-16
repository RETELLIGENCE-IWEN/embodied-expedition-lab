"""Running several worlds side by side: one packaged Expedition Lab process per world, each with
its own API port.

    python -m elab.launch start --app Builds/Windows --level ELab_Hills --worlds 4      # ports 7600..7603
    python -m elab.launch status
    python -m elab.launch stop

    with elab.launch.Worlds(4, app="Builds/Linux", level="ELab_Hills") as worlds:
        worlds.ports                              # [7600, 7601, 7602, 7603]

Worlds run headless by default (-ELabHeadless -RenderOffscreen: no viewport, HUD or sound;
robot cameras still render on the GPU). --no-rendering (-nullrhi) skips the GPU altogether, for
tasks without cameras. --show opens normal windows instead, to watch them.

`start` remembers what it started in <run-dir>/worlds.json (default ./elab_worlds) together with
each world's log; `stop` ends only those processes. A world that dies shows up in `status`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, Optional

from .client import DEFAULT_PORT, Client, ELabError

DEFAULT_RUN_DIR = "elab_worlds"


def find_executable(app: str | Path) -> Path:
    """The game binary inside a packaged build folder (or the path itself if it is a file).
    The binary is started directly (not the Windows stub or the Linux .sh) so that stopping
    a world stops the process that runs it."""
    p = Path(app).expanduser().resolve()
    if p.is_file():
        if p.suffix == ".sh":                             # Linux launcher script -> the binary next to it
            p = p.parent
        elif p.name.lower() == "expeditionlab.exe" and (p.parent / "ExpeditionLab" / "Binaries").is_dir():
            p = p.parent                                  # Windows stub -> the real binary
        else:
            return p
    candidates = [
        p / "ExpeditionLab" / "Binaries" / "Win64" / "ExpeditionLab.exe",
        p / "ExpeditionLab" / "Binaries" / "Linux" / "ExpeditionLab",
        p / "Windows" / "ExpeditionLab" / "Binaries" / "Win64" / "ExpeditionLab.exe",
        p / "Linux" / "ExpeditionLab" / "Binaries" / "Linux" / "ExpeditionLab",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"no ExpeditionLab binary in {p} (build one with Tools/package.ps1 or Tools/package.sh)")


def world_args(level: str, port: int, headless: bool = True, rendering: bool = True,
               listen_all: bool = False, log: Optional[Path] = None, extra: Iterable[str] = ()) -> list[str]:
    args = [level, f"-ELabPort={port}", "-nosplash", "-unattended", "-nosound"]
    if headless:
        args += ["-ELabHeadless", "-RenderOffscreen"]
    else:
        args += ["-windowed", "-ResX=1280", "-ResY=720"]
    if not rendering:
        args.append("-nullrhi")
    if listen_all:
        args.append("-ELabListenAll")
    if log is not None:
        args.append(f"-abslog={log}")
    return args + list(extra)


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if platform.system() == "Windows":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"], capture_output=True, text=True)
        return f'"{pid}"' in out.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _responds(port: int, host: str = "127.0.0.1") -> Optional[dict]:
    try:
        with Client(host, port, timeout=5.0) as c:
            return c.info()
    except ELabError as e:                                # it answers, but serves another client
        return {"mode": f"busy ({e})"}
    except (OSError, ConnectionError, ValueError):
        return None


class Worlds:
    """Starts `count` worlds on consecutive ports and stops them again (also as a context manager)."""

    def __init__(self, count: int, app: str | Path, level: str = "ELab_Hills", base_port: int = DEFAULT_PORT,
                 headless: bool = True, rendering: bool = True, listen_all: bool = False,
                 run_dir: str | Path = DEFAULT_RUN_DIR, extra_args: Iterable[str] = (), ready_timeout: float = 300.0,
                 together: bool = False, progress=print):
        self.count, self.app, self.level, self.base_port = count, app, level, base_port
        self.headless, self.rendering, self.listen_all = headless, rendering, listen_all
        self.run_dir = Path(run_dir)
        self.extra_args = list(extra_args)
        self.ready_timeout = ready_timeout
        self.together = together                 # start all at once instead of one after another
        self.say = progress or (lambda _m: None)
        self.worlds: list[dict] = []

    @property
    def ports(self) -> list[int]:
        return [w["port"] for w in self.worlds]

    def start(self) -> "Worlds":
        exe = find_executable(self.app)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        state = self.run_dir / "worlds.json"
        if state.exists() and any(_alive(w["pid"]) for w in json.loads(state.read_text())["worlds"]):
            raise RuntimeError(f"worlds from {state} are still running; stop them first (python -m elab.launch stop)")
        for i in range(self.count):
            port = self.base_port + i
            if _responds(port):
                raise RuntimeError(f"port {port} is already served by another world")
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if platform.system() == "Windows" else 0
        command = [str(exe)]
        if exe.suffix.lower() != ".exe":
            # Linux: what ExpeditionLab.sh does (builds copied from Windows lose the x bit)
            if not os.access(exe, os.X_OK):
                os.chmod(exe, os.stat(exe).st_mode | 0o111)
            command.append("ExpeditionLab")
        # One after another: worlds that start together build their GPU pipelines at the same
        # time, which can run the driver out of memory (seen on Windows as error 8007000e).
        for i in range(self.count):
            port = self.base_port + i
            log = (self.run_dir / f"world_{port}.log").resolve()
            args = command + world_args(self.level, port, self.headless, self.rendering, self.listen_all, log,
                                        self.extra_args)
            proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    creationflags=flags, start_new_session=platform.system() != "Windows")
            self.worlds.append({"port": port, "pid": proc.pid, "log": str(log), "args": args})
            self.say(f"world {i}: pid {proc.pid}, port {port}")
            self._save()
            if not self.together:
                self._wait_ready([self.worlds[-1]])
        if self.together:
            self._wait_ready(self.worlds)
        return self

    def _save(self) -> None:
        state = {"app": str(self.app), "level": self.level, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "worlds": self.worlds}
        (self.run_dir / "worlds.json").write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")

    def _wait_ready(self, worlds: list[dict]) -> None:
        deadline = time.time() + self.ready_timeout
        waiting = {w["port"] for w in worlds}
        while waiting:
            for w in worlds:
                if w["port"] not in waiting:
                    continue
                if not _alive(w["pid"]):
                    self.stop()
                    raise RuntimeError(f"world on port {w['port']} exited while starting; see {w['log']}")
                info = _responds(w["port"])
                if info is not None:
                    waiting.discard(w["port"])
                    self.say(f"port {w['port']}: ready ({info.get('level')}, model {info.get('model_hash')})")
            if waiting and time.time() > deadline:
                self.stop()
                raise TimeoutError(f"worlds on ports {sorted(waiting)} did not answer within {self.ready_timeout:.0f} s")
            if waiting:
                time.sleep(1.0)

    def stop(self) -> None:
        stop_worlds(self.worlds, self.say)
        self.worlds = []
        state = self.run_dir / "worlds.json"
        if state.exists():
            state.unlink()

    def __enter__(self) -> "Worlds":
        return self.start() if not self.worlds else self

    def __exit__(self, *exc) -> None:
        self.stop()


def stop_worlds(worlds: list[dict], say=print, grace: float = 10.0) -> None:
    """Ends the given world processes: politely first, then forcefully."""
    for w in worlds:
        if _alive(w["pid"]):
            try:
                if platform.system() == "Windows":
                    subprocess.run(["taskkill", "/PID", str(w["pid"])], capture_output=True)
                else:
                    os.kill(w["pid"], signal.SIGTERM)
            except OSError:
                pass
    deadline = time.time() + grace
    while time.time() < deadline and any(_alive(w["pid"]) for w in worlds):
        time.sleep(0.5)
    for w in worlds:
        if _alive(w["pid"]):
            if platform.system() == "Windows":
                subprocess.run(["taskkill", "/F", "/PID", str(w["pid"])], capture_output=True)
            else:
                try:
                    os.kill(w["pid"], signal.SIGKILL)
                except OSError:
                    pass
        say(f"port {w['port']}: stopped (pid {w['pid']})")


def load_state(run_dir: str | Path = DEFAULT_RUN_DIR) -> Optional[dict]:
    state = Path(run_dir) / "worlds.json"
    return json.loads(state.read_text(encoding="utf-8")) if state.exists() else None


def ports_from(spec: str) -> list[int]:
    """"7600-7603" or "7600,7602" -> ports."""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
            out.extend(range(a, b + 1))
        elif part:
            out.append(int(part))
    return out


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m elab.launch")
    p.add_argument("--run-dir", default=DEFAULT_RUN_DIR, help="where worlds.json and the logs go")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start", help="start worlds on consecutive ports and wait until they answer")
    s.add_argument("--app", required=True, help="packaged build folder (Builds/Windows, Builds/Linux) or the binary")
    s.add_argument("--level", default="ELab_Hills")
    s.add_argument("--worlds", type=int, default=2)
    s.add_argument("--base-port", type=int, default=DEFAULT_PORT)
    s.add_argument("--show", action="store_true", help="normal windows instead of headless")
    s.add_argument("--no-rendering", action="store_true", help="-nullrhi: no GPU at all (no robot cameras)")
    s.add_argument("--listen-all", action="store_true", help="accept API clients from other computers")
    s.add_argument("--timeout", type=float, default=300.0, help="seconds to wait for the worlds to answer")
    s.add_argument("extra", nargs="*", help="more arguments for every world (after --)")
    sub.add_parser("status", help="the started worlds and whether they answer")
    sub.add_parser("stop", help="stop the started worlds")
    a = p.parse_args(argv)

    if a.cmd == "start":
        w = Worlds(a.worlds, a.app, a.level, a.base_port, headless=not a.show, rendering=not a.no_rendering,
                   listen_all=a.listen_all, run_dir=a.run_dir, extra_args=a.extra, ready_timeout=a.timeout)
        w.start()
        print(f"{len(w.ports)} worlds ready on ports {w.ports[0]}-{w.ports[-1]}; stop them with: python -m elab.launch stop")
        return 0
    state = load_state(a.run_dir)
    if state is None:
        print(f"no worlds started from {a.run_dir}")
        return 0
    if a.cmd == "status":
        print(f"{state['level']} from {state['app']} (started {state['started_at']})")
        for w in state["worlds"]:
            alive = _alive(w["pid"])
            info = _responds(w["port"]) if alive else None
            mode = info.get("mode") if info else ("not answering" if alive else "exited")
            print(f"  port {w['port']}  pid {w['pid']}  {mode}  log {w['log']}")
        return 0
    if a.cmd == "stop":
        stop_worlds(state["worlds"])
        (Path(a.run_dir) / "worlds.json").unlink()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
