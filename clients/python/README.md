# elab: Python client for Embodied Expedition Lab

Talks to an `ELab MuJoCo World` while its level is playing in Unreal (editor PIE or a packaged
build). Only numpy is needed.

```
pip install -e clients/python
```

## Connect

The world listens on `127.0.0.1:7600` (World > ELab|API: port, on/off, all interfaces).
One client at a time.

```python
import elab

sim = elab.connect()
info = sim.info()            # robots: joints, actuators (ctrlrange), cameras, drive
state = sim.state()          # time, step, robots[name]: root pos/quat/vel, joint_pos, joint_vel, ctrl
```

Frames of reference: positions are in the MuJoCo world (metres, right-handed, z up).
Unreal is (x, -y, z) * 100 cm. Drive turn rates and steering angles are positive to the right.
Robot names are the actor labels (or Name Prefix without "/", if set); cameras are `Robot.camera`.

## Real-time mode (default)

Physics runs on its own at real time x Speed Factor. Commands apply from the next step.

```python
sim.drive("Rover", speed=1.0, turn=30.0)          # drive component: m/s, deg/s
sim.drive("Buggy", speed=1.5, steer=-15.0)        # Ackermann: steering angle in deg
sim.set_ctrl("Go2_Flat", {"FL_calf": -5.0})       # any actuator by MJCF name; stays until changed
sim.release_ctrl("Go2_Flat")                      # back to the robot's own controller
frames = sim.images(["Rover.front"])              # latest frame: rgb HxWx3 uint8, depth HxW float32 (m)
```

## External stepping (training loops)

Physics only advances when asked; results are repeatable. Cameras render only for the steps that
ask for them (pass `scheduled_cameras=True` to `set_mode` to keep their regular frames).

```python
sim.set_mode("external")
sim.reset()
out = sim.step(n=10, actions={"Rover": {"drive": [1.0, 20.0]}}, cameras=["Rover.front"])
out["robots"]["Rover"]["root"]["pos"], out["images"]["Rover.front"]["rgb"]
sim.set_mode("realtime")        # also happens when the client disconnects
```

`actions` per robot: `"ctrl": {actuator: value}`, `"drive": [speed, turn]` or
`{"speed", "turn" | "steer"}`, `"release": True | [names]`.

Measured on ELab_Hills (2 Go2, rover, buggy, 2 ms steps): about 1,500 `step(1)` calls/s,
x11 real time with `step(10)`, and x1.7 real time with a 640x480 RGB-D frame every 17 steps.

## Reset with settings

`reset()` always goes back to the level's starting state first, then applies what you give it.
Nothing carries over from an earlier reset: friction, poses and joints that are not given are the
level's own. A request with a mistake (unknown robot, joint or field) changes nothing.

```python
obs = sim.reset(
    seed=42,                                                   # recorded with the result
    robots={
        "Rover": {"pos": [3.0, -2.0], "yaw": 90.0},            # [x, y]: on the ground there
        "Go2_Flat": {"pos": [0, 0, 0.4], "joint_pos": {"FL_calf_joint": -1.5}},
    },
    props={"Box_3kg": {"pos": [1.0, 1.5]}, "Door": {"angle": 30}},   # dynamic props, hinges (deg)
    physics={"friction": 0.6},                                 # sliding friction, x level value
    cameras=["Rover.front"],                                   # first frames, as in step()
)
obs["applied"]     # values actually used: resulting pose, ground height, friction
```

- `pos` `[x, y]` places the root on the highest static surface at that point, as high above it
  as it starts in the level; `[x, y, z]` is used as given.
- `yaw` is the heading in degrees, counter-clockwise from +x seen from above (MuJoCo frame); the
  starting tilt is kept. Or give `quat` (w, x, y, z). Velocities: `lin_vel` (world), `ang_vel_body`.
- `joint_pos` / `joint_vel` use the joint names from `info()` (e.g. `FL_calf_joint`).
- Static props (walls, stairs) cannot be placed.
- While recording, every reset's settings are added to meta.json under `resets`.

The simulation takes concrete values only. Draw them reproducibly with `elab.randomize`:

```python
from elab.randomize import Uniform, sample

space = {"robots": {"Rover": {"pos": [Uniform(-5, 5), Uniform(-5, 5)], "yaw": Uniform(-180, 180)}},
         "physics": {"friction": Uniform(0.6, 1.2)}}
obs = sim.reset(seed=7, **sample(space, seed=7))     # same seed, same episode start
```

## Tasks, metrics and rewards

`elab.tasks` turns the API into episodes. A `Task` defines how an episode starts (a scenario turned
into reset settings), what the policy observes, how actions become commands, and when it succeeds
or fails. `Metric`s measure what happened, independently of any reward; a `Reward` is optional.
`TaskEnv` runs them in external stepping mode with Gymnasium's `reset` / `step` shape.

```python
from elab.tasks import GoToPoint, TaskEnv, go_to_point_reward

env = TaskEnv(sim, GoToPoint(robot="Rover"), reward=go_to_point_reward())   # reward=None works too
obs, info = env.reset(seed=0)                      # or env.reset(scenario={...}) for a fixed start
while True:
    obs, reward, terminated, truncated, info = env.step(policy(obs))
    if terminated or truncated:
        result = info["episode"]                   # EpisodeResult: outcome, reason, metrics, scenario, applied
        break
env.close()                                        # clears markers, back to real time
```

`GoToPoint` (version 1): drive to a point and stay within 0.5 m of it for 2 s. Fails when the
robot tips over 60 deg, touches anything but the ground with 20 N or more, or leaves the area;
30 s time limit. Observation: goal distance, sin/cos of the goal bearing, forward speed, turn rate,
last action (angles positive to the right, like the turn action). Action: speed and turn in
[-1, 1] of the robot's drive limits. Metrics: success, time to success, duration, final distance,
path length, path efficiency (SPL), collisions, energy. The goal is drawn as a ring in the
viewport and on the mini-map (never in robot cameras).

A task of your own subclasses `Task` in your own project; the built-in one uses nothing else.
Each `step()` also reports, per robot, what it touched and the actuator work in those steps
(`result["interval"]`), which tasks and metrics use for collisions and energy.

## Training libraries (gym and gymnasium)

`elab.rl` turns a task into a gym or gymnasium environment. No training library is a dependency:
the environment class is built on whichever API is installed, when it is first asked for.

| `api` | Library | `reset()` | `step()` |
| :--- | :--- | :--- | :--- |
| `"gymnasium"` | gymnasium, or gym 0.26+ | `(obs, info)` | `(obs, reward, terminated, truncated, info)` |
| `"gym"` | gym 0.25 and older (RLlib 1.x) | `obs` | `(obs, reward, done, info)`; time limit in `info["TimeLimit.truncated"]` |
| `"auto"` (default) | gymnasium if installed, else gym (by its version) | | |

```python
import elab.rl
env = elab.rl.make_env({"task": "go_to_point", "task_params": {"robot": "Rover"}, "seed": 0})

# RLlib: the same dict is the env_config
register_env("elab", lambda cfg: elab.rl.make_env(cfg))

# gym(nasium).make
elab.rl.register()
env = gymnasium.make("elab/GoToPoint-v1", robot="Buggy")
```

The configuration: `task` (built-in name, `"module:Class"` or `"file.py:Class"`), `task_params`,
`reward` (`"default"` = the task's own, `None`, or `"module:function"`), `host`, `port`,
`port_per_worker` (adds RLlib's worker_index to the port: one world per rollout worker), `seed`,
`scenario` (a fixed start for every episode; per episode `reset(options={"scenario": ...})`),
`show_markers`, `render_mode` (`"rgb_array"` with `render_camera`, e.g. `"Rover.front"`), `api`.

- Seeding follows gymnasium: `reset(seed=s)` (or `seed(s)` and the `seed` setting with the
  classic API) seeds the sequence of episodes; each episode draws its own seed from it, which the
  world's reset records (`info["episode_seed"]`), so one episode can be replayed alone.
- `info["reward_terms"]` every step; at the end `is_success`, `outcome`, `reason` and
  `elab_episode` (the whole EpisodeResult). Episodes end by the task's own time limit, so no
  `max_episode_steps` is needed.
- One world takes one client: close the training environment before evaluating in the same world.

A trained model goes into a benchmark as a function, with what to record about it:

```python
policy = elab.rl.policy_from(lambda obs: trainer.compute_single_action(obs, explore=False),
                             "sac_v1", checkpoint=path)                          # RLlib 1.x
policy = elab.rl.policy_from(lambda obs: model.predict(obs, deterministic=True)[0], "ppo_v1")  # SB3
run_benchmark(sim, get("go_to_point_hills"), policy, out="results")
```

Checked with Python 3.9 and 3.11: gymnasium 1.1 and 1.4 (`check_env` passes), gym 0.22 with
RLlib 1.9.2 (SAC trains, its policy runs the benchmark).

## Several worlds side by side

For training and benchmarks with more than one environment, run several packaged copies of the
lab, each with its own API port. Use a build from the Releases page (unpacked, e.g. into
`Builds/Windows` or `Builds/Linux`) or one you packaged yourself, then:

```
python -m elab.launch start --app Builds/Windows --level ELab_Hills --worlds 4    # ports 7600-7603
python -m elab.launch status
python -m elab.launch stop
```

Worlds run headless (no viewport rendering, HUD or sound; robot cameras still render on the GPU).
`--no-rendering` (-nullrhi) leaves the GPU out for tasks without cameras (camera requests are then
refused), `--show` opens normal windows, `--listen-all` accepts clients from other computers (a
training machine). Worlds start one after another (`together=True` in Python starts them at
once; on Windows that ran the GPU driver out of memory). Each world writes its log to
`elab_worlds/world_<port>.log`; `stop` ends only the worlds `start` started.

Measured on a Core i9-13900K with an RTX 3060 (ELab_Hills, GoToPoint, 20 Hz control): one headless
world takes about 2.2 GB of memory and 0.55 GB of GPU memory and runs about 270 control steps/s
(50 with a 640x480 RGB-D frame every step); without rendering, 0.85 GB, no GPU, about 360
steps/s. Two worlds ran the 50-episode benchmark in 13 s instead of 24.5 s, with identical results.
From Python: `with elab.launch.Worlds(4, app="Builds/Linux", level="ELab_Hills") as w: w.ports`.
A packaged world takes the same options directly: `ExpeditionLab ELab_Hills -ELabPort=7601 -ELabHeadless -RenderOffscreen`.

Using them:

- RLlib: `num_workers=N` and `env_config` with `"port_per_worker": True` (and `"envs_per_worker"`
  if a worker runs several): remote worker w uses port `port + (w - 1) * envs_per_worker + vector_index`.
- gymnasium / Stable-Baselines3: `elab.rl.env_fns(cfg, ports)` gives one maker per world for
  `gymnasium.vector.AsyncVectorEnv` or `SubprocVecEnv` (gym's `AsyncVectorEnv` too). These start
  a process per environment: on Windows, put the script's code under `if __name__ == "__main__":`.
- Benchmarks: `python -m elab.bench run ... --worlds 7600-7603` shares the episodes out; results
  are the same as in one world.

## Benchmarks

`elab.bench` runs a policy through a benchmark: a fixed, versioned protocol made of a task with
fixed parameters, a level, a frozen list of scenarios, a trial count and how results are
aggregated. The policy sees only the task's observation.

```
python -m elab.bench list
python -m elab.bench run go_to_point_hills --policy examples/go_to_point_rule.py:rule_policy
python -m elab.bench compare results/go_to_point_hills-v1/rule_policy-* results/go_to_point_hills-v1/my_policy-*
```

```python
from elab.bench import get, run_benchmark
summary = run_benchmark(sim, get("go_to_point_hills"), policy, out="results")   # out=None: no files
summary["scores"], summary["success_rate_ci95"], summary["failure_reasons"]
```

A policy is a function `obs -> action` or an object with `act(obs)`, optionally `reset(seed)`
(a fixed seed per scenario and trial), `name` and `describe()` (checkpoint, settings; recorded).
`--policy` takes `FILE.py:NAME` or `MODULE:NAME`; a class is made with no arguments.

Each run writes `results/<benchmark>-v<version>/<policy>-<time>/`:

- `run.json`: benchmark (with the hash of its scenario set), task version and parameters, policy
  (with the git commit of its file), lab version and commit, MuJoCo version, the scene's
  `model_hash`, Python and OS, status
- `episodes.jsonl`: one line per episode as it ends: outcome, reason, metrics, scenario, applied
  settings, seeds
- `summary.json`, `summary.md`: success rate with its 95% interval (Wilson), outcomes and failure
  reasons, per-metric statistics over all and over successful episodes, a row per scenario

A stopped run continues with `--resume <folder>` (the finished episodes are kept). `--limit N`
tries the first N episodes and `--scenarios s005,s012` only those; the run is then marked partial.
`--pace 1` runs at real time, to watch in the viewport. `compare` refuses runs of different
benchmarks, versions or scenario sets, and warns when the scene (`model_hash`) or lab commit differ.

### Failed episodes

The world records every episode that does not succeed (`--record failures`, the default; `all`
keeps successes too, `none` records nothing). Each recording holds the episode: task, scenario,
policy, outcome, reason, the goal markers and its events (new contacts of 20 N or more, the end).
Recording at 100 Hz (`--record-every 5`) does not slow the run measurably; a 10 s failure on
ELab_Hills takes about 3.5 MB.

```
python -m elab.bench failures results/go_to_point_hills-v1/rule_policy-...          # list them
python -m elab.bench replay   results/go_to_point_hills-v1/rule_policy-... s005     # play one, from 3 s before the end
python -m elab.bench clean-recordings results/go_to_point_hills-v1/rule_policy-...  # delete the run's recordings
```

Replay needs the benchmark's level to be playing. The viewport then shows a banner with the
outcome, the episode's goal markers, contact and end marks on the player's timeline, and a
`-3 s (J)` button (key J) that jumps to just before the failure. The recordings list
(`+` in the player) names episode recordings by outcome, scenario and policy. Without a
recording, the run can repeat an episode exactly (the simulation is deterministic):
`run ... --scenarios s005 --record all --pace 1`. In Python, `elab.recording.load(folder).episode`
has the same information.

| Benchmark | Level | Scenarios | Primary score | Rule controller (`go_to_point_rule.py`) |
| :--- | :--- | :--- | :--- | :--- |
| `go_to_point_hills` v1 | ELab_Hills | 50 x 1 | success rate | 0.80 (95% CI 0.67-0.89), SPL 0.75, median time 9.2 s; 8 collisions, 2 flips |

A benchmark of your own is a `Benchmark(...)` in your project; `run` also takes `FILE.py:NAME`
in place of a built-in name. Draw its scenario file once with `make_scenarios()` (or
`python -m elab.bench make-scenarios NAME --out file.json`); seeds start at 100000, away from
the small seeds training scripts tend to use. Changing the scenarios, task parameters, level or
aggregation makes a new version.

## Recording and replay

```python
folder = sim.record_start(every_n=5, cameras=False)   # or press R in the viewport
...
sim.record_stop()
rec = elab.recording.load(folder)
rec.time, rec.qpos, rec.qvel, rec.ctrl, rec.root("Rover"), rec.joint("Rover/fl_wheel")
```

A recording folder (Saved/ELabRecordings/<time>, or `name=` a path under it) holds meta.json,
states.bin (float64 rows: time, step, qpos, qvel, ctrl), model.xml (the whole world as MJCF) and,
with cameras, every camera frame. `record_stop(discard=True)` deletes it; `record_stop(episode={...})`
stores what the recording shows (see Failed episodes above). To watch it again in Unreal, pick it in
the player's recordings list, call `sim.replay(folder)`, or set World > ELab|Recording > Replay
Folder: P pauses, Period steps one row, Backspace restarts, [ and ] seek 5 s, J jumps to 3 s
before an episode's end. Cameras render again during
replay, so new camera settings give new images of the same run.

## Examples

- `examples/drive_circle.py`: real-time driving, state and one camera frame
- `examples/step_benchmark.py`: external stepping speed with and without a camera
- `examples/record_example.py`: record a drive and read it back
- `examples/reset_randomized.py`: episodes from random starts and ground friction
- `examples/go_to_point_rule.py`: the GoToPoint task with a rule-based controller, results as JSON lines
- `examples/parallel_smoke.py`: starts N packaged worlds, checks they agree, measures their combined speed
