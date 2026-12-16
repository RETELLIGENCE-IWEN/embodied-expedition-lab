<div align="center">

# Embodied Expedition Lab

**A simulation and benchmark platform for autonomous robotic operations.**

*From motor control to mission-level autonomy.*

![Status](https://img.shields.io/badge/status-early--stage%20research-0f172a?style=flat-square)
![Domain](https://img.shields.io/badge/domain-embodied%20intelligence-334155?style=flat-square)

</div>

---

## Overview

**Embodied Expedition Lab** is a research-oriented environment for developing, testing, and evaluating autonomous robotic behaviors in simulated physical worlds.

The project explores how embodied agents perceive, move, interact with complex surroundings, and execute purposeful missions—bridging low-level motor control, skill acquisition, perception, navigation, manipulation, and high-level decision-making. Rather than specializing in a single morphology, task, or learning paradigm, the platform is envisioned as a general-purpose foundation for ground robotics and embodied intelligence research.

## Research Scope

| Dimension | Scope |
| :--- | :--- |
| **Morphology** | Humanoids, quadrupeds, articulated manipulators, wheeled and tracked platforms |
| **Motor & Interaction Skills** | Locomotion, balance, reaching, grasping, active perception, and object interaction |
| **Autonomy** | Navigation, exploration, inspection, task planning, and mission-level execution |
| **Learning & Control** | Reinforcement learning, imitation learning, vision-language-action (VLA) models, and classical control |
| **Environments** | Indoor, outdoor, industrial, and critical infrastructure settings |
| **Evaluation** | Reproducible protocols, task-specific metrics, trajectory logging, and behavioral analysis |

## System Paradigm

The platform is structured around three complementary capabilities:

- **Simulation:** Physics-grounded environments, sensor modeling, and interactive execution.
- **Benchmarking:** Standardized task formulations, reproducible protocols, and quantitative evaluation criteria.
- **Observability:** Optional live rendering, agent-centric observation streams, and episode replay for inspecting states, actions, rewards, and physical interactions.

The environment is designed to remain **algorithm-agnostic**. External training, planning, and deployment pipelines interact through clean environment and policy interfaces, while the platform maintains ownership of simulation dynamics, task semantics, and evaluation. Both proprioceptive and visual modalities are treated as native simulation outputs, produced whether or not anyone is watching.

## Architecture

The lab runs inside **Unreal Engine 5.8**, with **MuJoCo** as the only physics engine. Our own plugin, `ELabMuJoCoPhysics`, builds one MuJoCo model from the robots and level objects placed in an Unreal level and steps it on a dedicated physics thread.

- **MuJoCo owns physics and time.** Unreal draws the state MuJoCo computed; motion and contacts are never simulated twice.
- **Robot cameras are sensors, the viewport is for people.** RGB and depth frames are captured on a schedule tied to physics steps and tagged with the step they show. The observer's camera and the UI never appear in them.
- **Two ways to run.** In real time, physics advances on its own and cameras deliver their latest frame. In external stepping, physics advances only when a client asks, and camera frames for those steps are rendered before the reply, so a policy always sees the state its action follows.
- **One interface for every client.** A local TCP API (`127.0.0.1:7600`) exposes model info, state, actuator and drive commands, stepping, camera frames, and recording; the [Python client](clients/python/README.md) wraps it. The in-viewport UI uses the same world functions.
- **Reproducible episodes.** Recordings store the model, joint positions, velocities, and controls at every recorded step, and optional camera frames, so an episode can be replayed and inspected later.

## Working with Training Projects

Training happens **outside the lab**. A research project depends on a specific lab version, drives the environment through the public interface, and keeps its algorithms, buffers, and checkpoints to itself. Rule-based controllers, learned policies, and human operators connect the same way.

| Concern | The lab provides | The training project owns |
| :--- | :--- | :--- |
| **Environment setup** | Robots, worlds, physics settings, sensors, initial states, seeds | Choosing the task and the observations it uses |
| **Execution** | Reset, stepping, observation and action specs, optional rewards, termination reasons | The learning algorithm, its loop, experience buffers, model updates, checkpoints |
| **Difficulty** | Varying friction, terrain, lighting, sensor noise, and recording the values actually applied | Deciding when and which conditions to use (curricula) |
| **Data** | Operator input, demonstrations and trajectories, per-sensor timestamps, export and replay | Curating the data and training imitation or VLA models on it |
| **Benchmarks** | Scenarios, allowed observations, termination rules, metrics and aggregation, result records | Loading the policy or controller under test |

Built-in components use the same public interface that users have. A custom task, reward, metric, benchmark, robot, world, or sensor lives in the user's own repository; no fork of the lab is needed.

## Tasks, Rewards, Metrics, and Benchmarks

*(Tasks, metrics, and rewards are in the Python client's `elab.tasks`, benchmarks in `elab.bench`.)* To let one task serve reinforcement learning, imitation learning, and classical control alike, **defining a goal is kept separate from producing a learning signal**. Take a patrol robot moving to a checkpoint:

| Component | Role | Checkpoint example |
| :--- | :--- | :--- |
| **Task** | Start conditions, goal, observation and action specs, success, failure, and termination | Success when the robot stays within 0.5 m of the checkpoint for 2 s |
| **Reward** *(optional)* | A score for learning, built from reusable terms or supplied by the user | Gain for closing distance, cost for energy used |
| **Metric** | What is measured, independent of any reward | Reached or not, time, path length, collisions, energy |
| **Benchmark** | A fixed, versioned protocol: task version, scenarios, allowed inputs, trial count, metrics and aggregation | Success rate over fixed start/goal pairs, with the median time of successful trials |

- Tasks run with no reward at all. Reward weights and their schedules belong to the training project.
- Two policies trained with different rewards are still comparable on the same benchmark. Ground-truth values the evaluator scores with, such as true body velocity or world position, reach the policy only if the task allows them.
- Changing a benchmark's sensors, success criteria, scenes, or aggregation makes a new benchmark with its own name and version.
- Every result records the task and benchmark versions, lab and asset versions, seeds, the applied environment settings, the policy identifier, and per-episode outcomes; for visual experiments also the renderer settings.

## Illustrative Domain: Autonomous Facility Patrol

To ground early development in a concrete operational problem, initial experiments focus on **autonomous patrol and inspection** within industrial and critical infrastructure settings (e.g., data centers and power facilities).

This domain provides a natural testbed for studying how constituent capabilities—such as locomotion, indoor navigation, sensor-based inspection, selective manipulation, and situational decision-making—can be developed and composed into coherent, safe autonomous missions.

### Experiment Path

Motor control comes first because it exercises contact, joint control, sensor timing, resets, and recording on small problems. What those experiments build is reused for spatial awareness and missions.

| Experiment | Question | What the platform keeps |
| :--- | :--- | :--- |
| **Pan-tilt camera** *(done in the Python prototype)* | Does a commanded pose put the target at the predicted pixel? | Joint control, camera calibration, frames tied to physics state |
| **Quadruped posture and velocity tracking** | Are speed commands followed when terrain or friction change? | Contact and balance analysis, condition variation, repeated evaluation |
| **Wheeled driving** | Do skid-steer and Ackermann robots track speed and turn commands on rough ground? | Drive control, slip and heading analysis |
| **Vision-based locomotion** | How do camera latency and occlusion affect stepping over obstacles? | RGB-D observations, sensor latency records, replay of failures |
| **Spatial awareness and navigation** | Can the robot localize, avoid obstacles, and reach a goal? | Maps and path records, collision and path-efficiency metrics |
| **Facility patrol and inspection** | Does it visit every point and actually observe what it must inspect? | Mission progress, inspection evidence, partial success and failure causes |

## Design Tenets

Embodied Expedition Lab is shaped by an iterative, problem-first research philosophy. Structure emerges from concrete scientific questions rather than premature abstraction.

- **Problem-Driven Evolution:** Capabilities and interfaces grow organically in response to genuine research bottlenecks.
- **Embodiment and Task Agnosticism:** Core abstractions avoid unnecessary assumptions about robot morphology, task granularity, or control architecture.
- **Separation of Concerns:** Physical simulation and task evaluation remain independent of policy learning and optimization loops.
- **Perception as a First-Class Capability:** Visual and proprioceptive observations are intrinsic to the simulation environment, independent of human-facing visualization.
- **Scientific Rigor:** Reproducibility, measurability, and inspectability are foundational requirements for every experiment.

## Project Status

> **Early-Stage Research Initiative**  
> The foundational simulation loop, a first task layer, and a benchmark runner are in place. Training examples are next.

**Working today**

- Robots: Unitree Go2 (MuJoCo Menagerie model with a simple stand controller), a skid-steer rover, and an Ackermann buggy, each with RGB-D cameras.
- Levels: flat ground, rolling hills, and a props level where Unreal objects become MuJoCo bodies the robots can push.
- External API with real-time and external stepping modes, resets with chosen poses and conditions, recording and replay, and a Python client.
- First task layer: tasks, metrics, and optional rewards in Python, with a go-to-point task for the wheeled robots.
- Training-library adapters: tasks as gym (classic API, e.g. RLlib 1.x) or gymnasium environments without depending on either; Python 3.9 to 3.11.
- Benchmark runner: fixed scenario sets, aggregated scores with confidence intervals, resumable runs, and result records with versions, scene fingerprint, and seeds; a first go-to-point benchmark on the hills.
- Failed episodes are recorded during benchmark runs and replay in the viewport with their outcome, goal, and contact and failure marks on the timeline.
- An in-viewport application UI: robot and camera lists, a player for live and replayed runs, settings, actuator and drive channel tiles, a mini-map, live graphs, and a heading tape.
- Builds for Windows and Linux; several headless worlds run side by side (`python -m elab.launch`) for training and benchmarks.

**Getting started**

1. Download the build for your system from the [Releases](https://github.com/RETELLIGENCE-IWEN/embodied-expedition-lab/releases) page and unpack it.
   - Windows: run `ExpeditionLab.exe`.
   - Linux (x86-64 with a Vulkan GPU driver): run `./ExpeditionLab.sh`.
2. It opens the rolling hills level; to open another, give its name: `ExpeditionLab.exe ELab_Flat` (`ELab_Flat`, `ELab_Hills`, `ELab_Props`). Hold the right mouse button to look around; `F10` opens the settings.
3. To drive the simulation from code, install the [Python client](clients/python/README.md) (`pip install -e clients/python`) and connect while the lab is running. For training, start several worlds without windows: `python -m elab.launch start --app <unpacked build> --worlds 4`.

The Unreal project and the physics plugin are developed in a separate repository; this one holds the Python client and documentation, and the Releases hold the builds.
