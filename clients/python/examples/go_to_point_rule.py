"""The GoToPoint task with a simple rule-based controller: turn towards the goal, slow down near it.

Run while ELab_Hills (or ELab_Flat) is playing:
    python examples/go_to_point_rule.py [episodes] [--robot Rover] [--out results.jsonl]
Each episode's result (outcome, metrics, scenario, applied settings) is printed and, with --out,
written as one JSON line.
"""

import argparse
import json
import math

import numpy as np

import elab
from elab.tasks import GoToPoint, TaskEnv, go_to_point_reward


def rule_policy(obs: np.ndarray) -> np.ndarray:
    distance, sin_b, cos_b = obs[0], obs[1], obs[2]
    bearing = math.degrees(math.atan2(sin_b, cos_b))           # + = goal to the right
    turn = np.clip(bearing / 45.0, -1.0, 1.0)
    facing = max(0.0, cos_b)                                    # drive forward only when roughly facing it
    speed = np.clip(distance / 2.0, 0.0, 1.0) * facing ** 2
    if distance < 0.2:
        speed, turn = 0.0, 0.0
    return np.array([speed, turn], dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("episodes", type=int, nargs="?", default=5)
    parser.add_argument("--robot", default="Rover")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    with elab.connect() as sim:
        env = TaskEnv(sim, GoToPoint(robot=args.robot), reward=go_to_point_reward())
        out = open(args.out, "w") if args.out else None
        try:
            for seed in range(args.episodes):
                obs, info = env.reset(seed=seed)
                while True:
                    obs, reward, terminated, truncated, info = env.step(rule_policy(obs))
                    if terminated or truncated:
                        break
                r = info["episode"]
                m = r.metrics
                print(f"seed {seed}: {r.outcome:8s} ({r.reason}) in {r.sim_time:5.2f} s, path {m['path_length_m']:.2f} m, "
                      f"efficiency {m['path_efficiency']:.2f}, energy {m['energy_j']:.1f} J, collisions {m['collisions']}, "
                      f"reward {r.total_reward:.2f}, wall {r.wall_time:.1f} s")
                if out:
                    out.write(json.dumps(r.to_dict()) + "\n")
        finally:
            env.close()
            if out:
                out.close()


if __name__ == "__main__":
    main()
