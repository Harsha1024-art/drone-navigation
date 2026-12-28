"""Run the six methods across several seeded dynamic-obstacle families."""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone_nav.pilot import MujocoPilot
from drone_nav.planning import AStar3D, RRT3D, RRTStar3D, PPOGuidedRRTStar, CollisionWorld, Obstacle
from drone_nav.scenario import moving_obstacle_position
from drone_nav.numpy_rl import DQN, PPO

START = np.array([-4., -3., 1.3])
GOAL = np.array([4.2, 3.9, 1.8])


def run(families, seeds, output):
    dqn = DQN.load(ROOT / "models/dqn_seed_44.npz")
    ppo = PPO.load(ROOT / "models/ppo_seed_44.npz")
    rows = []
    for family in families:
        for seed in seeds:
            c0 = moving_obstacle_position(0, seed, 0, family)
            c1 = moving_obstacle_position(0, seed, 1, family)
            world = CollisionWorld([
                Obstacle((0, .2, 1.45), .42, 1.45),
                Obstacle((-2, 2.7, 1.15), .48, 1.15),
                Obstacle(c0, .38), Obstacle(c1, .34),
            ])
            methods = [
                ("A*", lambda: AStar3D(world)),
                ("RRT", lambda: RRT3D(world, seed=seed)),
                ("RRT*", lambda: RRTStar3D(world, seed=seed)),
                ("PPO-guided RRT*", lambda: PPOGuidedRRTStar(world, ppo, seed=seed, iterations=1200)),
            ]
            for name, maker in methods:
                planner = maker()
                started = time.perf_counter()
                route = planner.plan(START, GOAL)
                plan_s = time.perf_counter() - started
                sim = MujocoPilot(seed, True, family)
                if route:
                    sim.set_route(route)
                result, _ = sim.run(steps=1600, render=False)
                rows.append({"algorithm": name, **result, "planning_time_s": plan_s,
                             "route_valid": bool(route) and all(world.edge_free(a, b) for a, b in zip(route, route[1:]))})
                print(rows[-1], flush=True)
            for name, agent, kind in [("DQN", dqn, "dqn"), ("PPO", ppo, "ppo")]:
                sim = MujocoPilot(seed, True, family)
                sim.set_policy(agent, kind)
                result, _ = sim.run(steps=1600, render=False)
                rows.append({"algorithm": name, **result, "planning_time_s": 0.0, "route_valid": "n/a"})
                print(rows[-1], flush=True)
    output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--families", nargs="+", type=int, choices=(0, 1, 2), default=(0, 1, 2))
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--seed-count", type=int, default=5)
    parser.add_argument("--output", default="results/multifamily_benchmark.csv")
    args = parser.parse_args()
    run(args.families, range(args.seed_start, args.seed_start + args.seed_count), args.output)
