"""Uncontended planner timing: one process, 15 snapshots, both budgets. Run on an idle machine."""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'src'))
from drone_nav.experiment import DEFAULTS, PLANNERS, planner_factory, save
from drone_nav.pilot import START, GOAL
from drone_nav.planning import make_world
from drone_nav.scenario import moving_obstacle_position
if __name__ == '__main__':
    started = time.time(); s = json.loads((ROOT/'models/selected_v2.json').read_text()); rows = []
    for label, n in (('full budget', {}), ('500 iterations', {'rrt_star_iterations': 500, 'hybrid_iterations': 500})):
        c = {**DEFAULTS, 'ppo_model': s['ppo_model'], 'hybrid_ray_model': 'analytic', **n}
        for name in PLANNERS if not n else ('RRT*', 'PPO-guided RRT*'):
            make = planner_factory(name, c)
            for family in (0, 1, 2):
                for seed in range(1, 6):
                    world = make_world([moving_obstacle_position(0, seed, i, family) for i in (0, 1)], .65); t = time.perf_counter(); route = make(world, seed).plan(START, GOAL)
                    rows.append({'budget': label, 'algorithm': name, 'family': family, 'seed': seed, 'seconds': time.perf_counter()-t, 'found': bool(route)})
            g = [r for r in rows if r['algorithm'] == name and r['budget'] == label]; print(f"{label:16s} {name:16s} mean {np.mean([r['seconds'] for r in g]):.3f} s  max {max(r['seconds'] for r in g):.3f} s  found {sum(r['found'] for r in g)}/15")
    save(rows, 'results/v2_planner_timing.csv', {'margin': .65, 'processes': 1}, started)
