"""The default code path must still reproduce the saved three-family pilot benchmark."""
import csv
import unittest
from multiprocessing import Pool
import numpy as np
from drone_nav.pilot import MujocoPilot, ROOT, START, GOAL
from drone_nav.planning import AStar3D, RRT3D, RRTStar3D, PPOGuidedRRTStar, make_world
from drone_nav.scenario import moving_obstacle_position
from drone_nav.numpy_rl import DQN, PPO


def check(r):
    """Rerun one saved row; return None if it matches, else a description of the difference."""
    seed, family, name = int(r['seed']), int(r['scenario_family']), r['algorithm']
    world = make_world([moving_obstacle_position(0, seed, i, family) for i in (0, 1)]); sim = MujocoPilot(seed, True, family)
    ppo = lambda: PPO.load(ROOT/'models/ppo_seed_44.npz')
    if name == 'DQN': sim.set_policy(DQN.load(ROOT/'models/dqn_seed_44.npz'), 'dqn')
    elif name == 'PPO': sim.set_policy(ppo(), 'ppo')
    else:
        planner = {'A*': lambda: AStar3D(world), 'RRT': lambda: RRT3D(world, seed=seed), 'RRT*': lambda: RRTStar3D(world, seed=seed),
                   'PPO-guided RRT*': lambda: PPOGuidedRRTStar(world, ppo(), seed=seed, iterations=1200)}[name]()
        route = planner.plan(START, GOAL)
        if route: sim.set_route(route)
    got, _ = sim.run(1600)
    same = (str(got['success']) == r['success'] and got['steps'] == int(r['steps']) and got['collision_steps'] == int(r['collision_steps'])
            and got['safety_hold_steps'] == int(r['safety_hold_steps']) and np.isclose(got['path_length_m'], float(r['path_length_m']), atol=1e-6))
    return None if same else (name, family, seed, got['steps'], r['steps'], got['path_length_m'], r['path_length_m'])


class SavedBenchmark(unittest.TestCase):
    def test_all_90_rows(self):
        with open(ROOT/'results/multifamily_benchmark.csv') as f: rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 90)
        with Pool(8) as pool: results = pool.map(check, rows, chunksize=2)
        self.assertEqual([r for r in results if r], [])


if __name__ == '__main__': unittest.main()
