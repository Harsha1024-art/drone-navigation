"""Second-round matched experiments on benchmark seeds 1-20 in all three families.

Parts, each saved to its own CSV plus metadata:
  policies    old and new DQN/PPO checkpoints flying directly
  guidance    does the learned policy help RRT*? Equal 1,200-iteration budget in every arm
  vehicle     all six methods on the quadrotor model
  starts      all six methods from seeded random starts (same goal)
  perception  geometry-ID labels versus ID-free sensing in the safety gate
  realtime    replanning with a 500-iteration RRT*/hybrid budget that fits the 1 s period
  freshcheck  pre-command check on or off, with contacts attributed to static or moving bodies
"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'src'))
from drone_nav.experiment import grid, run_cases, save, summarize, METHODS, PLANNERS

FAMILIES, SEEDS = (0, 1, 2), range(1, 21)


def cases(part, s):
    learned = {'dqn_model': s['dqn_model'], 'ppo_model': s['ppo_model'], 'policy_interval': 10, 'policy_mode': s['ppo_mode'], 'hybrid_ray_model': 'analytic'}
    replan = {'margin': .65, 'replan_period_s': 1.}
    if part == 'policies':
        return grid([{'arm': 'pilot checkpoint'}, {'arm': 'retrained checkpoint', **learned}], ('DQN', 'PPO'), FAMILIES, SEEDS)
    if part == 'guidance':
        same = {'rrt_star_iterations': 1200, 'hybrid_iterations': 1200}
        return (grid([{'arm': 'no guidance', **same}], ('RRT*',), FAMILIES, SEEDS)
                + grid([{'arm': 'uniform random guidance', 'hybrid_policy': 'uniform', **same}, {'arm': 'pilot PPO guidance', **same},
                        {'arm': 'retrained PPO guidance', **learned, **same}], ('PPO-guided RRT*',), FAMILIES, SEEDS))
    if part == 'vehicle':
        return grid([{'arm': 'quadrotor, replan', 'vehicle': 'quadrotor', **learned, **replan}], METHODS, FAMILIES, SEEDS)
    if part == 'realtime':
        return grid([{'arm': 'replan, 500 iterations', **learned, **replan, 'rrt_star_iterations': 500, 'hybrid_iterations': 500}], ('RRT*', 'PPO-guided RRT*'), FAMILIES, SEEDS)
    if part == 'starts':
        return grid([{'arm': 'random starts, replan', 'random_start': True, **learned, **replan}], METHODS, FAMILIES, SEEDS)
    if part == 'perception':
        arms = [{'arm': 'geometry-ID labels'}, {'arm': 'LiDAR only, no IDs', 'perception': {'use_camera': False}}, {'arm': 'LiDAR + camera, no IDs', 'perception': {}},
                {'arm': 'no IDs, 30% missed + 30% dropout', 'perception': {'miss_rate': .3, 'lidar_dropout': .3}}]
        return grid([{**a, 'margin': .65} for a in arms], ('A*', 'RRT'), FAMILIES, SEEDS)
    if part == 'freshcheck':
        return grid([{'arm': 'check on'}, {'arm': 'check off', 'fresh_check': False}], ('goal-seeking control', 'A*'), FAMILIES, SEEDS)
    raise ValueError(part)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('part'); ap.add_argument('--selected', default='models/selected_v2.json'); ap.add_argument('--workers', type=int, default=8); ap.add_argument('--suffix', default=''); a = ap.parse_args()
    started = time.time(); selected = json.loads((ROOT/a.selected).read_text()); todo = cases(a.part, selected); rows = run_cases(todo, a.workers)
    arms = {c['arm']: {k: v for k, v in c.items() if k not in ('algorithm', 'family', 'seed')} for c in todo}
    save(rows, f'results/v2_{a.part}{a.suffix}.csv', {'part': a.part, 'arms': arms, 'selected_checkpoints': selected, 'families': FAMILIES, 'seeds': list(SEEDS)}, started)
    summarize(rows); print(f'{time.time()-started:.0f} s')
