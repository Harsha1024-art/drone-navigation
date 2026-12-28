"""Does PPO guidance help RRT*? Planning only, on many generated courses with movers frozen at t=0.

All arms get the same courses, planner seeds and iteration budgets. Policy lookups cost time,
so seconds per search are recorded too. Controls: no guidance, uniform random directions, and
a hand-written rule that prefers directions pointing at the goal.
"""
import argparse, json, os, sys, time
for v in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(v, '1')
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'src'))
from drone_nav.experiment import DEFAULTS, planner_factory, save
from drone_nav.layout import make_layout

MARGIN = .65; ANALYTIC = {'hybrid_ray_model': 'analytic'}


def arms(ppo_v3):
    out = {'none': {}, 'random': {'hybrid_policy': 'uniform'}, 'goal rule': {'hybrid_policy': 'goal_heuristic'},
           'PPO, original arena': {'ppo_model': 'models/ppo_v2_seed_53.npz', **ANALYTIC}}
    if ppo_v3: out['PPO, varied courses'] = {'ppo_model': ppo_v3, **ANALYTIC}
    return out


def one(job):
    seed, budgets, repeats, table = job; layout = make_layout(seed); rows = []; world = layout.world(layout.centers(0), MARGIN); start, goal = np.asarray(layout.start), np.asarray(layout.goal)
    for budget in budgets:
        for name, opts in table.items():
            c = {**DEFAULTS, **opts, 'rrt_star_iterations': budget, 'hybrid_iterations': budget}; make = planner_factory('RRT*' if name == 'none' else 'PPO-guided RRT*', c)
            for k in range(repeats):
                t = time.perf_counter(); route = make(world, seed*100+k).plan(start, goal); dt = time.perf_counter()-t
                rows.append({'course': seed, 'repeat': k, 'budget': budget, 'guidance': name, 'found': bool(route), 'length_m': float(sum(np.linalg.norm(b-a) for a, b in zip(route, route[1:]))) if route else '', 'seconds': dt,
                             'pillars': len(layout.pillars), 'movers': len(layout.movers)})
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=('dev', 'test'), required=True); ap.add_argument('--ppo'); ap.add_argument('--budgets', type=int, nargs='+', default=[100, 200, 400, 800])
    ap.add_argument('--workers', type=int, default=8); ap.add_argument('--output', required=True); a = ap.parse_args(); started = time.time()
    seeds = range(3001, 3041) if a.stage == 'dev' else range(1, 301); table = arms(a.ppo); repeats = 3
    with Pool(a.workers) as pool: rows = [r for part in pool.imap(one, [(s, a.budgets, repeats, table) for s in seeds]) for r in part]
    save(rows, a.output, {'stage': a.stage, 'arms': table, 'budgets': a.budgets, 'courses': [seeds[0], seeds[-1]], 'repeats': repeats, 'margin': MARGIN}, started)
    print(f"{'guidance':22s}"+''.join(f'{b:>22d}' for b in a.budgets)+'   (routes found, mean length on courses solved by all)')
    for name in table:
        line = f'{name:22s}'
        for b in a.budgets:
            cells = {n: {(r['course'], r['repeat']): r for r in rows if r['guidance'] == n and r['budget'] == b} for n in table}; common = [k for k in cells[name] if all(cells[n][k]['found'] for n in table)]
            g = cells[name]; line += f"{sum(r['found'] for r in g.values()):7d}/{len(g)}{np.mean([g[k]['length_m'] for k in common]) if common else float('nan'):8.2f}m"
        print(line)
    print(f'{time.time()-started:.0f} s')
