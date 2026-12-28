"""Fixed-snapshot versus periodically replanned routes, crossed with planning margin.

Every arm uses the same seeds, trajectories, control loop, safety settings, and search budget.
  --stage dev   compares periods and margins on development seeds 101-106 only
  --stage dev2  repeats that with the switch-only-if-better rule, for all four planners
  --stage test  runs the chosen settings on benchmark seeds 1-20
"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from drone_nav.experiment import grid, run_cases, save, summarize, PLANNERS

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=('dev', 'dev2', 'test'), required=True); ap.add_argument('--period', type=float, default=1.)
    ap.add_argument('--margin', type=float, default=.65); ap.add_argument('--methods', nargs='+', choices=PLANNERS, default=PLANNERS); ap.add_argument('--ppo-model'); ap.add_argument('--hybrid-ray-model', default='approximate')
    ap.add_argument('--workers', type=int, default=8); ap.add_argument('--output', required=True); a = ap.parse_args(); started = time.time()
    if a.stage == 'dev':
        arms = [{'arm': 'fixed m.24'}]+[{'arm': f'replan {p}s m.24', 'replan_period_s': p} for p in (1., 2.)]
        for m in (.5, .65, .8): arms += [{'arm': f'fixed m{m}', 'margin': m}, {'arm': f'replan 1s m{m}', 'margin': m, 'replan_period_s': 1.}]
        arms = [{**x, 'adoption': 'always'} for x in arms]
        methods, seeds = ('A*', 'RRT'), range(101, 107)
    elif a.stage == 'dev2':
        arms = []
        for m in (.24, .5, .65):
            arms += [{'arm': f'fixed m{m}', 'margin': m}]+[{'arm': f'improve {p}s m{m}', 'margin': m, 'replan_period_s': p} for p in (1., 2.)]
        methods, seeds = PLANNERS, range(101, 107)
    else:
        arms = [{'arm': 'fixed, original margin'}, {'arm': 'replan, original margin', 'replan_period_s': a.period},
                {'arm': 'fixed, wide margin', 'margin': a.margin}, {'arm': 'replan, wide margin', 'margin': a.margin, 'replan_period_s': a.period},
                {'arm': 'replan from LiDAR tracks, wide margin', 'margin': a.margin, 'replan_period_s': a.period, 'obstacle_source': 'lidar'}]
        methods, seeds = a.methods, range(1, 21)
    if a.ppo_model: arms = [{**x, 'ppo_model': a.ppo_model, 'hybrid_ray_model': a.hybrid_ray_model} for x in arms]
    rows = run_cases(grid(arms, methods, (0, 1, 2), seeds), a.workers); save(rows, a.output, {'stage': a.stage, 'arms': arms, 'methods': methods, 'families': [0, 1, 2], 'seeds': list(seeds)}, started)
    summarize(rows); print(f'{time.time()-started:.0f} s')
