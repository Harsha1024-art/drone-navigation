"""Why do some courses defeat every planner? Changes one thing at a time on already-used benchmark courses 1-100.

Exploratory: these courses have been seen, so nothing here confirms a fix. The replanned arm of
v3_methods.csv is the reference and is flown again as 'as benchmarked'.
"""
import argparse, collections, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from drone_nav.experiment import grid, run_cases, save, summarize
from run_benchmark_v3 import cases
import json
ROOT = Path(__file__).resolve().parents[1]
CHANGES = {'as benchmarked': {}, 'no movers': {'without_movers': True}, 'no hold gate': {'hold_gate': False}, 'twice the time': {'max_steps': 4000},
           'static push from 0.65 m': {'static_avoid_radius': .65}, 'static push from 0.5 m': {'static_avoid_radius': .5}, 'margin 0.85 m': {'margin': .85}, 'slide': {'avoid_mode': 'slide'}}
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--courses', type=int, nargs='+', required=True); ap.add_argument('--output', required=True); a = ap.parse_args(); t = time.time()
    base = next(c for c in cases('methods', json.loads((ROOT/'models/selected_v3.json').read_text())) if c['arm'] == 'replanned'); base = {k: v for k, v in base.items() if k not in ('algorithm', 'family', 'seed')}
    # RRT* at 1,000 iterations keeps this quick; the benchmark used 3,500
    arms = [{**base, 'rrt_star_iterations': 1000, **change, 'arm': n} for n, change in CHANGES.items()]
    rows = run_cases(grid(arms, ('A*', 'RRT', 'RRT*', 'PPO-guided RRT*'), (0,), a.courses), 9); save(rows, a.output, {'arms': arms, 'courses': a.courses}, t); summarize(rows)
    print('\nclean reaches per course (of 4 planners)'); n = collections.Counter((r['arm'], r['seed']) for r in rows if r['clean_success'])
    for arm in CHANGES: print(f'{arm:26s}', *(f'{s}:{n[arm, s]}' for s in a.courses), ' stalled at end:', sum(r['last_5s_extent_m'] < .3 and not r['success'] for r in rows if r['arm'] == arm))
    print(f'{time.time()-t:.0f} s')
