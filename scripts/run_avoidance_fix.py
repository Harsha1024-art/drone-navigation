"""Avoidance-layer fix: choose on development courses (dev), confirm on unused ones (test). See docs/v4_plan.md."""
import argparse, csv, json, math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from drone_nav.experiment import grid, run_cases, save, summarize, PLANNERS
from run_benchmark_v3 import cases, ROOT
OPTIONS = {'original push': {}, 'static push from 0.65 m': {'static_avoid_radius': .65}, 'static push from 0.5 m': {'static_avoid_radius': .5}, 'slide': {'avoid_mode': 'slide'}}


def arms_from(source, algorithm, **more):
    base = next(c for c in cases('methods', json.loads((ROOT/'models/selected_v3.json').read_text())) if c['arm'] == source and c['algorithm'] == algorithm)
    return {k: v for k, v in base.items() if k not in ('algorithm', 'family', 'seed')} | more


def compare(rows, chosen):
    rng = np.random.default_rng(0); courses = sorted({r['seed'] for r in rows}); draw = rng.integers(len(courses), size=(10000, len(courses))); out = {}
    get = lambda arm, m, key: np.array([next(key(r) for r in rows if r['arm'] == arm and r['algorithm'] == m and r['seed'] == s) for s in courses], float)
    clean, touch = (lambda r: r['clean_success']), (lambda r: r['collision_steps'] > 0)
    for label, key in (('clean', clean), ('contact runs', touch)):
        a, b = (np.mean([get(arm, m, key) for m in PLANNERS], axis=0) for arm in ('original push', chosen)); d = b-a
        out[f'planners, {label}'] = {'original': round(a.mean(), 4), 'chosen': round(b.mean(), 4), 'difference': round(d.mean(), 4), 'ci95': [round(float(x), 4) for x in np.quantile(d[draw].mean(axis=1), (.025, .975))]}
    for m in dict.fromkeys(r['algorithm'] for r in rows):
        a, b = get('original push', m, clean), get(chosen, m, clean); g, l = int(((b == 1) & (a == 0)).sum()), int(((a == 1) & (b == 0)).sum()); n = g+l
        out[m] = {'original': int(a.sum()), 'chosen': int(b.sum()), 'gained': g, 'lost': l, 'exact_p': float(f'{min(1., 2*sum(math.comb(n, i) for i in range(min(g, l)+1))/2**n) if n else 1.:.3g}'),
                  'contact_runs': [int(get(arm, m, touch).sum()) for arm in ('original push', chosen)]}
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=('dev', 'test')); ap.add_argument('--chosen', choices=list(OPTIONS)[1:]); ap.add_argument('--output', required=True); ap.add_argument('--workers', type=int, default=9); a = ap.parse_args(); t = time.time()
    if a.stage == 'dev':
        arms = [arms_from('replanned', 'A*', **o, arm=n, rrt_star_iterations=1000) for n, o in OPTIONS.items()]; todo = grid(arms, PLANNERS, (0,), range(3001, 3061))
    else:
        if not a.chosen: ap.error('test needs --chosen')
        pick = {n: OPTIONS[n] for n in ('original push', a.chosen)}; courses = range(301, 401)
        arms = [arms_from('replanned', 'A*', **o, arm=n) for n, o in pick.items()]; todo = grid(arms, PLANNERS, (0,), courses)
        todo += grid([arms_from('trained on varied courses', 'PPO', **o, arm=n) for n, o in pick.items()], ('DQN', 'PPO'), (0,), courses)
    rows = run_cases(todo, a.workers); save(rows, a.output, {'stage': a.stage, 'arms': arms, 'chosen': a.chosen}, t); summarize(rows)
    if a.stage == 'dev':
        for n in OPTIONS: g = [r for r in rows if r['arm'] == n]; print(f"{n:26s} clean {sum(r['clean_success'] for r in g)}/{len(g)}  contact runs {sum(r['collision_steps'] > 0 for r in g)}")
    else:
        s = compare(rows, a.chosen); (ROOT/a.output).with_name(Path(a.output).stem+'_statistics.json').write_text(json.dumps(s, indent=1)+'\n'); print(json.dumps(s, indent=1))
    print(f'{time.time()-t:.0f} s')
