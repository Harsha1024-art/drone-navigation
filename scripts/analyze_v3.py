"""Course-level bootstrap for the guidance study, and exact paired tests for the flights."""
import csv, json, math
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; load = lambda n: list(csv.DictReader((ROOT/'results'/n).open())); out = {'plan': 'docs/v3_plan.md', 'planning': [], 'flight': []}
rows = load('v3_guidance_test.csv'); ppo = 'PPO, varied courses'; rng = np.random.default_rng(0); courses = sorted({int(r['course']) for r in rows}); draw = rng.integers(len(courses), size=(10000, len(courses)))
cell = {}
for r in rows: cell.setdefault((r['guidance'], int(r['budget'])), {})[int(r['course']), int(r['repeat'])] = (r['found'] == 'True', float(r['length_m'] or 'nan'), float(r['seconds']))
names = list(dict.fromkeys(r['guidance'] for r in rows)); budgets = sorted({b for _, b in cell})


def ci(d): m = d[draw]; s = np.nanmean(m, axis=1); return [round(float(x), 4) for x in np.quantile(s, (.025, .975))]


for b in budgets:
    rate = {n: np.array([np.mean([cell[n, b][c, k][0] for k in range(3)]) for c in courses]) for n in names}
    keys = [k for k in cell[ppo, b] if all(cell[n, b][k][0] for n in names)]
    for n in names:
        e = {'budget': b, 'guidance': n, 'found_rate': round(float(rate[n].mean()), 4), 'found': int(round(rate[n].sum()*3)), 'n': 3*len(courses), 'mean_length_all_solved_m': round(float(np.mean([cell[n, b][k][1] for k in keys])), 3), 'n_all_solved': len(keys),
             'mean_seconds': round(float(np.mean([v[2] for v in cell[n, b].values()])), 4)}
        if n != ppo:
            e['ppo_minus_this_found'] = round(float((rate[ppo]-rate[n]).mean()), 4); e['ci95'] = ci(rate[ppo]-rate[n])
            by = {}
            for k in keys: by.setdefault(k[0], []).append(cell[ppo, b][k][1]-cell[n, b][k][1])
            d = np.array([np.mean(by[c]) if c in by else np.nan for c in courses]); e['ppo_minus_this_length_m'] = round(float(np.nanmean(d)), 3); e['length_ci95'] = ci(d)
        out['planning'].append(e); print(e)

# Not in the plan: guidance costs time, so also compare PPO with a larger unguided budget that still took less time (v3_guidance_timing.csv, one process, development courses).
timing = load('v3_guidance_timing.csv'); sec = lambda n, b: float(np.mean([float(r['seconds']) for r in timing if r['guidance'] == n and int(r['budget']) == b])); out['unplanned_time_matched'] = []
rate_of = lambda n, b: np.array([np.mean([cell[n, b][c, k][0] for k in range(3)]) for c in courses])
for a, b in ((100, 200), (200, 400)):
    d = rate_of(ppo, a)-rate_of('none', b); e = {'ppo_budget': a, 'ppo_seconds': round(sec(ppo, a), 4), 'none_budget': b, 'none_seconds': round(sec('none', b), 4), 'ppo_minus_none_found': round(float(d.mean()), 4), 'ci95': ci(d)}; out['unplanned_time_matched'].append(e); print(e)


def paired(label, a, b):
    g = sum(b[k] and not a[k] for k in a); l = sum(a[k] and not b[k] for k in a); n = g+l; p = min(1., 2*sum(math.comb(n, i) for i in range(min(g, l)+1))/2**n) if n else 1.
    e = {'comparison': label, 'n': len(a), 'a_clean': sum(a.values()), 'b_clean': sum(b.values()), 'b_only': g, 'a_only': l, 'exact_p': float(f'{p:.3g}')}; out['flight'].append(e); print(e)


pick = lambda R, arm, m: {r['seed']: r['clean_success'] == 'True' for r in R if r['arm'] == arm and r['algorithm'] == m}
G, M, h = load('v3_guided.csv'), load('v3_methods.csv'), 'PPO-guided RRT*'
for arm, m in (('none', 'RRT*'), ('random', h), ('goal rule', h)): paired(f'guided flight: {arm} -> PPO', pick(G, arm, m), pick(G, ppo, h))
for m in ('A*', 'RRT', 'RRT*', h): paired(f'{m}: fixed -> replanned', pick(M, 'fixed route', m), pick(M, 'replanned', m))
for m in ('DQN', 'PPO'): paired(f'{m}: original-arena -> varied-course training', pick(M, 'trained on original arena', m), pick(M, 'trained on varied courses', m))
for m in ('A*', 'RRT', 'RRT*', 'DQN', 'PPO'): paired(f'{m} -> hybrid (replanned)', pick(M, 'replanned' if m not in ('DQN', 'PPO') else 'trained on varied courses', m), pick(M, 'replanned', h))
(ROOT/'results/v3_statistics.json').write_text(json.dumps(out, indent=1)+'\n')
