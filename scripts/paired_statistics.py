"""Exact paired (McNemar) tests and Wilson intervals on clean reach, computed from saved CSVs."""
import csv, json, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
load = lambda n: list(csv.DictReader((ROOT/'results'/n).open()))
R = load('replanning_test_classical.csv')+load('replanning_test_hybrid.csv'); G = load('v2_guidance.csv'); P = load('v2_perception.csv'); D = load('v2_policies.csv')


def pick(rows, arm, alg, unseen=False): return {(r['scenario_family'], r['seed']): r['clean_success'] == 'True' for r in rows if r['arm'] == arm and r['algorithm'] == alg and not (unseen and int(r['seed']) <= 10)}


def compare(label, a, b):
    gain = sum(b[k] and not a[k] for k in a); loss = sum(a[k] and not b[k] for k in a); n = gain+loss
    p = min(1., 2*sum(math.comb(n, i) for i in range(min(gain, loss)+1))/2**n) if n else 1.
    out = {'comparison': label, 'n': len(a), 'a_clean': sum(a.values()), 'b_clean': sum(b.values()), 'b_only': gain, 'a_only': loss, 'exact_p': round(p, 5)}; print(out); return out


def wilson(k, n, z=1.96): c = (k+z*z/2)/(n+z*z); h = z/(n+z*z)*math.sqrt(k*(n-k)/n+z*z/4); return round(c-h, 3), round(c+h, 3)


rows = []; h = 'PPO-guided RRT*'; f0, f1, r0, r1 = 'fixed, original margin', 'fixed, wide margin', 'replan, original margin', 'replan, wide margin'
for m in ('A*', 'RRT', 'RRT*', h):
    for x, y in ((f0, r0), (f0, f1), (f1, r1), (f0, r1)): rows.append(compare(f'{m}: {x} -> {y}', pick(R, x, m), pick(R, y, m)))
    rows.append(compare(f'{m}: {f0} -> {r1}, seeds 11-20 only', pick(R, f0, m, True), pick(R, r1, m, True)))
new = pick(G, 'retrained PPO guidance', h)
for arm, m in (('no guidance', 'RRT*'), ('uniform random guidance', h), ('pilot PPO guidance', h)): rows.append(compare(f'guidance: {arm} -> retrained PPO', pick(G, arm, m), new))
for m in ('A*', 'RRT'): rows.append(compare(f'{m}: geometry-ID labels -> LiDAR + camera, no IDs', pick(P, 'geometry-ID labels', m), pick(P, 'LiDAR + camera, no IDs', m)))
for m in ('DQN', 'PPO'): rows.append(compare(f'{m}: pilot -> retrained', pick(D, 'pilot checkpoint', m), pick(D, 'retrained checkpoint', m)))
(ROOT/'results/v2_paired_statistics.json').write_text(json.dumps({'note': 'Exploratory, not corrected for multiple comparisons. Planner seeds repeat across families, so cases are not fully independent.', 'wilson95_60_of_60': wilson(60, 60), 'wilson95_54_of_60': wilson(54, 60), 'tests': rows}, indent=2)+'\n'); print(wilson(60, 60), wilson(54, 60))
