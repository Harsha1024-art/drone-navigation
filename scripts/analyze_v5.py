"""Statistics and tables for the final round. Writes v5_statistics.json, v5_summary.json (used by the application) and docs/v5_tables.md."""
import csv, json, math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; R = ROOT/'results'; rng = np.random.default_rng(20261229); METHODS = ('APF', 'A*', 'RRT', 'RRT*', 'DQN', 'PPO', 'PPO-guided RRT*'); PLACES = {'arena': 'Arena', 'kollwitz': 'Neighbourhood', 'kollwitz-busy': 'Neighbourhood, busy'}


def load(name):
    out = []
    for r in csv.DictReader((R/f'{name}.csv').open()):
        for k, v in r.items():
            if k in ('arm', 'method', 'environment', 'vehicle', 'outcome', 'final_position'): continue
            r[k] = {'True': True, 'False': False}.get(v) if v in ('True', 'False') else float(v) if v != '' else None
        out.append(r)
    return out


def wilson(k, n, z=1.96): p = k/n; c = (p+z*z/2/n)/(1+z*z/n); h = z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n); return [100*(c-h), 100*(c+h)]
def mcnemar(b, c): n = b+c; return 1. if n == 0 else min(1., 2*sum(math.comb(n, i) for i in range(min(b, c)+1))/2**n)
def key(r): return (r['environment'], int(r['seed']))
def pair(a, b, field='clean'):
    """a minus b on the same missions, with a bootstrap interval over missions."""
    A, B = {key(r): r for r in a}, {key(r): r for r in b}; ks = sorted(A.keys() & B.keys()); assert len(ks) == len(A) == len(B), (len(ks), len(A), len(B)); d = np.array([float(A[k][field])-float(B[k][field]) for k in ks]); boots = d[rng.integers(len(d), size=(10000, len(d)))].mean(axis=1); s = 100 if field == 'clean' else 1
    out = {'n': len(d), 'difference': s*d.mean(), 'interval': [s*x for x in np.quantile(boots, [.025, .975])]}
    if field == 'clean': b_, c_ = int((d > 0).sum()), int((d < 0).sum()); out |= {'only_first': b_, 'only_second': c_, 'p': mcnemar(b_, c_)}
    return out
def both(a, b, field):
    """Paired difference restricted to missions both arms completed cleanly."""
    ok = {key(r) for r in a if r['clean']} & {key(r) for r in b if r['clean']}; return pair([r for r in a if key(r) in ok], [r for r in b if key(r) in ok], field) if len(ok) > 2 else None
def describe(g):
    n = len(g); c = lambda o: sum(r['outcome'] == o for r in g); ok = [r for r in g if r['clean']]; med = lambda f: float(np.median([r[f] for r in ok])) if ok else None; mean = lambda f, q=ok: float(np.mean([r[f] for r in q])) if q else None
    return {'flights': n, 'clean': c('completed'), 'clean_interval': wilson(c('completed'), n), 'flights_with_contact': sum(r['contact_events'] > 0 for r in g), 'contact_events': int(sum(r['contact_events'] for r in g)), 'contact_steps': int(sum(r['contact_steps'] for r in g)), 'mover_contact_events': int(sum(r['mover_contact_events'] for r in g)), 'timeout': c('timeout'), 'ground_crash': c('ground_crash'), 'battery_depleted': c('battery_depleted'), 'landed_early': c('landed_low_battery')+c('landed_after_contact'), 'completed_with_contact': c('completed_with_contact'),
            'time_s': mean('time_s'), 'path_m': mean('path_length_m'), 'energy_kj': None if not ok else mean('energy_j')/1000, 'energy_j_per_m': None if not ok else float(np.mean([r['energy_j']/r['reference_m'] for r in ok])), 'median_static_clearance_m': med('min_static_clearance_m'), 'median_mover_clearance_m': med('min_mover_clearance_m'), 'close_passes': sum(r['min_mover_clearance_m'] < .3 for r in g), 'plan_mean_ms': 1000*mean('plan_mean_s', g), 'plan_p95_ms': 1000*float(np.quantile([r['plan_p95_s'] for r in g], .95)), 'plan_max_ms': 1000*max(r['plan_max_s'] for r in g), 'decide_ms': mean('decide_mean_ms', g)}


def main():
    t1, t2, t3, t4, t5, t6, t7, t8 = (load(n) for n in ('v5_t1_methods', 'v5_t2_busy', 'v5_t3_ablation', 'v5_t4_conditions', 'v5_t5_point_force', 'v5_t6_battery', 'v5_t7_speed', 'v5_t8_random_guidance')); alone = load('v5_t10_latency'); main_ = t1+t2; by = lambda rows, **q: [r for r in rows if all(r[k] == v for k, v in q.items())]; S = {}
    S['methods'] = {e: {m: describe(by(main_, method=m, environment=e)) for m in METHODS} for e in PLACES}; S['pooled'] = {m: describe(by(main_, method=m)) for m in METHODS}; S['latency_alone'] = {m: {k: v for k, v in describe(by(alone, method=m)).items() if k in ('flights', 'plan_mean_ms', 'plan_p95_ms', 'plan_max_ms', 'decide_ms')} for m in METHODS}
    top = max(METHODS, key=lambda m: S['pooled'][m]['clean']); rest = [m for m in METHODS if m != top]; S['top'] = top; S['against_top'] = {m: pair(by(main_, method=top), by(main_, method=m)) for m in rest}
    order = sorted(rest, key=lambda m: S['against_top'][m]['p']); worst = 0.
    for i, m in enumerate(order): worst = max(worst, min(1., (len(order)-i)*S['against_top'][m]['p'])); S['against_top'][m]['p_holm'] = worst
    best = S['pooled'][top]['clean']/S['pooled'][top]['flights']; close = [m for m in METHODS if best-S['pooled'][m]['clean']/S['pooled'][m]['flights'] <= .03+1e-9 and S['latency_alone'][m]['plan_p95_ms'] < 1000]; S['selection'] = {'within_3_points': close, 'selected': min(close, key=lambda m: S['latency_alone'][m]['plan_mean_ms'])}
    base = by(t2, method='A*'); S['ablation'] = {'full system': describe(base)} | {a: {**describe(by(t3, arm=a)), 'full_minus_this': pair(base, by(t3, arm=a))} for a in dict.fromkeys(r['arm'] for r in t3)}
    normal = [r for r in by(t1, environment='kollwitz') if r['seed'] <= 50]; S['conditions'] = {m: {'normal': describe(by(normal, method=m))} | {a: {**describe(by(t4, arm=a, method=m)), 'normal_minus_this': pair(by(normal, method=m), by(t4, arm=a, method=m))} for a in ('wind', 'poor sensors')} for m in ('APF', 'A*', 'RRT*', 'PPO')}
    half = [r for r in t1 if (r['environment'] == 'kollwitz' and r['seed'] <= 50) or (r['environment'] == 'arena' and r['seed'] <= 550)]; S['vehicles'] = {e: {m: {'quadrotor': describe(by(half, method=m, environment=e)), 'point_force': describe(by(t5, method=m, environment=e)), 'quadrotor_minus_point_force': pair(by(half, method=m, environment=e), by(t5, method=m, environment=e))} for m in METHODS} for e in ('arena', 'kollwitz')}
    S['battery'] = {a: describe(by(t6, arm=a)) for a in ('battery logic on', 'battery logic off')}; S['battery']['clean_difference'] = pair(by(t6, arm='battery logic on'), by(t6, arm='battery logic off'))
    S['speed'] = {e: {} for e in ('kollwitz', 'kollwitz-busy')}
    for e in S['speed']:
        ref = [r for r in by(main_, method='A*', environment=e) if r['seed'] <= 50]; S['speed'][e]['1.15 m/s'] = describe(ref)
        for a in ('0.8 m/s', '1.6 m/s', '2.2 m/s', '3.0 m/s'): g = by(t7, arm=a, environment=e); S['speed'][e][a] = {**describe(g), 'energy_difference_j': both(g, ref, 'energy_j')}
    S['guidance'] = {}
    for e in (*PLACES, 'pooled'):
        f = (lambda rows: rows) if e == 'pooled' else (lambda rows: by(rows, environment=e)); g, u, s = f(by(main_, method='PPO-guided RRT*')), f(t8), f(by(main_, method='RRT*')); S['guidance'][e] = {'ppo': describe(g), 'random': describe(u), 'rrt_star': describe(s), 'ppo_minus_random': pair(g, u), 'ppo_minus_rrt_star': pair(g, s), 'path_ppo_minus_random_m': both(g, u, 'path_length_m'), 'path_ppo_minus_rrt_star_m': both(g, s, 'path_length_m'), 'energy_ppo_minus_rrt_star_j': both(g, s, 'energy_j'), 'energy_ppo_minus_random_j': both(g, u, 'energy_j'), 'plan_ms': [1000*np.mean([r['plan_mean_s'] for r in q]) for q in (g, u, s)]}
    S['energy_against_a_star'] = {m: {e: both(q(m), q('A*'), 'energy_j') for e in (*PLACES, 'pooled') for q in [lambda k, e=e: [r for r in by(main_, method=k) if e in ('pooled', r['environment'])]]} for m in METHODS if m != 'A*'}
    S['prediction'] = prediction(); S['failures'] = [{'test': n, 'arm': r['arm'], 'method': r['method'], 'environment': r['environment'], 'seed': int(r['seed']), 'outcome': r['outcome'], 'contact_events': int(r['contact_events']), 'goals_reached': int(r['goals_reached'])} for n, q in (('T1', t1), ('T2', t2), ('T3', t3), ('T4', t4), ('T5', t5), ('T6', t6), ('T7', t7), ('T8', t8)) for r in q if not r['clean']]
    S['flights'] = sum(map(len, (t1, t2, t3, t4, t5, t6, t7, t8))); (R/'v5_statistics.json').write_text(json.dumps(S, indent=1, default=float)+'\n'); tables(S)


def prediction():
    rows = list(csv.DictReader((R/'v5_t9_prediction.csv').open())); meta = json.loads((R/'v5_t9_prediction_metadata.json').read_text())['config']['summary']; out = {}
    for e in dict.fromkeys(r['environment'] for r in rows):
        g = [r for r in rows if r['environment'] == e and r['line_of_sight'] == 'True']; out[e] = {'summary': meta[e]}; seeds = sorted({r['seed'] for r in g})
        for k in ('fusion', 'lidar'):
            for h in ('0.5', '1.0', '2.0'):
                for only, cond in (('all', lambda r: True), ('moving', lambda r: float(r['speed_mps']) > .3)):
                    s = np.array([[(q := [r for r in g if r['seed'] == x and r[f'{k}_tracked'] == 'True' and cond(r)]) and sum(float(r[f'{k}_kalman_{h}'])**2 for r in q) or 0., sum(float(r[f'{k}_still_{h}'])**2 for r in q), len(q)] for x in seeds]); f = lambda w: np.sqrt(w[..., 0].sum(-1)/w[..., 2].sum(-1))-np.sqrt(w[..., 1].sum(-1)/w[..., 2].sum(-1)); boots = f(s[rng.integers(len(s), size=(4000, len(s)))]); out[e][f'{k}_{only}_{h}s'] = {'kalman_rmse_m': float(np.sqrt(s[:, 0].sum()/s[:, 2].sum())), 'still_rmse_m': float(np.sqrt(s[:, 1].sum()/s[:, 2].sum())), 'difference_m': float(f(s)), 'interval': np.quantile(boots, [.025, .975]).tolist(), 'samples': int(s[:, 2].sum())}
        for lo, hi in ((0, 3), (3, 6), (6, 10)):
            s = np.array([[sum(r['fusion_tracked'] == 'True' for r in q), sum(r['lidar_tracked'] == 'True' for r in q), len(q)] for x in seeds for q in [[r for r in g if r['seed'] == x and lo <= float(r['distance_m']) < hi]]], float); f = lambda w: (w[..., 0].sum(-1)-w[..., 1].sum(-1))/w[..., 2].sum(-1); boots = f(s[rng.integers(len(s), size=(4000, len(s)))]); out[e][f'tracked_{lo}_{hi}m'] = {'fusion': s[:, 0].sum()/s[:, 2].sum(), 'lidar': s[:, 1].sum()/s[:, 2].sum(), 'difference': float(f(s)), 'interval': np.quantile(boots, [.025, .975]).tolist()}
    return out


def tables(S):
    n = lambda v, d=1, u='': '–' if v is None else f'{v:.{d}f}{u}'; T = []
    def add(title, columns, rows, note=''): T.append({'title': title, 'columns': columns, 'rows': [[str(x) for x in r] for r in rows], 'note': note})
    cols = ['Method', 'Clean', '95% interval', 'Contact flights', 'Contact events', 'Timeouts', 'Ground crashes', 'Time', 'Path', 'Energy', 'Clearance: fixed / moving', 'Planning mean / p95']
    row = lambda m, d: [m, f"{d['clean']}/{d['flights']}", f"{d['clean_interval'][0]:.0f}–{d['clean_interval'][1]:.0f}%", d['flights_with_contact'], d['contact_events'], d['timeout'], d['ground_crash'], n(d['time_s'], 1, ' s'), n(d['path_m'], 1, ' m'), n(d['energy_kj'], 2, ' kJ'), f"{n(d['median_static_clearance_m'], 2)} / {n(d['median_mover_clearance_m'], 2)} m", f"{d['plan_mean_ms']:.0f} / {d['plan_p95_ms']:.0f} ms" if d['plan_mean_ms'] else '–']
    note = 'Clean means every goal reached with no contact. Time, path, energy and median closest clearance cover clean flights only, so methods that fail hard missions can look faster. Energy is modeled, not measured.'
    for e, t in PLACES.items(): add(f'{t}: quadrotor, unseen missions', cols, [row(m, S['methods'][e][m]) for m in METHODS], note)
    add('All three settings together', cols[:7], [row(m, S['pooled'][m])[:7] for m in METHODS])
    add('Computing time per method, one flight at a time', ['Method', 'Route planning, mean', 'Route planning, 95th percentile', 'Route planning, longest', 'Sensing, tracking and safety check, typical step'], [[m, n(d['plan_mean_ms'], 1, ' ms'), n(d['plan_p95_ms'], 1, ' ms'), n(d['plan_max_ms'], 1, ' ms'), n(d['decide_ms'], 1, ' ms')] for m, d in S['latency_alone'].items()], 'Twenty flights per method with nothing else running. The other tables were flown eight at a time, so their planning times are longer.')
    add('What each part contributes (A*, busy neighbourhood)', ['System', 'Clean', 'Contact flights', 'Contact events', 'Ground crashes', 'Full system minus this (points)', 'Paired p'], [[a, f"{d['clean']}/{d['flights']}", d['flights_with_contact'], d['contact_events'], d['ground_crash'], '–' if 'full_minus_this' not in d else f"{d['full_minus_this']['difference']:.0f} ({d['full_minus_this']['interval'][0]:.0f} to {d['full_minus_this']['interval'][1]:.0f})", '–' if 'full_minus_this' not in d else f"{d['full_minus_this']['p']:.3g}"] for a, d in S['ablation'].items()])
    add('Low battery, 3.3 kJ (A*, neighbourhood)', ['Battery logic', 'Clean', 'Landed early', 'Battery ran out in the air', 'Contact flights'], [[a.split()[-1].capitalize(), f"{d['clean']}/{d['flights']}", d['landed_early'], d['battery_depleted'], d['flights_with_contact']] for a, d in S['battery'].items() if 'flights' in d])
    add('Modeled energy compared with A* on missions both completed cleanly', ['Method', *PLACES.values()], [[m, *(f"{d[e]['difference']/1000:+.2f} kJ ({d[e]['interval'][0]/1000:+.2f} to {d[e]['interval'][1]/1000:+.2f}), n={d[e]['n']}" for e in PLACES)] for m, d in S['energy_against_a_star'].items()], 'Positive means more energy than A*. Modeled, not measured.')
    add('Cruise speed and energy (A*)', ['Setting', 'Speed', 'Clean', 'Contact flights', 'Time', 'Energy', 'Energy per reference metre'], [[PLACES[e], a, f"{d['clean']}/{d['flights']}", d['flights_with_contact'], n(d['time_s'], 1, ' s'), n(d['energy_kj'], 2, ' kJ'), n(d['energy_j_per_m'], 0, ' J/m')] for e, v in S['speed'].items() for a, d in sorted(v.items())])
    add('Wind and poor sensors (neighbourhood, missions 1–50)', ['Method', 'Condition', 'Clean', 'Contact flights', 'Timeouts', 'Energy'], [[m, a, f"{d['clean']}/{d['flights']}", d['flights_with_contact'], d['timeout'], n(d['energy_kj'], 2, ' kJ')] for m, v in S['conditions'].items() for a, d in v.items()])
    add('Vehicle models, same missions', ['Environment', 'Method', 'Quadrotor clean', 'Point force clean', 'Quadrotor energy', 'Point force energy'], [[PLACES[e], m, f"{d['quadrotor']['clean']}/{d['quadrotor']['flights']}", f"{d['point_force']['clean']}/{d['point_force']['flights']}", n(d['quadrotor']['energy_kj'], 2, ' kJ'), n(d['point_force']['energy_kj'], 2, ' kJ')] for e, v in S['vehicles'].items() for m, d in v.items()])
    add('Does PPO guidance help RRT*? (equal iterations)', ['Setting', 'PPO guidance', 'Random guidance', 'Plain RRT*', 'PPO minus random (points)', 'PPO minus plain (points)', 'Planning time, ms'], [[PLACES.get(e, 'All'), *(f"{d[k]['clean']}/{d[k]['flights']}" for k in ('ppo', 'random', 'rrt_star')), *(f"{d[k]['difference']:.1f} ({d[k]['interval'][0]:.1f} to {d[k]['interval'][1]:.1f})" for k in ('ppo_minus_random', 'ppo_minus_rrt_star')), ' / '.join(f'{x:.0f}' for x in d['plan_ms'])] for e, d in S['guidance'].items()])
    P = S['prediction']; add('Prediction error of the onboard tracker', ['Setting', 'Objects', 'Look-ahead', 'Kalman prediction', 'Assume it stays put', 'Difference'], [[PLACES[e], 'moving only' if o == 'moving' else 'all', f'{h} s', f"{d['kalman_rmse_m']:.2f} m", f"{d['still_rmse_m']:.2f} m", f"{d['difference_m']:+.2f} ({d['interval'][0]:+.2f} to {d['interval'][1]:+.2f})"] for e, v in P.items() for o in ('all', 'moving') for h in ('0.5', '1.0', '2.0') for d in [v[f'fusion_{o}_{h}s']]], 'Root-mean-square position error for tracked objects in line of sight. Lower is better.')
    add('Objects in view that were being tracked', ['Setting', 'Distance', 'LiDAR and camera', 'LiDAR only', 'Difference (points)'], [[PLACES[e], b.replace('_', '–')+' m', f"{100*d['fusion']:.0f}%", f"{100*d['lidar']:.0f}%", f"{100*d['difference']:+.1f} ({100*d['interval'][0]:+.1f} to {100*d['interval'][1]:+.1f})"] for e, v in P.items() for b in ('0_3', '3_6', '6_10') for d in [v[f'tracked_{b}m']]])
    (R/'v5_summary.json').write_text(json.dumps({'label': 'New macOS reconstruction results (MuJoCo)', 'tables': T}, ensure_ascii=False, indent=1)+'\n')
    md = ['# Final-round tables', '', 'Generated by `scripts/analyze_v5.py` from `results/v5_t*.csv`. New reconstruction results (MuJoCo). Never results of the Windows project or of the AirSim study.', '']
    for t in T: md += [f"## {t['title']}", '', '| '+' | '.join(t['columns'])+' |', '|'+'---|'*len(t['columns'])]+['| '+' | '.join(r)+' |' for r in t['rows']]+['', t['note'], ''][0 if t['note'] else 2:]
    (ROOT/'docs/v5_tables.md').write_text('\n'.join(md)); print('\n'.join(md))


if __name__ == '__main__': main()
