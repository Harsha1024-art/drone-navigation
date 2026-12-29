"""Replay saved final-round flights and explain what happened just before contact or a crash. Uses true positions for diagnosis only.

trace_failures.py TEST:ARM:METHOD:ENVIRONMENT:SEED ...
"""
import csv, json, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'src')); sys.path.insert(0, str(ROOT/'scripts'))
from drone_nav.city import mission
from drone_nav.flight import Config, Flight
from drone_nav.looks import mission_looks
ARMS = {'main': {}, 'poor sensors': {'degraded': True}, 'random guidance': {'guidance': 'random'}, 'LiDAR only': {'sensors': 'lidar'}, '3.0 m/s': {'speed': 3.}, '2.2 m/s': {'speed': 2.2}, '0.8 m/s': {'speed': .8}}


def trace(job):
    test, arm, method, env, seed = job.split(':'); m = mission(env, int(seed)); f = Flight(m, Config(method=method, **ARMS[arm]), looks=mission_looks(m), label=env); out = []; rows = []; seen = 0
    while f.step():
        if f.tick % 5 == 0:
            p = f.data.xpos[f.uav].copy(); gaps = [np.linalg.norm(o.at(f.time)-p)-o.radius-.18 for o in m.movers]; i = int(np.argmin(gaps)); o = m.movers[i]; q = o.at(f.time); u = (o.at(f.time+.01)-o.at(f.time-.01))/.02
            err = min((np.linalg.norm(t-f.p-(q-p)) for t, _ in f.tracks), default=99.); v = f.data.qvel[:3]; rows.append((f.time, p[2], v[2], gaps[i], float(-(u-v)@(q-p)/np.linalg.norm(q-p)), np.linalg.norm(u), err, f.shield.infeasible, m.static_distance(p[None])[0]))
        if f.contact_events > seen: seen = f.contact_events; out.append((f.events[-1]['text'], rows[-25::4]))
    if f.outcome == 'ground_crash': out.append(('ground crash', rows[-45::5]))
    r = f.result(); saved = [x for x in csv.DictReader((ROOT/f'results/{test}.csv').open()) if (x['arm'], x['method'], x['environment'], x['seed']) == (arm, method, env, seed)][0]; same = all(str(r[k]) == saved[k] for k in ('outcome', 'contact_steps', 'time_s', 'energy_j', 'path_length_m'))
    text = f'## {job} -> {f.outcome}, same as saved row: {same}\n'
    for t, q in out: text += f'{t}\n   time  height  climb   gap  closing objspeed trackerr infeasible static\n'+''.join('  '+' '.join(f'{x:7.2f}' for x in w)+'\n' for w in q)
    return text


if __name__ == '__main__':
    with get_context('spawn').Pool(6) as p:
        for t in p.imap(trace, sys.argv[1:]): print(t, flush=True)
