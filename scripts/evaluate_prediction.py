"""Prediction and detection error of the onboard tracker, scored against true mover positions.

One flight per mission with the A* planner. Three trackers (LiDAR only, camera only, both)
receive identical measurements from that flight, so differences come only from the sensors.
Errors are measured relative to the vehicle, because an error in the vehicle's own position
shifts the vehicle and the object alike. Truth is used only for scoring.
"""
import argparse, csv, json, sys, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'src'))
from drone_nav.city import mission, trace
from drone_nav.flight import Config, Flight
from drone_nav.looks import mission_looks
from drone_nav.sensing import FusionTracker
SENSORS = {'lidar': ('lidar',), 'camera': ('camera',), 'fusion': ('lidar', 'camera')}; HORIZONS = (0., .5, 1., 2.); NEAR = 10.; MATCH = 1.2


class Recorder(Flight):
    """A normal flight that also feeds three passive trackers and logs them."""
    def __init__(self, m, cfg, tune): super().__init__(m, cfg, looks=mission_looks(m)); self.passive = {k: FusionTracker(m.static_distance, **tune) for k in SENSORS}; self.rows = []; self.false = {k: 0 for k in SENSORS}; self.samples = 0

    def sense(self):
        found = []; camera = self.camera; detect = camera.detect
        camera.detect = lambda rgb: found.append(detect(rgb)) or found[-1]
        super().sense(); camera.detect = detect; now = self.time; true = self.data.xpos[self.uav].copy()
        for k, t in self.passive.items():
            t.step(now)
            if 'lidar' in SENSORS[k]: t.lidar(self.p, self.ranges, now)
            if 'camera' in SENSORS[k] and found: t.camera(self.p, found[0], now)
        if self.tick % 10: return
        self.samples += 1; places = [m.at(now) for m in self.mission.movers]
        for i, q in enumerate(places):
            d = np.linalg.norm(q-true)
            if d > NEAR: continue
            seen = trace(lambda s: self.mission.static_distance(s), true, ((q-true)/d)[None], 12.)[0] >= d-.4; yaw = np.arctan2(*(q-true)[1::-1]); view = abs((yaw-camera.yaw+np.pi) % (2*np.pi)-np.pi) < np.radians(43); row = {'t': round(now, 2), 'mover': i, 'distance_m': round(float(d), 2), 'line_of_sight': bool(seen), 'in_camera_view': bool(view), 'speed_mps': round(float(np.linalg.norm(self.mission.movers[i].at(now+.01)-q)/.01), 3)}
            for k, t in self.passive.items():
                near = min(t.confirmed().values(), key=lambda x: np.linalg.norm(x.x[:3]-self.p-(q-true)), default=None)
                if near is None or np.linalg.norm(near.x[:3]-self.p-(q-true)) > MATCH: row[f'{k}_tracked'] = False; continue
                row[f'{k}_tracked'] = True; rel = near.x[:3]-self.p
                for h in HORIZONS:
                    goal = self.mission.movers[i].at(now+h)-true
                    if h: row[f'{k}_still_{h}'] = round(float(np.linalg.norm(rel-goal)), 4)
                    row[f'{k}_kalman_{h}'] = round(float(np.linalg.norm(rel+near.x[3:]*h-goal)), 4)
                e = rel+self.p-self.p-(q-true); row[f'{k}_nees'] = round(float(e@np.linalg.solve(near.P[:3, :3], e)), 3)
            self.rows.append(row)
        for k, t in self.passive.items(): self.false[k] += sum(min(np.linalg.norm(x.x[:3]-self.p-(q-true)) for q in places) > MATCH for x in t.confirmed().values())


def one(job):
    kind, seed, tune = job; f = Recorder(mission(kind, seed), Config(method='A*'), tune); r = f.run()
    return [{'environment': kind, 'seed': seed, **q} for q in f.rows], {'environment': kind, 'seed': seed, 'samples': f.samples, 'outcome': r['outcome'], **{f'{k}_false_tracks': v for k, v in f.false.items()}}


def report(rows, flights):
    vis = [r for r in rows if r['line_of_sight']]; hid = [r for r in rows if not r['line_of_sight']]; out = {'object_samples': len(rows), 'visible': len(vis), 'hidden': len(hid), 'flights': len(flights)}
    for k in SENSORS:
        g = [r for r in vis if r[f'{k}_tracked']]; a = lambda key, q=g: np.array([r[key] for r in q if key in r], float); s = {'tracked_visible': len(g)/max(1, len(vis)), 'tracked_hidden': float(np.mean([r[f'{k}_tracked'] for r in hid])) if hid else None, 'false_tracks_per_sample': sum(f[f'{k}_false_tracks'] for f in flights)/sum(f['samples'] for f in flights)}
        s |= {f'tracked_{lo}_{hi}m': float(np.mean([r[f'{k}_tracked'] for r in vis if lo <= r['distance_m'] < hi] or [np.nan])) for lo, hi in ((0, 3), (3, 6), (6, 10))}; s['position_rmse_m'] = float(np.sqrt((a(f'{k}_kalman_0.0')**2).mean())); s['inside_95_ellipsoid'] = float((a(f'{k}_nees') < 7.815).mean())
        for h in HORIZONS[1:]: s[f'still_rmse_{h}s'] = float(np.sqrt((a(f'{k}_still_{h}')**2).mean())); s[f'kalman_rmse_{h}s'] = float(np.sqrt((a(f'{k}_kalman_{h}')**2).mean()))
        moving = [r for r in g if r['speed_mps'] > .3]; s['moving_still_rmse_1.0s'] = float(np.sqrt((a(f'{k}_still_1.0', moving)**2).mean())); s['moving_kalman_rmse_1.0s'] = float(np.sqrt((a(f'{k}_kalman_1.0', moving)**2).mean())); out[k] = s
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--jobs', nargs='+', required=True, help='environment:first-last'); ap.add_argument('--accel', type=float); ap.add_argument('--repeat', type=float); ap.add_argument('--brief', action='store_true'); ap.add_argument('--output'); a = ap.parse_args(); started = time.time()
    tune = {k: v for k, v in (('accel', a.accel), ('repeat', a.repeat)) if v}; jobs = [(k, s, tune) for j in a.jobs for k, span in [j.split(':')] for s in range(int(span.split('-')[0]), int(span.split('-')[1])+1)]
    with get_context('spawn').Pool(8) as pool: parts = pool.map(one, jobs, chunksize=1)
    rows = [r for p, _ in parts for r in p]; flights = [f for _, f in parts]; by = {e: report([r for r in rows if r['environment'] == e], [f for f in flights if f['environment'] == e]) for e in dict.fromkeys(j[0] for j in jobs)}
    for e, s in by.items(): print(e, {k: v for k, v in s.items() if not isinstance(v, dict)}); [print('  ', k, {q: round(v, 3) for q, v in s[k].items() if v is not None and (not a.brief or q in ('tracked_visible', 'tracked_6_10m', 'false_tracks_per_sample', 'position_rmse_m', 'inside_95_ellipsoid', 'still_rmse_1.0s', 'kalman_rmse_1.0s', 'kalman_rmse_2.0s', 'still_rmse_2.0s', 'kalman_rmse_0.5s'))}) for k in SENSORS]
    print('wall', round(time.time()-started))
    if a.output:
        from drone_nav.experiment import save
        save(rows, a.output, json.loads(json.dumps({'arguments': vars(a), 'summary': by, 'flights': flights}, default=lambda x: x.item() if hasattr(x, 'item') else str(x))), started)
