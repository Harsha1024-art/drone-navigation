"""Local operator application: a browser console and JSON API around the evaluated flight system.

Every mission started here runs the same Flight class, models and saved missions as the final
evaluation, live. Nothing is prerecorded. The server listens on this computer only.

API (all JSON unless noted)
  GET  /api/options                 methods, environments, vehicles, conditions
  POST /api/missions                start: {method, environment, seed, vehicle, condition, battery, rate}
  POST /api/stop                    land now;  POST /api/rate {rate}
  GET  /api/state?events=N          live telemetry, estimated obstacle tracks, route, events after N
  GET  /api/map                     buildings, trees or pillars, goals of the current mission
  GET  /api/results                 summary of the final evaluation
  GET  /api/history                 flights flown in this application (logs/app_flights.jsonl)
  GET  /stream/chase, /stream/onboard   live video (multipart JPEG)
"""
from __future__ import annotations
import argparse, csv, io, json, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import mujoco
import numpy as np
from PIL import Image
from .city import load_map, mission as load_mission
from .energy import BATTERY_J
from .flight import METHODS, Config, Flight
from .sensing import OBJECT_RADIUS

ROOT = Path(__file__).resolve().parents[2]
ENVIRONMENTS = {'kollwitz': ('Neighbourhood (test map)', 1, 100), 'kollwitz-busy': ('Neighbourhood, busy (test map)', 1, 50), 'boxhagen': ('Neighbourhood (development map)', 1, 60), 'boxhagen-busy': ('Neighbourhood, busy (development map)', 1, 20), 'arena': ('Indoor arena', 501, 600)}
CONDITIONS = {'normal': ('Normal', {}), 'wind': ('Gusty wind', {'wind_n': 1.5}), 'degraded': ('Poor sensors', {'degraded': True}), 'no_shield': ('Safety check off (demonstration)', {'shield': False})}
BATTERIES = {'full': ('Full battery', BATTERY_J), 'low': ('Low battery (3.3 kJ)', 3300.), 'critical': ('Critical battery (2 kJ)', 2000.)}
EXPLAIN = {'completed': 'Mission completed. Every goal was reached with no contact.', 'completed_with_contact': 'The drone reached every goal but touched something on the way. This counts as a failure.', 'timeout': 'Failed: the drone ran out of time before reaching every goal.', 'ground_crash': 'Failed: the drone hit the ground.', 'battery_depleted': 'Failed: the battery ran out in the air.',
           'landed_low_battery': 'Mission not completed: the battery could not cover the rest, so the drone landed early.', 'landed_after_contact': 'Failed: the drone touched something and then landed early.', 'landed_by_operator': 'Mission stopped by the operator. The drone landed.', 'error': 'The simulator reported an error. No result was recorded.'}
WIDTH, HEIGHT = 960, 540


class Console:
    """Runs one mission at a time in its own thread and publishes its state."""
    def __init__(self): self.lock = threading.Condition(); self.thread = None; self.flight = None; self.frames = {'chase': b'', 'onboard': b''}; self.serial = 0; self.state = {'status': 'idle'}; self.rate = 1.; self.setup = None; self.stop_now = False; self.land_now = False; self.id = 0

    def start(self, q):
        method, env, vehicle, condition, battery = q.get('method', 'RRT*'), q.get('environment', 'kollwitz'), q.get('vehicle', 'quadrotor'), q.get('condition', 'normal'), q.get('battery', 'full'); seed = int(q.get('seed', 1))
        if method not in METHODS: raise ValueError(f'unknown method {method}')
        if env not in ENVIRONMENTS: raise ValueError(f'unknown environment {env}')
        if vehicle not in ('quadrotor', 'point_force') or condition not in CONDITIONS or battery not in BATTERIES: raise ValueError('unknown vehicle, condition or battery')
        lo, hi = ENVIRONMENTS[env][1:]
        if not lo <= seed <= hi: raise ValueError(f'mission number must be {lo} to {hi}')
        rate = float(q.get('rate', 1)); self.cancel(); self.rate = max(.25, min(rate, 20.)); self.id += 1; self.setup = {'id': self.id, 'method': method, 'environment': env, 'environment_name': ENVIRONMENTS[env][0], 'seed': seed, 'vehicle': vehicle, 'condition': condition, 'battery': battery}
        cfg = Config(method=method, vehicle=vehicle, battery_j=BATTERIES[battery][1], **CONDITIONS[condition][1]); self.state = {'status': 'preparing', 'setup': self.setup, 'events': []}; self.stop_now = self.land_now = False; self.thread = threading.Thread(target=self._run, args=(cfg, dict(self.setup)), daemon=True); self.thread.start(); return self.setup

    def cancel(self):
        if self.thread and self.thread.is_alive(): self.stop_now = True; self.thread.join(20)

    def _run(self, cfg, setup):
        try:
            from .looks import mission_looks
            m = load_mission(setup['environment'], setup['seed']); f = Flight(m, cfg, label=setup['environment'], looks=mission_looks(m), keep_camera=True); chase = Chase(f); self.flight = f; wall = time.perf_counter(); shown = 0.; nxt = 0.
            while True:
                self.land_now and f.abort(); alive = f.step()  # the flight is only ever changed from this thread
                if f.time >= nxt or not alive:
                    nxt = f.time+max(.05, self.rate/15); self._publish(f, chase, setup); lag = (f.time-shown)/self.rate-(time.perf_counter()-wall)
                    if lag > 0: time.sleep(lag)
                    wall = time.perf_counter(); shown = f.time
                if not alive or self.stop_now: break
            chase.close(); f.close()
            if f.outcome:
                r = f.result(); log = ROOT/'logs/app_flights.jsonl'; log.parent.mkdir(exist_ok=True)
                with log.open('a') as out: out.write(json.dumps({'flown_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'setup': setup, 'result': r, 'events': f.events})+'\n')
                self._set({**self.state, 'status': 'finished', 'result': r, 'explanation': EXPLAIN[f.outcome]})
            else: self._set({**self.state, 'status': 'cancelled'})
        except Exception as e: traceback.print_exc(); self._set({'status': 'error', 'setup': setup, 'events': [], 'explanation': f"{EXPLAIN['error']} ({type(e).__name__}: {e})"})

    def _set(self, state):
        with self.lock: self.state = state; self.serial += 1; self.lock.notify_all()

    def _publish(self, f, chase, setup):
        true = f.data.xpos[f.uav]; frames = {'chase': jpeg(chase.render(f))}
        if f.camera and f.camera.last is not None: frames['onboard'] = jpeg(annotate(f.camera))
        hits = f.static_points; r = lambda a: np.round(a, 2).tolist(); left = f.battery.left/f.battery.capacity
        state = {'status': 'flying', 'setup': setup, 't': round(f.time, 2), 'limit_s': round(f.limit_s, 1), 'mode': f.mode, 'position': r(true), 'estimate': r(f.p), 'speed': round(float(np.linalg.norm(f.data.qvel[:3])), 2), 'cruise': f.speed, 'altitude': round(float(true[2]), 2), 'power_w': round(f.power_w, 1), 'energy_j': round(f.battery.used, 1), 'battery': round(max(0., left), 4),
                 'goal_index': f.nav.goal_index, 'goals_reached': f.reached, 'route': [r(q) for q in f.nav.route[max(0, f.nav.route_index-1):]], 'path': [r(q[:2]) for q in f.path[::10]], 'tracks': [{'position': r(q), 'velocity': r(u)} for q, u in f.tracks], 'truth': [r(m.at(f.time)) for m in f.mission.movers], 'lidar': r(hits[::3, :2]) if len(hits) else [], 'avoiding': bool(f.intervening), 'interventions': f.shield.interventions,
                 'contacts': f.contact_events, 'closest_m': None if not np.isfinite(min(f.clear_static, f.clear_mover)) else round(min(f.clear_static, f.clear_mover), 2), 'planning_ms': round(1000*f.nav.plan_times[-1], 1) if f.nav.plan_times else None, 'replans': len(f.nav.plan_times), 'decide_ms': round(1000*f.decide_times[-1], 1), 'events': list(f.events)}
        with self.lock: self.frames.update(frames)
        self._set(state)

    def map(self):
        if not self.setup: return {}
        m = load_mission(self.setup['environment'], self.setup['seed']); b = np.asarray(m.bounds)[:2]; r = lambda a: np.round(a, 2).tolist(); out = {'id': self.setup['id'], 'kind': m.kind, 'bounds': b.tolist(), 'start': r(m.start), 'goals': [r(g) for g in m.goals], 'facades': [r(g) for g in m.facades], 'object_radius': OBJECT_RADIUS}
        if m.kind == 'arena': return {**out, 'pillars': [[*r(p.center[:2]), round(p.radius, 2)] for p in m.pillars]}
        c = load_map(m.map_name); lo, hi = b[:, 0]-25, b[:, 1]+25; inside = lambda p: (p.max(axis=0) > lo).all() and (p.min(axis=0) < hi).all(); t = c.trees
        return {**out, 'buildings': [{'rings': [r(q) for q in rings], 'height': round(h, 1)} for rings, h in c.buildings if inside(np.vstack(rings))], 'trees': [r(q[:3]) for q in t if (q[:2] > lo).all() and (q[:2] < hi).all()], 'roads': [{'line': r(p), 'kind': k} for p, k in c.roads if inside(p)], 'credit': 'Map data © OpenStreetMap contributors'}


class Chase:
    """Smooth follow camera behind the vehicle that stays out of walls."""
    def __init__(self, f, width=WIDTH, height=HEIGHT):
        self.r = mujoco.Renderer(f.model, height, width); self.o = mujoco.MjvOption(); self.o.geomgroup[:] = [0, 0, 1, 0, 1, 0]; self.c = mujoco.MjvCamera(); self.c.type = mujoco.mjtCamera.mjCAMERA_FREE; self.yaw = None; self.look = None; self.dist = 4.5; self.t = f.time

    def render(self, f):
        p = f.data.xpos[f.uav]; dt = min(f.time-self.t, .5); self.t = f.time; v = f.data.qvel[:2]; want = np.arctan2(*(v if np.linalg.norm(v) > .4 else f.nav.goal[:2]-p[:2])[::-1])
        self.yaw = want if self.yaw is None else self.yaw+((want-self.yaw+np.pi) % (2*np.pi)-np.pi)*min(1., 1.2*dt); self.look = p.copy() if self.look is None else self.look+(p-self.look)*min(1., 8*dt); pitch = np.radians(17)
        back = -np.array([np.cos(self.yaw)*np.cos(pitch), np.sin(self.yaw)*np.cos(pitch), -np.sin(pitch)]); s = np.linspace(.6, 4.5, 14); d = f.mission.static_distance(self.look+back*s[:, None]); bad = np.flatnonzero(d < .25); room = s[bad[0]]-.35 if len(bad) else 4.5
        self.dist += (max(room, .9)-self.dist)*(1. if room < self.dist else min(1., 1.5*dt)); self.c.lookat[:] = self.look+[0, 0, .15]; self.c.distance = self.dist; self.c.azimuth = np.degrees(self.yaw); self.c.elevation = -np.degrees(pitch); self.r.update_scene(f.data, self.c, self.o); return self.r.render()

    def close(self): self.r.close()


def annotate(camera):
    """The onboard image with the detections the tracker received."""
    im = Image.fromarray(camera.last).resize((camera.WIDTH*2, camera.HEIGHT*2)); from PIL import ImageDraw; d = ImageDraw.Draw(im)
    for x0, y0, x1, y1, rng in camera.boxes: d.rectangle((2*x0-6, 2*y0-6, 2*x1+7, 2*y1+7), outline=(255, 214, 10), width=3); d.text((2*x0-5, 2*y1+10), f'{rng:.1f} m', fill=(255, 214, 10), font_size=20)
    return np.asarray(im)


def jpeg(a): b = io.BytesIO(); Image.fromarray(a).save(b, 'JPEG', quality=82); return b.getvalue()


def results():
    f = ROOT/'results/v5_summary.json'; return json.loads(f.read_text()) if f.exists() else {'tables': []}


def handler(console):
    class H(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        def log_message(self, *a): pass
        def reply(self, body, kind='application/json', code=200):
            body = json.dumps(body, allow_nan=False).encode() if kind == 'application/json' else body; self.send_response(code); self.send_header('Content-Type', kind); self.send_header('Content-Length', str(len(body))); self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.wfile.write(body)

        def local(self):
            """Refuse requests that a web page elsewhere could make through the visitor's browser."""
            host = (self.headers.get('Host') or '').rsplit(':', 1)[0]; origin = self.headers.get('Origin'); return host in ('127.0.0.1', 'localhost') and (origin is None or urlparse(origin).hostname in ('127.0.0.1', 'localhost'))

        def do_GET(self):
            u = urlparse(self.path)
            if not self.local(): return self.reply({'error': 'local use only'}, code=403)
            if u.path == '/': return self.reply((ROOT/'app/index.html').read_bytes(), 'text/html; charset=utf-8')
            if u.path == '/api/options': return self.reply({'methods': METHODS, 'environments': [{'id': k, 'name': n, 'first': a, 'last': b} for k, (n, a, b) in ENVIRONMENTS.items()], 'vehicles': [{'id': 'quadrotor', 'name': 'Quadrotor'}, {'id': 'point_force', 'name': 'Simplified point force'}], 'conditions': [{'id': k, 'name': v[0]} for k, v in CONDITIONS.items()], 'batteries': [{'id': k, 'name': v[0]} for k, v in BATTERIES.items()]})
            if u.path == '/api/state':
                with console.lock: s = dict(console.state)
                n = int(parse_qs(u.query).get('events', ['0'])[0]); s['event_count'] = len(s.get('events', [])); s['events'] = s.get('events', [])[n:]; return self.reply(s)
            if u.path == '/api/map': return self.reply(console.map())
            if u.path == '/api/results': return self.reply(results())
            if u.path == '/api/history':
                f = ROOT/'logs/app_flights.jsonl'; return self.reply([json.loads(x) for x in f.read_text().splitlines()[-50:]] if f.exists() else [])
            if u.path in ('/stream/chase', '/stream/onboard'): return self.stream(u.path.split('/')[-1])
            self.reply({'error': 'not found'}, code=404)

        def stream(self, name):
            self.send_response(200); self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame'); self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.close_connection = True; last = -1
            try:
                while True:
                    with console.lock:
                        console.lock.wait_for(lambda: console.serial != last, timeout=2); last = console.serial; b = console.frames[name]
                    if b: self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(b)).encode()+b'\r\n\r\n'+b+b'\r\n')
            except (BrokenPipeError, ConnectionResetError): pass

        def do_POST(self):
            size = int(self.headers.get('Content-Length') or 0)
            if not self.local() or size > 10000: return self.reply({'error': 'refused'}, code=403)
            try: q = json.loads(self.rfile.read(size) or b'{}')
            except ValueError: return self.reply({'error': 'the request body must be JSON'}, code=400)
            try:
                if self.path == '/api/missions': return self.reply(console.start(q), code=201)
                if self.path == '/api/stop':
                    if console.flight and console.state.get('status') == 'flying': console.land_now = True
                    return self.reply({'ok': True})
                if self.path == '/api/rate': console.rate = max(.25, min(float(q['rate']), 20.)); return self.reply({'rate': console.rate})
            except (ValueError, KeyError, TypeError) as e: return self.reply({'error': str(e)}, code=400)
            self.reply({'error': 'not found'}, code=404)
    return H


def main():
    ap = argparse.ArgumentParser(description='Operator application'); ap.add_argument('--port', type=int, default=8765); a = ap.parse_args(); server = ThreadingHTTPServer(('127.0.0.1', a.port), handler(Console())); server.daemon_threads = True
    print(f'Operator application running at http://127.0.0.1:{a.port}  (Ctrl-C to stop)', flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass


if __name__ == '__main__': main()
