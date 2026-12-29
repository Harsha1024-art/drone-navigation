"""Plain footage of the drone flying saved test missions: no cards, captions or panels.

    .venv/bin/python scripts/make_drone_video.py OUT.mp4 [SMALL_720P.mp4]

Each mission is flown again with the evaluated code, in real time and uncut. The run stops if a
flight does not end exactly like its saved test row. Green spheres mark the goals, for the viewer only.
"""
import csv, subprocess, sys, tempfile
from pathlib import Path
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'src'))
from drone_nav.city import mission
from drone_nav.flight import Config, Flight
from drone_nav.looks import mission_looks
from drone_nav.operator_app import Chase
W, H, FPS, HOLD = 1920, 1080, 30, 1.2
FLIGHTS = [('A*', 'kollwitz-busy', 9), ('PPO-guided RRT*', 'arena', 586), ('RRT*', 'kollwitz-busy', 2), ('A*', 'kollwitz-busy', 12)]
CREDIT = ImageFont.truetype('/System/Library/Fonts/HelveticaNeue.ttc', 20)


class Close(Chase):
    """The application's follow camera, moved closer to the drone, with the goals drawn in."""
    def render(self, f):
        super().render(f); self.c.distance = min(self.dist, 2.1); self.r.update_scene(f.data, self.c, self.o); s = self.r.scene
        for i, g in enumerate(f.mission.goals):
            if i < f.reached or s.ngeom >= s.maxgeom: continue
            mujoco.mjv_initGeom(s.geoms[s.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, .25), np.asarray(g, float), np.eye(3).ravel(), np.array([.1, .85, .35, .55], np.float32)); s.ngeom += 1
        return self.r.render()


def saved(method, env, seed):
    name = 'v5_t2_busy' if env.endswith('busy') else 'v5_t1_methods'
    with (ROOT/f'results/{name}.csv').open() as f: return next(r for r in csv.DictReader(f) if (r['arm'], r['method'], r['environment'], r['seed']) == ('main', method, env, str(seed)))


def frames(method, env, seed):
    m = mission(env, seed); f = Flight(m, Config(method=method), label=env, looks=mission_looks(m)); cam = Close(f, W, H); n = 0; alive = True
    while alive:
        alive = f.step()
        if f.time*FPS >= n or not alive: n += 1; img = page(cam.render(f), env); yield img
    for _ in range(int(HOLD*FPS)): yield img
    r, row = f.result(), saved(method, env, seed); cam.close(); f.close(); same = (r['outcome'], str(r['contact_events']), str(r['time_s']), str(r['path_length_m'])) == (row['outcome'], row['contact_events'], row['time_s'], row['path_length_m'])
    print(method, env, seed, r['outcome'], r['time_s'], 's, contacts', r['contact_events'], '- matches the saved row' if same else '- DIFFERS', flush=True)
    if not same: raise SystemExit('the flight differs from its saved row')


def page(a, env):
    im = Image.fromarray(a); text = 'Simulation' if env == 'arena' else 'Simulation. Map data © OpenStreetMap contributors'; d = ImageDraw.Draw(im); d.text((W-18, H-14), text, font=CREDIT, fill='white', anchor='rs', stroke_width=1, stroke_fill='#333333'); return im


def encode(images, names):
    outs = [(Path(a).resolve(), *k) for a, k in zip(names, ((W, H, '5000000'), (1280, 720, '720000')))]
    for o in outs:
        if o[0].exists(): raise SystemExit(f'{o[0]} exists; choose a new name')
    tool = Path(tempfile.mkdtemp())/'encode'; subprocess.run(['swiftc', '-suppress-warnings', '-O', str(ROOT/'scripts/encode_video.swift'), '-o', str(tool)], check=True)
    enc = [(subprocess.Popen([str(tool), str(w), str(h), '30', str(o), rate], stdin=subprocess.PIPE), w, h) for o, w, h, rate in outs]
    for im in images:
        for p, w, h in enc: p.stdin.write((im if w == W else im.resize((w, h), Image.LANCZOS)).convert('RGBA').tobytes('raw', 'BGRA'))
    for p, *_ in enc: p.stdin.close()
    sys.exit(max(p.wait() for p, *_ in enc))


if __name__ == '__main__': encode((im for flight in FLIGHTS for im in frames(*flight)), sys.argv[1:3])
