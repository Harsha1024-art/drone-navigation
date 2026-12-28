"""Demo video from exact replays of saved benchmark flights. Stops if any replay differs from its saved row."""
import csv, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from show_flight import *
from PIL import Image, ImageDraw, ImageFont
W, H, FPS, SPEED = 1920, 1080, 30, 2; STEP = round(100*SPEED/FPS); NAVY, PALE, GREEN, RED, AMBER = '#101B33', '#F7F8FA', '#1E9E5A', '#C93A3A', '#B8740A'
font = lambda size, bold=False: ImageFont.truetype('/System/Library/Fonts/HelveticaNeue.ttc', size, index=1 if bold else 0)


def record(method, course, arm):
    log = []
    class Recorder(MujocoPilot):
        def advance(self, heading=None):
            out = super().advance(heading); Recorder.sim = self
            if self.tick % STEP == 0 or self.tick == 1: log.append((self.data.qpos.copy(), self.data.mocap_pos.copy(), None if self.route is None else [r.copy() for r in self.route], any(self.contacts()), self.data.time))
            return out
    row = fly(case_for(method, course, ARMS[arm]), Recorder); d = differences(row)
    if d != []: raise SystemExit(f'{method} course {course} {arm} does not replay its saved row: {d}')
    print('exact replay:', method, course, arm, '-', outcome(row)); return {'log': log, 'row': row, 'sim': Recorder.sim, 'method': method, 'course': course}


def frames(flights, titles, heading, cols, tail=2.5):
    rows = -(-len(flights)//cols); top = 120; tw, th = W//cols, (H-top-50)//rows; cap = 64; tools = []
    for f in flights:
        m = f['sim'].model; m.vis.global_.offwidth, m.vis.global_.offheight = 1920, 1080; soften(m); r = mujoco.Renderer(m, th-cap, tw-8, max_geom=4000); cam = mujoco.MjvCamera(); aim(cam)
        if (tw-8)/(th-cap) > 1.6: cam.distance = 14.5
        tools.append((r, mujoco.MjData(m), cam))
    last = max(len(f['log']) for f in flights); stills = [None]*len(flights)
    for i in range(last+int(tail*FPS)):
        page = Image.new('RGB', (W, H), NAVY); d = ImageDraw.Draw(page); d.text((40, 32), heading, font=font(46, True), fill=PALE)
        d.text((40, H-40), 'MuJoCo simulation at 2x speed, not a real drone.  Blue: drone and its path.  Green: goal.  Yellow: planned route.  Red, see-through: pillars.', font=font(24), fill='#9FB0CF')
        for k, (f, (r, data, cam)) in enumerate(zip(flights, tools)):
            j = min(i, len(f['log'])-1); over = i >= len(f['log'])-1; x, y = (k % cols)*tw+4, top+(k//cols)*th
            if stills[k] is None or not over:
                q, mocap, route, touch, _ = f['log'][j]; data.qpos[:] = q; data.mocap_pos[:] = mocap; mujoco.mj_forward(f['sim'].model, data); r.update_scene(data, cam)
                draw(r.scene, [e[0][:3] for e in f['log'][:j+1]], route, f['sim'].goal, r.scene.ngeom); img = Image.fromarray(r.render())
                if touch: ImageDraw.Draw(img).rectangle((0, 0, img.width-1, img.height-1), outline=RED, width=10)
                if over: stills[k] = img
            else: img = stills[k]
            page.paste(img, (x, y+cap)); row = f['row']; good = row['clean_success']
            state, color = (outcome(row), GREEN if good else AMBER if row['success'] else RED) if over else (f"flying, {f['log'][j][4]:.1f} s", '#33415C')
            small = cols == 3; d.rectangle((x, y, x+tw-9, y+cap-1), fill=color); d.text((x+14, y+(6 if small else 14)), titles[k], font=font(25 if small else 30, True), fill='white')
            text = state[0].upper()+state[1:]; size = 21 if small else 28
            if small: d.text((x+14, y+35), text, font=font(size), fill='white')
            else: d.text((x+tw-30, y+16), text, font=font(size), fill='white', anchor='ra')
        yield page
    for r, *_ in tools: r.close()


def card(lines, seconds):
    page = Image.new('RGB', (W, H), NAVY); d = ImageDraw.Draw(page)
    for x, y, text, size, bold, color in lines: d.text((x, y), text, font=font(size, bold), fill=color)
    for _ in range(int(seconds*FPS)): yield page


if __name__ == '__main__':
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT/'results/demo_flights.mp4').resolve()
    if out.exists(): raise SystemExit(f'{out} exists; choose a new name')
    with (ROOT/'results/v4_avoidance_test.csv').open() as f: saved = list(csv.DictReader(f))
    score = lambda m, arm: sum(r['clean_success'] == 'True' for r in saved if r['algorithm'] == m and r['arm'] == ARMS[arm]); names = list(METHODS.values())
    gap = [record('A*', 394, a) for a in ('original', 'fixed')]; six = [record(m, 394, 'fixed') for m in names]; hit = [record('RRT', 338, 'fixed')]
    hit[0]['log'] = [e for e in hit[0]['log'] for _ in range(5 if e[3] else 1)]  # slow the contact down so it can be seen
    table = [(140, 90, 'All 100 test courses', 64, True, PALE), (140, 180, 'Flights that reached the goal without contact, before and after the avoidance fix', 34, False, '#C9D3E6'), (900, 280, 'Before', 32, True, '#8FB4EE'), (1150, 280, 'After', 32, True, '#8FB4EE')]
    for i, m in enumerate(names): y = 345+i*85; table += [(140, y, m, 42, False, PALE), (900, y, str(score(m, 'original')), 42, False, PALE), (1150, y, str(score(m, 'fixed')), 42, True, PALE)]
    table.append((140, 930, 'Courses 301-400. The first four methods are planners that replan every second. Simulation only; the quadrotor model was not tested here.', 28, False, '#9FB0CF'))
    parts = [card([(140, 380, 'Drone navigation: test flights', 84, True, PALE), (140, 510, 'Exact replays of saved simulator runs, chosen to show successes and failures', 40, False, '#C9D3E6'), (140, 580, 'MuJoCo simulation, not a real drone', 40, False, '#8FB4EE')], 3),
             frames(gap, ['A*, course 394, before the fix', 'A*, course 394, after the fix'], '1. Stuck in a narrow gap, then fixed', 2), frames(six, [f'{m}, course 394' for m in names], '2. Six methods on the same course', 3),
             frames(hit, ['RRT, course 338, after the fix'], '3. A failure: a moving obstacle touches the drone (red border, slowed down)', 1), card(table, 6)]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['swiftc', '-O', str(ROOT/'scripts/encode_video.swift'), '-o', tmp+'/enc'], check=True)
        p = subprocess.Popen([tmp+'/enc', str(W), str(H), str(FPS), str(out)], stdin=subprocess.PIPE)
        for part in parts:
            for page in part: p.stdin.write(page.convert('RGBA').tobytes('raw', 'BGRA'))
        p.stdin.close()
        if p.wait(): raise SystemExit('encoding failed')
    print(out)
