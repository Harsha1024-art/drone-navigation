"""Watch one benchmark flight live in the MuJoCo viewer. Simulation only; writes no files.

    .venv/bin/python .venv/bin/mjpython scripts/show_flight.py
    .venv/bin/python .venv/bin/mjpython scripts/show_flight.py --method PPO --course 394 --avoidance original

The flight runs through the same code as the benchmark (experiment.run_case). Afterwards the
outcome is compared with the row saved in results/v4_avoidance_test.csv.
"""
import argparse, csv, sys, time
from pathlib import Path
import mujoco, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import drone_nav.experiment as experiment
from drone_nav.pilot import MujocoPilot, ROOT
from run_avoidance_fix import OPTIONS, arms_from
ARMS = {'original': 'original push', 'fixed': 'static push from 0.5 m'}
METHODS = {'astar': 'A*', 'rrt': 'RRT', 'rrtstar': 'RRT*', 'hybrid': 'PPO-guided RRT*', 'dqn': 'DQN', 'ppo': 'PPO'}


def case_for(method, course, arm):
    base = arms_from('trained on varied courses', 'PPO') if method in ('DQN', 'PPO') else arms_from('replanned', 'A*')
    return {**base, **OPTIONS[arm], 'arm': arm, 'algorithm': method, 'family': 0, 'seed': course}


def fly(case, pilot_class):
    """Run a benchmark case with a pilot subclass that watches the flight without changing it."""
    experiment.MujocoPilot = pilot_class
    try: return experiment.run_case(case)
    finally: experiment.MujocoPilot = MujocoPilot


def differences(row):
    """Fields in which a new flight differs from the saved benchmark row (empty means an exact replay)."""
    with (ROOT/'results/v4_avoidance_test.csv').open() as f: saved = next((r for r in csv.DictReader(f) if (r['arm'], r['algorithm'], r['seed']) == (row['arm'], row['algorithm'], str(row['seed']))), None)
    if saved is None: return None
    return [k for k in ('success', 'clean_success', 'steps', 'collision_steps', 'safety_hold_steps', 'path_length_m', 'final_position_m') if str(row[k]) != saved[k]]


def outcome(row):
    if row['clean_success']: return f"reached the goal, no contact, {row['sim_time_s']:.1f} s"
    if row['success']: return f"reached the goal but touched an obstacle ({row['collision_steps']} contact steps)"
    if row['final_position_m'][2] < .22: return 'crashed into the ground'
    return 'ran out of time'+(' and touched an obstacle' if row['collision_steps'] else '')


def soften(model):
    """See-through walls and pillars, for viewing only."""
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
        if name.startswith('boundary'): model.geom_rgba[g] = (.55, .6, .7, .12)
        if name.startswith('pillar'): model.geom_rgba[g] = (.82, .30, .20, .55)


def draw(scene, trail, route, goal, start=0):
    """Add the goal (green), flown path (blue) and current route (yellow) to a scene."""
    scene.ngeom = start
    def add(kind, rgba, a, b=None, width=.03):
        if scene.ngeom >= scene.maxgeom: return
        g = scene.geoms[scene.ngeom]; mujoco.mjv_initGeom(g, kind, np.full(3, width), np.asarray(a, float), np.eye(3).ravel(), np.array(rgba, np.float32))
        if b is not None: mujoco.mjv_connector(g, kind, width, np.asarray(a, float), np.asarray(b, float))
        scene.ngeom += 1
    add(mujoco.mjtGeom.mjGEOM_SPHERE, (.1, .75, .3, .6), goal, width=.38)
    for pts, rgba, w in ((trail, (.1, .4, .95, 1), .045), (route or [], (.95, .75, .1, .9), .025)):
        for a, b in zip(pts, pts[1:]):
            if np.linalg.norm(np.subtract(b, a)) > 1e-4: add(mujoco.mjtGeom.mjGEOM_CAPSULE, rgba, a, b, w)


def aim(camera):
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE; camera.lookat[:] = (0, 0, 1); camera.distance = 16.5; camera.azimuth = 90; camera.elevation = -62


if __name__ == '__main__':
    import mujoco.viewer
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--method', choices=list(METHODS), type=str.lower, default='rrtstar'); ap.add_argument('--course', type=int, default=394, help='301-400 have saved results to compare with')
    ap.add_argument('--avoidance', choices=list(ARMS), default='fixed'); ap.add_argument('--speed', type=float, default=1.); ap.add_argument('--linger', type=float, default=8., help='seconds to keep the window open at the end')
    a = ap.parse_args(); view = {}

    class Live(MujocoPilot):
        def advance(self, heading=None):
            if not view:
                soften(self.model); view['data'] = mujoco.MjData(self.model)  # the viewer writes forces into its data, so give it a copy
                v = view['v'] = mujoco.viewer.launch_passive(self.model, view['data'], show_left_ui=False, show_right_ui=False); aim(v.cam); view['t'] = time.perf_counter(); view['trail'] = []
            out = super().advance(heading); v = view['v']
            if self.tick % 2 == 0 and v.is_running():
                if self.tick % 10 == 0: view['trail'].append(out[0])
                with v.lock():
                    view['data'].qpos[:] = self.data.qpos; view['data'].mocap_pos[:] = self.data.mocap_pos; mujoco.mj_forward(self.model, view['data']); draw(v.user_scn, view['trail'][-300:], self.route, self.goal)
                v.sync(); time.sleep(max(0., self.tick*.01/a.speed-(time.perf_counter()-view['t'])))
            return out

    method = METHODS[a.method]; print(f'Simulation: {method}, course {a.course}, {a.avoidance} avoidance. Green is the goal. Close the window to skip ahead.')
    row = fly(case_for(method, a.course, ARMS[a.avoidance]), Live); print('Result:', outcome(row)); d = differences(row)
    print('No saved benchmark row for this course.' if d is None else 'Matches the saved benchmark row exactly.' if not d else f'DIFFERS from the saved benchmark row in: {", ".join(d)}')
    end = time.time()+a.linger
    while view['v'].is_running() and time.time() < end: time.sleep(.1)
    view['v'].close()
