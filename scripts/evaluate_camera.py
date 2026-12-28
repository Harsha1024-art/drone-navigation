"""Score the ID-free camera localizer against simulator truth. Truth is used for scoring only."""
import argparse, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from drone_nav.experiment import save
import mujoco, numpy as np
from drone_nav.camera import ImageDetector, CalibratedCamera, add_goal_camera
from drone_nav.pilot import MujocoPilot, ROOT
from drone_nav.planning import MOVING_RADII

CONDITIONS = {'clean': {}, 'noise 5%': {'noise_std': .05}, 'noise 10%': {'noise_std': .10}, 'half brightness': {'gain': .5}, '30% missed': {'miss_rate': .3}}


def flight(job):
    seed, family = job; sim = MujocoPilot(seed, True, family); model = mujoco.MjModel.from_xml_string(add_goal_camera((ROOT/'models/uav_scene.xml').read_text()))
    data = mujoco.MjData(model); detectors = {k: ImageDetector(model, seed=seed, **v) for k, v in CONDITIONS.items()}
    seg = mujoco.Renderer(model, 480, 640); seg.enable_segmentation_rendering(); geoms = [model.geom(n).id for n in ('moving_body', 'moving_body_b')]; rows = []
    for tick in range(1200):
        p, _, _ = sim.advance()
        if tick % 40: continue
        data.qpos[:] = sim.data.qpos; data.mocap_pos[:] = sim.data.mocap_pos; mujoco.mj_forward(model, data); cam = detectors['clean'].id
        seg.update_scene(data, camera='goal_camera'); ids = seg.render()[..., 0]; origin = data.cam_xpos[cam]; focal = CalibratedCamera().focal
        rgb = detectors['clean'].image(data).copy(); found = {k: d.detect(data, rgb) for k, d in detectors.items()}
        for i, g in enumerate(geoms):
            truth = data.mocap_pos[sim.mocap if i == 0 else sim.mocap2]; rel = data.cam_xmat[cam].reshape(3, 3).T@(truth-origin); dist = float(np.linalg.norm(rel))
            pixels = int((ids == g).sum()); a = np.arcsin(min(.999, MOVING_RADII[i]/dist)); c = max(1e-3, -rel[2]/dist)
            full = np.pi*(focal*np.tan(a))**2/c**3 if rel[2] < 0 else np.inf  # approximate unoccluded area
            for k, d in found.items():
                rows.append({'condition': k, 'family': family, 'seed': seed, 'time_s': round(tick*.01, 2), 'obstacle': i, 'distance_m': dist, 'visible_pixels': pixels,
                             'visible_fraction': float(min(1., pixels/full)), 'detected': d[i] is not None, 'error_m': float(np.linalg.norm(d[i]-truth)) if d[i] is not None else ''})
    for d in detectors.values(): d.close()
    seg.close(); return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--output', default='results/camera_localization.csv'); ap.add_argument('--seed-start', type=int, default=11); ap.add_argument('--seeds', type=int, default=6); ap.add_argument('--workers', type=int, default=6); a = ap.parse_args()
    started = time.time(); jobs = [(s, f) for s in range(a.seed_start, a.seed_start+a.seeds) for f in (0, 1, 2)]
    with Pool(a.workers) as pool: rows = [r for part in pool.map(flight, jobs, chunksize=1) for r in part]
    save(rows, a.output, {'conditions': CONDITIONS, 'seeds': sorted({s for s, _ in jobs}), 'families': [0, 1, 2], 'frame_period_s': .4}, started)
    bins = [('hidden (0 px)', lambda r: r['visible_pixels'] == 0), ('1-24 px', lambda r: 0 < r['visible_pixels'] < 25), ('partly hidden (<85%)', lambda r: r['visible_pixels'] >= 25 and r['visible_fraction'] < .85), ('clear', lambda r: r['visible_pixels'] >= 25 and r['visible_fraction'] >= .85)]
    print(f"{'condition':16s} {'visibility':22s} {'n':>5s} detected  median err  p90 err  max err (m)")
    for k in CONDITIONS:
        for name, test in bins:
            g = [r for r in rows if r['condition'] == k and test(r)]; e = [r['error_m'] for r in g if r['detected']]
            if g: print(f"{k:16s} {name:22s} {len(g):5d} {len(e)/len(g):8.1%}  "+(f'{np.median(e):9.3f} {np.quantile(e, .9):8.3f} {max(e):8.3f}' if e else '        -'))
    print(f'{time.time()-started:.0f} s')
