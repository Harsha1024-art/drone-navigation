"""Distances from each benchmarked planner flight's timed-out end point to its two nearest static surfaces."""
import ast, csv, math, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'src'))
from drone_nav.experiment import save, PLANNERS
from drone_nav.layout import make_layout
if __name__ == '__main__':
    t = time.time(); out = []
    for r in csv.DictReader((ROOT/'results/v3_methods.csv').open()):
        if r['arm'] != 'replanned' or r['algorithm'] not in PLANNERS or r['success'] == 'True': continue
        p = np.array(ast.literal_eval(r['final_position_m'])); layout = make_layout(int(r['seed']))
        near = sorted([(math.hypot(p[0]-q.center[0], p[1]-q.center[1])-q.radius, 'pillar') for q in layout.pillars if p[2] < 2*q.z_half+.3]+[(5.9-abs(float(v)), 'wall') for v in p[:2]])[:2]
        mover = min(float(np.linalg.norm(p-c))-m.radius for c, m in zip(layout.centers(float(r['sim_time_s'])), layout.movers))
        out.append({'course': r['seed'], 'algorithm': r['algorithm'], 'nearest_m': near[0][0], 'nearest': near[0][1], 'second_m': near[1][0], 'second': near[1][1], 'nearest_mover_m': mover,
                    'pinned': .75 <= near[0][0] and near[1][0] <= .83})
    out_file = sys.argv[1] if len(sys.argv) > 1 else 'results/v4_stop_points.csv'
    save(out, out_file, {'source': 'results/v3_methods.csv, replanned arm', 'pinned': 'both nearest static surfaces 0.75-0.83 m from the vehicle center'}, t); print(sum(r['pinned'] for r in out), 'of', len(out), 'pinned')
