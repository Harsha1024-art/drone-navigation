"""Generate and save missions so that every run and the application load the identical set."""
import hashlib, json, sys
from multiprocessing import get_context
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'src'))
from drone_nav.city import make_arena, make_busy, make_mission, to_json, MAPS

# Development uses the boxhagen map and arena seeds 7001+. The final test uses the kollwitz map and arena seeds 501-600.
SETS = {'boxhagen': range(1, 61), 'kollwitz': range(1, 101), 'arena': [*range(501, 601), *range(7001, 7061)], 'boxhagen-busy': range(1, 21), 'kollwitz-busy': range(1, 51)}


def one(job): k, s = job; return k, s, to_json(make_arena(s) if k == 'arena' else make_busy(s, k[:-5]) if k.endswith('-busy') else make_mission(s, k))


if __name__ == '__main__':
    SETS = {k: v for k, v in SETS.items() if not (ROOT/f'data/missions/{k}.json').exists()}   # saved missions are never overwritten
    out = {k: {} for k in SETS}
    with get_context('spawn').Pool(8) as pool:
        for k, s, m in pool.imap_unordered(one, [(k, s) for k in SETS for s in SETS[k]]): out[k][str(s)] = m
    for k, ms in out.items():
        path = ROOT/f'data/missions/{k}.json'
        path.parent.mkdir(exist_ok=True); path.write_text(json.dumps({'map': f'berlin_{k.split("-")[0]}_raw.json' if k != 'arena' else None, 'credit': 'Map data (c) OpenStreetMap contributors, ODbL' if k != 'arena' else '', 'generator_sha256': hashlib.sha256((ROOT/'src/drone_nav/city.py').read_bytes()).hexdigest(), 'missions': dict(sorted(ms.items(), key=lambda q: int(q[0])))}))
        print(k, len(ms))
