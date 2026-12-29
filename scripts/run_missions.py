"""Fly many missions in parallel. Interrupted runs continue where they stopped.

Each finished flight is appended to results/<name>.partial.jsonl at once. The final CSV and its
metadata are written only when every flight is present, and are never overwritten.
"""
import argparse, json, os, sys, time
for v in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(v, '1')
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'src'))
from drone_nav.flight import METHODS, Config, fly


def one(job):
    arm, kind, seed, cfg = job
    try: return [arm, kind, seed, cfg['method']], fly(kind, seed, **cfg), None
    except Exception as e: return [arm, kind, seed, cfg['method']], None, f'{type(e).__name__}: {e}'


def grid(arms, methods, places):
    """arms: {name: config changes}. places: [(environment, seeds)]."""
    return [(arm, k, s, {**change, 'method': change.get('method', m)}) for k, seeds in places for s in seeds for arm, change in arms.items() for m in ([change['method']] if 'method' in change else methods)]


def digest_inputs():
    from drone_nav.experiment import digest
    files = sorted(str(p.relative_to(ROOT)) for p in [*(ROOT/'src/drone_nav').glob('*.py'), *(ROOT/'data/missions').glob('*.json'), *(ROOT/'models').glob('*_v5.npz')]); return {f: digest(f) for f in files}


def run(name, jobs, workers=8, notes='', summary=True):
    out = ROOT/f'results/{name}.csv'; part = ROOT/f'results/{name}.partial.jsonl'; started = time.time()
    if out.exists(): print(out, 'exists; not run again'); return
    flight_code = {k: v for k, v in digest_inputs().items() if not k.endswith(('fast_env.py', 'looks.py', 'operator_app.py'))}; done = {}
    if part.exists():
        lines = [json.loads(x) for x in part.read_text().splitlines()]
        if lines and lines[0]['inputs'] != flight_code: raise SystemExit(f'{part} was started with different code, missions or models; move it away first')
        done = {json.dumps(x['key']): x['row'] for x in lines[1:]}
    else: part.write_text(json.dumps({'inputs': flight_code})+'\n')
    todo = [j for j in jobs if json.dumps([j[0], j[1], j[2], j[3]['method']]) not in done]; print(f'{name}: {len(done)} done, {len(todo)} to fly', flush=True); errors = []
    todo.sort(key=lambda j: {'RRT*': 0, 'PPO-guided RRT*': 0}.get(j[3]['method'], 1) if len(todo) < 60 else 0)
    with get_context('spawn').Pool(workers) as pool, part.open('a') as f:
        for i, (key, row, error) in enumerate(pool.imap_unordered(one, todo)):
            if error: errors.append((key, error)); print('ERROR', key, error, flush=True); continue
            done[json.dumps(key)] = row; f.write(json.dumps({'key': key, 'row': row})+'\n'); f.flush()
            if (i+1) % 100 == 0: print(f'{i+1}/{len(todo)} {time.time()-started:.0f}s', flush=True)
    if errors: raise SystemExit(f'{len(errors)} flights raised errors; nothing saved')
    rows = [{'arm': j[0], **done[json.dumps([j[0], j[1], j[2], j[3]['method']])]} for j in jobs]
    if summary: summarize(rows)
    from drone_nav.experiment import save
    arms = {}
    for j in jobs: arms.setdefault(j[0], {k: v for k, v in j[3].items() if k != 'method'})
    save(rows, f'results/{name}.csv', {'notes': notes, 'config_defaults': asdict(Config()), 'arms': arms, 'inputs_sha256': flight_code}, started); part.unlink(); return rows


def summarize(rows):
    import numpy as np
    groups = {}
    for r in rows: groups.setdefault((r['arm'], r['environment'], r['method']), []).append(r)
    print(f"{'arm / environment / method':52s}   n clean contact timeout crash other events  goals  time energy(kJ) plan-ms")
    for k, g in groups.items():
        c = lambda o: sum(r['outcome'] == o for r in g); ok = [r for r in g if r['clean']]; mean = lambda q: np.mean([r[q] for r in ok]) if ok else float('nan')
        print(f"{' / '.join(k):52s} {len(g):3d} {c('completed'):5d} {sum(r['contact_events'] > 0 for r in g):7d} {c('timeout'):7d} {c('ground_crash'):5d} {len(g)-c('completed')-c('completed_with_contact')-c('timeout')-c('ground_crash'):5d} {sum(r['contact_events'] for r in g):6d} {np.mean([r['goals_reached']/r['goals'] for r in g]):6.2f} {mean('time_s'):5.1f} {mean('energy_j')/1000:9.2f} {1000*np.mean([r['plan_mean_s'] for r in g]):7.1f}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--name', required=True); ap.add_argument('--arms', default='{"base": {}}', help='JSON'); ap.add_argument('--methods', nargs='+', default=list(METHODS)); ap.add_argument('--jobs', nargs='+', required=True); ap.add_argument('--workers', type=int, default=8); ap.add_argument('--notes', default=''); a = ap.parse_args()
    places = [(j.split(':')[0], range(int(j.split(':')[1].split('-')[0]), int(j.split(':')[1].split('-')[1])+1)) for j in a.jobs]; run(a.name, grid(json.loads(a.arms), a.methods, places), a.workers, a.notes)


if __name__ == '__main__': main()
