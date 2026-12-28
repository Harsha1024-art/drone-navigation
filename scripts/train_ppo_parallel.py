"""PPO on generated courses with parallel rollouts and a sparse-to-dense curriculum.

Course density is drawn from U(0, 1) for the first 30% of training, U(0.5, 1) up to 60%, and
is then full on 3 episodes of 4. Validation always uses full-density courses 2001-2030.
"""
import argparse, csv, hashlib, json, os, sys, time
for v in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(v, '1')
from multiprocessing import get_context
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'src'))
from drone_nav.nav_env import PilotEnv, VARIED_TRAIN_SEEDS, VARIED_VALIDATION_SEEDS
from drone_nav.numpy_rl import PPO


def density(rng, progress):
    if progress < .3: return rng.uniform(0, 1)
    if progress < .6: return rng.uniform(.5, 1)
    return 1. if rng.random() < .75 else rng.uniform(.3, 1)


def worker(pipe, seed, width):
    env = PilotEnv(seed, varied=True, max_ticks=2000, seed_range=VARIED_TRAIN_SEEDS); val = PilotEnv(0, varied=True, max_ticks=2000); agent = PPO(33, 6, seed, width=width); progress = [0.]
    env.density = lambda: density(env.rng, progress[0]); obs = env.reset(); ep = 0.
    while True:
        task, weights, arg = pipe.recv()
        if task == 'stop': return
        agent.actor.W, agent.actor.b = weights
        if task == 'validate':
            out = []
            for s in arg:
                o = val.reset(s, 0); done = False; hits = 0; ret = 0.
                while not done: o, r, term, trunc, info = val.step(agent.act(o, deterministic=True)); ret += r; hits += info['contacts']; done = term or trunc
                out.append((info['success'], info['success'] and not hits, ret))
            pipe.send(out); continue
        n, progress[0] = arg; S, A, P, R, N, T, E, done_eps = [], [], [], [], [], [], [], []
        for _ in range(n):
            p = agent.probs(obs[None])[0]; a = int(agent.rng.choice(6, p=p)); nxt, r, term, trunc, info = env.step(a); ep += r
            S.append(obs); A.append(a); P.append(p[a]); R.append(r); N.append(nxt); T.append(term); E.append(term or trunc); obs = nxt
            if term or trunc: done_eps.append((ep, info['success'])); ep = 0.; obs = env.reset()
        pipe.send((np.array(S), np.array(A), np.array(P), np.array(R), np.array(N), np.array(T), np.array(E), done_eps))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seed', type=int, required=True); ap.add_argument('--decisions', type=int, default=2400000); ap.add_argument('--workers', type=int, default=8); ap.add_argument('--rollout', type=int, default=512)
    ap.add_argument('--gamma', type=float, default=.99); ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--entropy', type=float, default=.01); ap.add_argument('--width', type=int, default=128); ap.add_argument('--evals', type=int, default=20)
    ap.add_argument('--tag', default='v3b'); a = ap.parse_args(); started = time.time(); stem = f'ppo_{a.tag}_seed_{a.seed}'; model = ROOT/'models'/f'{stem}.npz'; curve = ROOT/'results/training'/f'{stem}.csv'
    if model.exists(): raise SystemExit(f'{model} exists; use another --tag')
    agent = PPO(33, 6, a.seed, a.lr, width=a.width); ctx = get_context('spawn'); pipes = []; procs = []
    for i in range(a.workers):
        here, there = ctx.Pipe(); q = ctx.Process(target=worker, args=(there, 1000*a.seed+i, a.width), daemon=True); q.start(); pipes.append(here); procs.append(q)
    t = 0; every = a.decisions//a.evals; next_eval = every; rows = []; best = None; recent = []
    while t < a.decisions:
        weights = (agent.actor.W, agent.actor.b)
        for p in pipes: p.send(('rollout', weights, (a.rollout, t/a.decisions)))
        parts = []
        for p in pipes:
            S, A, P, R, N, T, E, eps = p.recv(); V = agent.critic.forward(S)[0][:, 0]; NV = agent.critic.forward(N)[0][:, 0]*~T; adv = np.zeros(len(R)); g = 0.
            for i in reversed(range(len(R))): g = R[i]+a.gamma*NV[i]-V[i]+a.gamma*.95*(not E[i])*g; adv[i] = g
            parts.append((S, A, P, adv, adv+V)); recent += eps
        S, A, P, adv, ret = (np.concatenate(x) for x in zip(*parts)); t += len(S); agent.lr = a.lr*max(.1, 1-t/a.decisions); agent.update(S, A, P, adv, ret, epochs=6, batch=256, entropy=a.entropy); recent = recent[-200:]
        if t >= next_eval:
            next_eval += every; weights = (agent.actor.W, agent.actor.b)
            for i, p in enumerate(pipes): p.send(('validate', weights, VARIED_VALIDATION_SEEDS[i::a.workers]))
            v = np.array([r for p in pipes for r in p.recv()], float).mean(axis=0)
            row = {'decisions': t, 'train_return_last200': float(np.mean([r for r, _ in recent])), 'train_reach_last200': float(np.mean([s for _, s in recent])), 'val_reach': v[0], 'val_clean': v[1], 'val_return': v[2], 'wall_s': round(time.time()-started, 1)}
            rows.append(row); print(stem, json.dumps(row), flush=True); score = (v[1], v[0], v[2])
            if best is None or score > best[0]: best = (score, row); agent.save(model)
            with curve.open('w', newline='') as f: w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerows(rows)
    for p in pipes: p.send(('stop', None, None))
    digest = lambda p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
    model.with_suffix('.json').write_text(json.dumps({'label': 'New macOS reconstruction checkpoint', 'command': '.venv/bin/python '+' '.join(sys.argv), 'config': vars(a), 'curriculum': __doc__, 'decisions_run': t, 'training_seeds_inclusive': VARIED_TRAIN_SEEDS, 'validation_seeds': VARIED_VALIDATION_SEEDS,
        'policy_interval_ticks': 10, 'selection': 'best validation clean reach, then reach, then return', 'selected': best[1], 'final': rows[-1], 'curve': str(curve.relative_to(ROOT)),
        'sha256': {p: digest(p) for p in (f'models/{stem}.npz', 'src/drone_nav/numpy_rl.py', 'src/drone_nav/nav_env.py', 'src/drone_nav/pilot.py', 'src/drone_nav/layout.py')}}, indent=2, default=list)+'\n')


if __name__ == '__main__': main()
