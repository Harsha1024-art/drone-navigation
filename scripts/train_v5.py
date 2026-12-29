"""Train PPO or DQN on both environments with parallel rollouts (see fast_env.py)."""
import argparse, csv, hashlib, json, os, sys, time
for v in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(v, '1')
from multiprocessing import get_context
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'src'))
from drone_nav.fast_env import ARENA_SEEDS, VALIDATION, FastEnv
from drone_nav.numpy_rl import DQN, MLP, PPO


def worker(pipe, seed):
    env, val = FastEnv(seed), FastEnv(0); rng = np.random.default_rng(seed); net = MLP(33, 6, rng, 128); obs = env.reset(); total = 0.
    while True:
        task, weights, arg = pipe.recv()
        if task == 'stop': return
        net.W, net.b = weights
        if task == 'validate':
            out = []
            for case in arg:
                o = val.reset(case); done = False; ret = 0.
                while not done: o, r, term, trunc, info = val.step(int(np.argmax(net.forward(o[None])[0][0]))); ret += r; done = term or trunc
                out.append((case[0] == 'arena', info['success'], info['crash'], ret))
            pipe.send(out); continue
        n, env.progress, eps = arg; S, A, P, R, N, T, E, ends = [], [], [], [], [], [], [], []
        for _ in range(n):
            q = net.forward(obs[None])[0][0]
            if eps is None: p = np.exp(q-q.max()); p /= p.sum(); a = int(rng.choice(6, p=p)); prob = p[a]
            else: a = int(rng.integers(6)) if rng.random() < eps else int(np.argmax(q)); prob = 1.
            nxt, r, term, trunc, info = env.step(a); total += r; S.append(obs); A.append(a); P.append(prob); R.append(r); N.append(nxt); T.append(term); E.append(term or trunc); obs = nxt
            if term or trunc: ends.append((total, info['success'])); total = 0.; obs = env.reset()
        pipe.send(tuple(map(np.array, (S, A, P, R, N, T, E)))+(ends,))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--algorithm', choices=('ppo', 'dqn'), required=True); ap.add_argument('--seed', type=int, required=True); ap.add_argument('--decisions', type=int, default=2400000); ap.add_argument('--workers', type=int, default=8); ap.add_argument('--evals', type=int, default=16); ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--entropy', type=float, default=.01); a = ap.parse_args()
    started = time.time(); stem = f'{a.algorithm}_v5_seed_{a.seed}'; model = ROOT/'models'/f'{stem}.npz'; curve = ROOT/'results/training'/f'{stem}.csv'
    if model.with_suffix('.json').exists(): print(stem, 'already trained'); return
    ppo = a.algorithm == 'ppo'; ctx = get_context('spawn'); pipes = []; agent = PPO(33, 6, a.seed, a.lr, width=128) if ppo else DQN(33, 6, a.seed, a.lr)
    if not ppo:
        agent.net = MLP(33, 6, agent.rng, 128); agent.target = MLP(33, 6, agent.rng, 128); agent.sync(); size = 400000
        agent.obs = np.zeros((size, 33), np.float32); agent.next = np.zeros((size, 33), np.float32); agent.actions = np.zeros(size, int); agent.rewards = np.zeros(size); agent.done = np.zeros(size)
    for i in range(a.workers): here, there = ctx.Pipe(); ctx.Process(target=worker, args=(there, 1000*a.seed+i), daemon=True).start(); pipes.append(here)
    t = 0; every = a.decisions//a.evals; nxt = every; rows = []; best = None; recent = []; n = 512 if ppo else 64; updates = 0
    while t < a.decisions:
        net = agent.actor if ppo else agent.net; frac = t/a.decisions; eps = None if ppo else max(.05, 1-frac/.3)
        for p in pipes: p.send(('rollout', (net.W, net.b), (n, frac, eps)))
        parts = [p.recv() for p in pipes]; agent.lr = a.lr*max(.1, 1-frac); recent = (recent+[e for q in parts for e in q[7]])[-300:]
        if ppo:
            data = []
            for S, A, P, R, N, T, E, _ in parts:
                V = agent.critic.forward(S)[0][:, 0]; NV = agent.critic.forward(N)[0][:, 0]*~T; adv = np.zeros(len(R)); g = 0.
                for i in reversed(range(len(R))): g = R[i]+.99*NV[i]-V[i]+.99*.95*(not E[i])*g; adv[i] = g
                data.append((S, A, P, adv, adv+V))
            agent.update(*(np.concatenate(x) for x in zip(*data)), epochs=6, batch=256, entropy=a.entropy)
        else:
            for S, A, _, R, N, T, _, _ in parts:
                ix = (agent.at+np.arange(len(R))) % len(agent.rewards); agent.obs[ix] = S; agent.actions[ix] = A; agent.rewards[ix] = R; agent.next[ix] = N; agent.done[ix] = T; agent.at = (agent.at+len(R)) % len(agent.rewards); agent.count = min(agent.count+len(R), len(agent.rewards))
            if t > 20000:
                for _ in range(48):
                    agent.update(batch=256, double=True); updates += 1
                    if updates % 1500 == 0: agent.sync()
        t += n*a.workers
        if t >= nxt:
            nxt += every; net = agent.actor if ppo else agent.net
            for i, p in enumerate(pipes): p.send(('validate', (net.W, net.b), VALIDATION[i::a.workers]))
            v = np.array([r for p in pipes for r in p.recv()], float); ar = v[v[:, 0] == 1]; ci = v[v[:, 0] == 0]
            row = {'decisions': t, 'train_return': float(np.mean([r for r, _ in recent])), 'train_reach': float(np.mean([s for _, s in recent])), 'val_arena_reach': ar[:, 1].mean(), 'val_city_reach': ci[:, 1].mean(), 'val_crash': v[:, 2].mean(), 'val_return': v[:, 3].mean(), 'wall_s': round(time.time()-started, 1)}
            rows.append(row); print(stem, {k: round(float(x), 3) for k, x in row.items()}, flush=True); score = (v[:, 1].mean(), row['val_return'])
            if best is None or score > best[0]: best = (score, row); agent.save(model)
            with curve.open('w', newline='') as f: w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerows(rows)
    for p in pipes: p.send(('stop', None, None))
    digest = lambda p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
    model.with_suffix('.json').write_text(json.dumps({'label': 'New macOS reconstruction checkpoint', 'command': 'PYTHONPATH=src .venv/bin/python '+' '.join(sys.argv), 'config': vars(a), 'decisions_run': t, 'training_data': f'arena courses with seeds {ARENA_SEEDS}, random tasks on the boxhagen map', 'validation': 'arena 7031-7060 and boxhagen missions 31-60, without the safety layer', 'selection': 'best validation reach, then return', 'selected': best[1], 'final': rows[-1], 'curve': str(curve.relative_to(ROOT)),
        'sha256': {p: digest(p) for p in (f'models/{stem}.npz', 'src/drone_nav/fast_env.py', 'src/drone_nav/numpy_rl.py', 'src/drone_nav/city.py')}}, indent=2)+'\n')


if __name__ == '__main__': main()
