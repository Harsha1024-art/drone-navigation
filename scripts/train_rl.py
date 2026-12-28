"""Train DQN or PPO in the benchmark flight loop and record curves and provenance.

Training draws obstacle seeds 1000-9999 across all three families. The kept checkpoint is the
one with the best score on validation seeds 201-210; benchmark seeds 1-20 are never used here.
"""
import argparse, csv, hashlib, json, os, sys, time
for v in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(v, '1')
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'src'))
from drone_nav.nav_env import PilotEnv, TRAIN_SEEDS, VALIDATION_SEEDS, VARIED_TRAIN_SEEDS, VARIED_VALIDATION_SEEDS
from drone_nav.numpy_rl import DQN, PPO


def validate(agent, kind, env):
    reach = clean = 0; ret = 0.
    seeds = VARIED_VALIDATION_SEEDS if env.varied else VALIDATION_SEEDS; families = (0,) if env.varied else (0, 1, 2)
    for family in families:
        for seed in seeds:
            obs = env.reset(seed, family); done = False; contacts = 0
            while not done:
                a = agent.act(obs, eps=0) if kind == 'dqn' else agent.act(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(a); ret += r; contacts += info['contacts']; done = term or trunc
            reach += info['success']; clean += info['success'] and not contacts
    n = len(families)*len(seeds); return {'val_reach': reach/n, 'val_clean': clean/n, 'val_return': ret/n}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('algorithm', choices=('dqn', 'ppo')); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--decisions', type=int, default=200000); ap.add_argument('--random-start', type=float, default=.5); ap.add_argument('--gamma', type=float, default=.99)
    ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--entropy', type=float, default=.01); ap.add_argument('--evals', type=int, default=10)
    ap.add_argument('--max-minutes', type=float, default=30.); ap.add_argument('--varied', action='store_true', help='train on generated courses'); ap.add_argument('--tag', default='v2'); a = ap.parse_args(); started = time.time()
    stem = f'{a.algorithm}_{a.tag}_seed_{a.seed}'; model = ROOT/'models'/f'{stem}.npz'; curve = ROOT/'results/training'/f'{stem}.csv'
    if model.exists(): raise SystemExit(f'{model} exists; use another --tag')
    curve.parent.mkdir(parents=True, exist_ok=True); 
    if a.varied: span = dict(varied=True, max_ticks=2000); env = PilotEnv(a.seed, seed_range=VARIED_TRAIN_SEEDS, **span); val_env = PilotEnv(0, **span)
    else: env = PilotEnv(a.seed, random_start=a.random_start); val_env = PilotEnv(0)
    agent = DQN(33, 6, a.seed, a.lr) if a.algorithm == 'dqn' else PPO(33, 6, a.seed, a.lr)
    rows = []; best = None; returns = []; wins = []; ep = 0.; obs = env.reset(); t = 0; every = a.decisions//a.evals; next_eval = every

    def finish(info):
        nonlocal ep, obs
        returns.append(ep); wins.append(info['success']); ep = 0.; obs = env.reset()

    while t < a.decisions and time.time()-started < a.max_minutes*60:
        if a.algorithm == 'dqn':
            eps = max(.05, 1-t/(a.decisions*.5)); act = agent.act(obs, eps); nxt, r, term, trunc, info = env.step(act)
            agent.add(obs, act, r, nxt, term); obs = nxt; ep += r; t += 1  # a timeout is not terminal: bootstrap through it
            if agent.count > 1000 and t % 2 == 0: agent.update(128, a.gamma, double=True)
            if t % 1000 == 0: agent.sync()
            if term or trunc: finish(info)
        else:
            S, A, P, R, V, NV, E = [], [], [], [], [], [], []
            for _ in range(2048):
                p = agent.probs(obs[None])[0]; act = int(agent.rng.choice(6, p=p)); nxt, r, term, trunc, info = env.step(act)
                S.append(obs); A.append(act); P.append(p[act]); R.append(r); E.append(term or trunc); NV.append((nxt, term)); obs = nxt; ep += r; t += 1
                if term or trunc: finish(info)
            V = agent.critic.forward(np.asarray(S))[0][:, 0]; N = agent.critic.forward(np.asarray([n for n, _ in NV]))[0][:, 0]*[not d for _, d in NV]
            adv = np.zeros(len(R)); g = 0.
            for i in reversed(range(len(R))): g = R[i]+a.gamma*N[i]-V[i]+a.gamma*.95*(not E[i])*g; adv[i] = g
            agent.update(S, A, P, adv, adv+V, epochs=6, batch=128, entropy=a.entropy)
        if t >= next_eval:
            next_eval += every; row = {'decisions': t, 'sim_ticks_max': t*env.decision_ticks, 'episodes': len(returns), 'train_return_last50': float(np.mean(returns[-50:])),
                                      'train_reach_last50': float(np.mean(wins[-50:])), **validate(agent, a.algorithm, val_env), 'wall_s': round(time.time()-started, 1)}
            rows.append(row); print(stem, json.dumps(row), flush=True); score = (row['val_clean'], row['val_reach'], row['val_return'])
            if best is None or score > best[0]: best = (score, row); agent.save(model)
            with curve.open('w', newline='') as f: w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerows(rows)
    digest = lambda p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
    model.with_suffix('.json').write_text(json.dumps({
        'label': 'New macOS reconstruction checkpoint', 'command': 'PYTHONPATH=src .venv/bin/python '+' '.join(sys.argv), 'config': vars(a), 'decisions_run': t,
        'training_obstacle_seeds_inclusive': env.seed_range, 'validation_seeds': VARIED_VALIDATION_SEEDS if a.varied else VALIDATION_SEEDS, 'families': [0, 1, 2], 'policy_interval_ticks': env.decision_ticks,
        'selection': 'best validation clean reach, then reach, then return', 'selected': best[1], 'final': rows[-1], 'curve': str(curve.relative_to(ROOT)),
        'sha256': {p: digest(p) for p in (f'models/{stem}.npz', 'src/drone_nav/numpy_rl.py', 'src/drone_nav/nav_env.py', 'src/drone_nav/pilot.py', 'src/drone_nav/layout.py')}}, indent=2, default=list)+'\n')


if __name__ == '__main__': main()
