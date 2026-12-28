"""Matched flight cases, run in parallel, with config and code hashes saved beside results."""
from __future__ import annotations
from dataclasses import replace
import csv, hashlib, json, os, platform, sys, time
for _v in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'): os.environ.setdefault(_v, '1')
from multiprocessing import Pool
import numpy as np
from .layout import make_layout
from .numpy_rl import DQN, PPO
from .pilot import MujocoPilot, ROOT, START, GOAL
from .planning import AStar3D, GoalHeuristic, RRT3D, RRTStar3D, PPOGuidedRRTStar, make_world
from .replanning import PeriodicReplanner, plan_with_fallback
from .scenario import moving_obstacle_position

METHODS = ('A*', 'RRT', 'RRT*', 'DQN', 'PPO', 'PPO-guided RRT*')
PLANNERS = ('A*', 'RRT', 'RRT*', 'PPO-guided RRT*')
DEFAULTS = {'arm': 'default', 'margin': .24, 'replan_period_s': None, 'obstacle_source': 'truth', 'adoption': 'improve', 'fresh_check': True, 'max_steps': 1600, 'random_start': False, 'varied_course': False,
            'vehicle': 'point_force', 'range_gate': False, 'track_timeout_s': None,
            'rrt_iterations': 2500, 'rrt_star_iterations': 3500, 'hybrid_iterations': 1200, 'hybrid_policy': 'ppo', 'hybrid_ray_model': 'approximate',
            'dqn_model': 'models/dqn_seed_44.npz', 'ppo_model': 'models/ppo_seed_44.npz', 'static_avoid_radius': .8, 'avoid_mode': 'push', 'hold_gate': True, 'without_movers': False, 'policy_interval': 1, 'policy_mode': 'argmax', 'perception': None}
_agents = {}


class Sampled:
    """Draws PPO actions from the policy distribution, as in training, with a per-case seed."""
    def __init__(self, agent): self.agent = agent
    def act(self, obs, deterministic=False): return self.agent.act(obs, deterministic=False)


def _agent(cls, path):
    if path not in _agents: _agents[path] = cls.load(ROOT/path)
    return _agents[path]


def planner_factory(name, c):
    if name == 'A*': return lambda world, seed: AStar3D(world)
    if name == 'RRT': return lambda world, seed: RRT3D(world, seed=seed, iterations=c['rrt_iterations'])
    if name == 'RRT*': return lambda world, seed: RRTStar3D(world, seed=seed, iterations=c['rrt_star_iterations'])
    policy = {'uniform': lambda: None, 'goal_heuristic': GoalHeuristic, 'ppo': lambda: _agent(PPO, c['ppo_model'])}[c['hybrid_policy']]()
    return lambda world, seed: PPOGuidedRRTStar(world, policy, seed=seed, iterations=c['hybrid_iterations'], ray_model=c['hybrid_ray_model'])


def random_start(seed, family):
    """Seeded free start, at least 3 m from the goal and 0.8 m clear of every obstacle at t=0."""
    rng = np.random.default_rng([seed, family, 77]); world = make_world([moving_obstacle_position(0, seed, i, family) for i in (0, 1)], 1.)
    while True:
        p = rng.uniform([-4.8, -4.8, 1.], [4.8, 4.8, 3.])
        if world.free(p) and np.linalg.norm(p-GOAL) > 3: return p


def run_case(case):
    c = {**DEFAULTS, **case}; name, family, seed = c['algorithm'], c['family'], c['seed']
    layout = make_layout(seed) if c['varied_course'] else None
    if c['without_movers']: layout = replace(layout, movers=())
    sim = MujocoPilot(seed, c['fresh_check'], family, layout=layout, vehicle=c['vehicle'], policy_interval=c['policy_interval'],
                      range_gate=c['range_gate'], track_timeout_s=c['track_timeout_s'], perception=c['perception'],
                      static_avoid_radius=c['static_avoid_radius'], avoid_mode=c['avoid_mode'], hold_gate=c['hold_gate'])
    start = random_start(seed, family) if c['random_start'] else START
    if layout is not None: start = np.asarray(layout.start)
    if c['random_start']: sim.data.qpos[:3] = start
    extra = {'planning_time_s': 0., 'planner_found_route': '', 'planning_margin_used_m': ''}
    if name in PLANNERS:
        make = planner_factory(name, c); centers = [moving_obstacle_position(0, seed, i, family) for i in (0, 1)] if layout is None else layout.centers(0)
        route, used, elapsed = plan_with_fallback(make, centers, start, sim.goal, c['margin'], seed, sim.world)
        extra = {'planning_time_s': elapsed, 'planner_found_route': bool(route), 'planning_margin_used_m': used}
        if route: sim.set_route(route)
        if c['replan_period_s']: sim.replanner = PeriodicReplanner(make, c['replan_period_s'], c['margin'], c['obstacle_source'], seed, c['adoption'])
    elif name == 'goal-seeking control': pass  # flies straight at the goal; used only for the fresh-check ablation
    elif name == 'DQN': sim.set_policy(_agent(DQN, c['dqn_model']), 'dqn')
    elif name == 'PPO':
        agent = _agent(PPO, c['ppo_model']); agent.rng = np.random.default_rng(1000*family+seed)
        sim.set_policy(Sampled(agent) if c['policy_mode'] == 'sample' else agent, 'ppo')
    else: raise ValueError(name)
    result, _ = sim.run(c['max_steps'])
    result['clean_success'] = result['success'] and result['collision_steps'] == 0
    if layout is not None: extra.update(pillars=len(layout.pillars), movers=len(layout.movers), straight_line_m=float(np.linalg.norm(sim.goal-start)))
    return {'arm': c['arm'], 'algorithm': name, **result, **extra, 'start_m': np.asarray(start).tolist()}


def grid(arms, algorithms, families, seeds):
    return [{**arm, 'algorithm': a, 'family': f, 'seed': s} for arm in arms for a in algorithms for f in families for s in seeds]


def run_cases(cases, workers=8):
    # Expensive planners first so that no long case is left running alone at the end.
    cost = {'RRT*': 0, 'PPO-guided RRT*': 1, 'A*': 2}
    order = sorted(range(len(cases)), key=lambda i: (not cases[i].get('replan_period_s'), cost.get(cases[i]['algorithm'], 3)))
    out = [None]*len(cases)
    with Pool(workers) as pool:
        for i, row in zip(order, pool.imap(run_case, [cases[i] for i in order])): out[i] = row
    return out


def digest(path): return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()


def save(rows, output, config, started):
    """Write CSV rows plus a metadata JSON. Refuses to overwrite existing evidence."""
    path = ROOT/output
    if path.exists(): raise FileExistsError(f'{output} exists; choose a new name so earlier evidence is kept')
    fields = list(dict.fromkeys(k for r in rows for k in r)); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f: w = csv.DictWriter(f, fieldnames=fields, restval=''); w.writeheader(); w.writerows(rows)
    import mujoco
    code = sorted(str(p.relative_to(ROOT)) for p in (ROOT/'src/drone_nav').glob('*.py'))+['models/uav_scene.xml']
    meta = {'label': 'New macOS reconstruction result; not from the unavailable Windows project', 'data_file': output, 'command': 'PYTHONPATH=src .venv/bin/python '+' '.join(sys.argv),
            'case_defaults': DEFAULTS, 'config': config, 'rows': len(rows), 'wall_time_s': round(time.time()-started, 1),
            'mujoco': mujoco.__version__, 'numpy': np.__version__, 'machine': platform.machine(), 'sha256': {p: digest(p) for p in code}}
    path.with_name(path.stem+'_metadata.json').write_text(json.dumps(meta, indent=2)+'\n')


def summarize(rows, keys=('arm', 'algorithm')):
    groups = {}
    for r in rows: groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    head = f"{' / '.join(keys):44s} {'n':>3s} reach clean contact-runs contact-steps  holds  path(m) plan(s) replan(s)/run fail"
    print(head)
    for k, g in groups.items():
        ok = [r['path_length_m'] for r in g if r['success']]
        print(f"{' / '.join(map(str, k)):44s} {len(g):3d} {sum(r['success'] for r in g):5d} {sum(r['clean_success'] for r in g):5d} {sum(r['collision_steps'] > 0 for r in g):12d} "
              f"{sum(r['collision_steps'] for r in g):13d} {np.mean([r['safety_hold_steps'] for r in g]):6.0f}  {np.mean(ok) if ok else float('nan'):7.2f} "
              f"{np.mean([r['planning_time_s'] for r in g]):7.3f} {np.mean([r.get('replan_total_s', 0) for r in g]):13.2f} {sum(r.get('replan_failures', 0) for r in g):4d}")
