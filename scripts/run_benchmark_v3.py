"""Flights on generated benchmark courses 1-100. Parts: methods, guided. See docs/v3_plan.md."""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'src'))
from drone_nav.experiment import grid, run_cases, save, summarize, PLANNERS

COURSES = range(1, 101)


def cases(part, s):
    base = {'varied_course': True, 'max_steps': 2000, 'margin': .65, 'policy_interval': 10, 'hybrid_ray_model': 'analytic', 'dqn_model': s['dqn_model'], 'ppo_model': s['ppo_model']}
    replan = {**base, 'replan_period_s': 1.}
    if part == 'methods':
        old = {**base, 'dqn_model': 'models/dqn_v2_seed_53.npz', 'ppo_model': 'models/ppo_v2_seed_53.npz'}
        return (grid([{**base, 'arm': 'fixed route'}, {**replan, 'arm': 'replanned'}], PLANNERS, (0,), COURSES)
                + grid([{**old, 'arm': 'trained on original arena'}, {**base, 'arm': 'trained on varied courses'}], ('DQN', 'PPO'), (0,), COURSES))
    if part == 'guided':
        few = {**replan, 'rrt_star_iterations': 150, 'hybrid_iterations': 150}
        return (grid([{**few, 'arm': 'none'}], ('RRT*',), (0,), COURSES)
                + grid([{**few, 'arm': 'random', 'hybrid_policy': 'uniform'}, {**few, 'arm': 'goal rule', 'hybrid_policy': 'goal_heuristic'}, {**few, 'arm': 'PPO, varied courses'}], ('PPO-guided RRT*',), (0,), COURSES))
    raise ValueError(part)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('part'); ap.add_argument('--workers', type=int, default=8); ap.add_argument('--suffix', default=''); a = ap.parse_args()
    started = time.time(); s = json.loads((ROOT/'models/selected_v3.json').read_text()); todo = cases(a.part, s); rows = run_cases(todo, a.workers)
    arms = {c['arm']: {k: v for k, v in c.items() if k not in ('algorithm', 'family', 'seed')} for c in todo}
    save(rows, f'results/v3_{a.part}{a.suffix}.csv', {'part': a.part, 'arms': arms, 'selected_checkpoints': s, 'courses': [1, 100]}, started); summarize(rows); print(f'{time.time()-started:.0f} s')
