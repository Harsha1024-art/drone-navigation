"""Development-only sweep on generated courses 3001-3040: flight margin, and unsaturated search budgets."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from drone_nav.experiment import grid, run_cases, save, summarize
if __name__ == '__main__':
    t = time.time(); base = {'varied_course': True, 'max_steps': 2000, 'replan_period_s': 1., 'rrt_star_iterations': 800, 'hybrid_iterations': 800}
    arms = [{**base, 'arm': f'margin {m}', 'margin': m} for m in (.24, .45, .65)]
    rows = run_cases(grid(arms, ('A*', 'RRT', 'RRT*'), (0,), range(3001, 3041)), 8); save(rows, 'results/v3_dev_margin.csv', {'arms': arms}, t); summarize(rows); print(time.time()-t)
