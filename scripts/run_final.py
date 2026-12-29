"""The final evaluation in docs/v5_plan.md. Safe to stop and start again: finished flights are kept."""
import argparse, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'src')); sys.path.insert(0, str(ROOT/'scripts'))
from run_missions import METHODS, grid, run
FOUR = ['APF', 'A*', 'RRT*', 'PPO']; K, A, B = 'kollwitz', 'arena', 'kollwitz-busy'; upto = lambda n: range(1, n+1)
TESTS = {
    'v5_t1_methods': (grid({'main': {}}, METHODS, [(A, range(501, 601)), (K, upto(100))]), 8),
    'v5_t2_busy': (grid({'main': {}}, METHODS, [(B, upto(50))]), 8),
    'v5_t3_ablation': (grid({'no prediction': {'predict': False}, 'no safety check': {'shield': False}, 'LiDAR only': {'sensors': 'lidar'}, 'camera only': {'sensors': 'camera'}, 'true positions': {'sensors': 'truth'}}, ['A*'], [(B, upto(50))]), 8),
    'v5_t4_conditions': (grid({'wind': {'wind_n': 1.5}, 'poor sensors': {'degraded': True}}, FOUR, [(K, upto(50))]), 8),
    'v5_t5_point_force': (grid({'point force': {'vehicle': 'point_force'}}, METHODS, [(A, range(501, 551)), (K, upto(50))]), 8),
    'v5_t6_battery': (grid({'battery logic on': {'battery_j': 3300.}, 'battery logic off': {'battery_j': 3300., 'battery_guard': False}}, ['A*'], [(K, upto(50))]), 8),
    'v5_t7_speed': (grid({f'{u} m/s': {'speed': u} for u in (.8, 1.6, 2.2, 3.)}, ['A*'], [(K, upto(50)), (B, upto(50))]), 8),
    'v5_t10_latency': (grid({'main': {}}, METHODS, [(A, range(501, 511)), (B, upto(10))]), 1),
    'v5_t8_random_guidance': (grid({'random guidance': {'guidance': 'uniform'}}, ['PPO-guided RRT*'], [(A, range(501, 601)), (K, upto(100)), (B, upto(50))]), 8)}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--only', nargs='+', choices=[*TESTS, 't9']); a = ap.parse_args()
    if subprocess.run(['git', 'log', '-1', '--format=%h', '--', 'docs/v5_plan.md'], cwd=ROOT, capture_output=True, text=True).stdout.strip() == '' or subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', 'docs/v5_plan.md', 'src', 'models', 'data/missions'], cwd=ROOT).returncode: raise SystemExit('commit the plan, code, models and missions first')
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    for name, (jobs, workers) in TESTS.items():
        if not a.only or name in a.only: run(name, jobs, workers, f'Final evaluation, docs/v5_plan.md, commit {commit}')
    if (not a.only or 't9' in a.only) and not (ROOT/'results/v5_t9_prediction.csv').exists(): subprocess.run([sys.executable, 'scripts/evaluate_prediction.py', '--jobs', 'arena:501-540', 'kollwitz:1-20', 'kollwitz-busy:1-20', '--output', 'results/v5_t9_prediction.csv'], cwd=ROOT, check=True)
