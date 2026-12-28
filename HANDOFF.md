# Handoff

Work in this folder with its `.venv` (Python 3.12, MuJoCo 3.17, Apple M4). Results: `docs/v4_results.md` (stall diagnosis and fix), `docs/v3_results.md` (varied courses) and `docs/v2_results.md` (original arena). Report: `CAPSTONE_REPORT_DRAFT.md`.

## Check that everything works

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover tests
```

```bash
PYTHONPATH=src .venv/bin/python -m drone_nav.pilot --seed 7 --render
```

The tests take about 10 seconds and include a rerun of all 90 pilot benchmark rows, which must match exactly.

## Show it to someone

`results/demo_flights.mp4` replays saved test flights (`scripts/make_demo_video.py NEW.mp4` rebuilds it, macOS only). For a live flight:

```bash
.venv/bin/python .venv/bin/mjpython scripts/show_flight.py
```

Options: `--method astar|rrt|rrtstar|hybrid|dqn|ppo`, `--course 301` to `400`, `--avoidance original|fixed`, `--speed 2`.

## Reproduce the second round

Scripts refuse to overwrite an existing CSV, so give a new `--output`, `--suffix` or `--tag`.

| Output | Command (prefix `.venv/bin/python`) | Time |
|---|---|---|
| `results/replanning_dev.csv` | `scripts/run_replanning.py --stage dev --output NEW.csv` | 15 s |
| `results/replanning_dev_improve_rule.csv` | `scripts/run_replanning.py --stage dev2 --output NEW.csv` | 3 min |
| `results/replanning_test_classical.csv` | `scripts/run_replanning.py --stage test --methods 'A*' RRT 'RRT*' --output NEW.csv` | 13 min with 4 workers alongside other jobs |
| `results/replanning_test_hybrid.csv` | `scripts/run_replanning.py --stage test --methods 'PPO-guided RRT*' --ppo-model models/ppo_v2_seed_53.npz --hybrid-ray-model analytic --output NEW.csv` | 2 min |
| `models/{dqn,ppo}_v2_seed_{51,52,53}.npz`, `results/training/` | `scripts/train_rl.py ppo --seed 51 --tag NEW` | 11 min, six in parallel |
| `models/selected_v2.json` | `scripts/select_checkpoints.py` (overwrites) | instant |
| `results/v2_PART.csv` | `scripts/run_benchmark_v2.py PART --suffix _NEW` | up to 3 min |
| `results/camera_localization.csv` | `scripts/evaluate_camera.py --output NEW.csv` | 30 s |
| `results/v2_planner_timing.csv` | `scripts/time_planners.py`, idle machine only | 10 s |
| `results/v2_paired_statistics.json` | `scripts/paired_statistics.py` (overwrites) | instant |
| `results/figures/` | `scripts/make_figures.py` (overwrites) | 5 s |

PART is `policies`, `guidance`, `vehicle`, `starts`, `realtime`, `perception` or `freshcheck`.

## Reproduce the third round

| Output | Command (prefix `.venv/bin/python`) | Time |
|---|---|---|
| `models/{dqn,ppo}_v3_seed_{61,62,63}.npz` | `scripts/train_rl.py dqn --varied --tag NEW --seed 61 --decisions 400000 --max-minutes 40` | up to 40 min |
| `models/ppo_v3b_seed_{71,72,73}.npz` | `scripts/train_ppo_parallel.py --seed 71 --tag NEW` | 8 workers |
| `models/selected_v3.json` | `scripts/select_checkpoints.py --tag v3 --include v3b` (overwrites) | instant |
| `results/v3_guidance_test.csv` | `scripts/run_guidance_study.py --stage test --ppo models/ppo_v3b_seed_72.npz --budgets 100 200 400 --workers 9 --output results/NEW.csv` | 2 min |
| `results/v3_guidance_timing.csv` | same with `--stage dev --workers 1`, idle machine only | 40 s |
| `results/v3_guided.csv` | `scripts/run_benchmark_v3.py guided --suffix _NEW` | 1 min |
| `results/v3_methods.csv` | `scripts/run_benchmark_v3.py methods --suffix _NEW` | 5 min |
| `results/v3_statistics.json` | `scripts/analyze_v3.py` (overwrites) | 5 s |

`scripts/dev_varied.py` produced the margin sweep. The test plan is `docs/v3_plan.md`.

## Reproduce the fourth round

| Output | Command (prefix `.venv/bin/python`) | Time |
|---|---|---|
| `results/v4_stop_points.csv` | `scripts/measure_stop_points.py results/NEW.csv` | 5 s |
| `results/v4_diagnosis.csv` | `scripts/diagnose_stalls.py --courses 14 28 41 45 84 18 88 --output results/NEW.csv` | 90 s |
| `results/v4_avoidance_dev.csv` | `scripts/run_avoidance_fix.py dev --output results/NEW.csv` | 4 min |
| `results/v4_avoidance_test.csv` and `_statistics.json` | `scripts/run_avoidance_fix.py test --chosen 'static push from 0.5 m' --output results/NEW.csv` | 7 min |

## Things to know

- Use `static_avoid_radius=.5` for new flights. The default stays at 0.8 m so that earlier results reproduce.

- Varied courses come from `layout.make_layout(seed)`. Selected policies there are `models/dqn_v3_seed_63.npz` and `models/ppo_v3b_seed_72.npz`. Course seeds: 1-300 benchmark, 2001-2030 selection, 3001-3040 development, 10000-99999 training. Courses 1-400 have now been used, so choose new seeds for any further confirmatory test.

- Selected policies for the original arena are `models/dqn_v2_seed_53.npz` and `models/ppo_v2_seed_53.npz`. They need `policy_interval=10`; the pilot `*_seed_44.npz` files need the default of 1.
- `rl_env.py`, `train_agent.py` and the `run_*_pilot.py` scripts are first-round code, kept for reference. `train_agent.py` now uses the corrected PPO update, so it will not recreate the old PPO checkpoints. The older scripts write to fixed file names and would overwrite first-round evidence.
- Original-arena seeds: 1-20 benchmark, 101-106 development, 201-210 checkpoint selection, 1000-9999 training. Camera scoring uses 11-16.
- Planner timings are only valid from an idle, single-process run.
- Nothing has been committed to Git yet; the repository has no commits.

## Open

1. Test the avoidance fix with the quadrotor and with ID-free sensing. `avoid_mode='slide'` needs no IDs and looked nearly as good in development.
2. Make policy lookups cheaper before more work on PPO guidance; at matched computing time it currently loses to plain RRT*.
3. Retrain policies on the quadrotor model and simulate planning delay.

The defense deck is the [Claude Slides version](https://claude.ai/artifact/RY36kDQ1C33wyLNiBZKPYf), which Sai chose to keep. The older ChatGPT deck shows first-round numbers and is retired.
