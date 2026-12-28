# Pilot results

> **Superseded in part.** Kept as the record of the first round. PPO here was trained with a reversed gradient sign, check-off seeds 1 and 19 of the fresh-check pilot are the same trajectory, and the RRT/RRT* stalls mostly came from a planning margin smaller than the avoidance distance. See `docs/v2_results.md`.

All values below are fresh runs from this reconstruction, never historical Windows results. The pilot controller uses the 1 kg MuJoCo body, goal-velocity control, and the optional fresh LiDAR check. Seeds alter the moving-obstacle trajectory. Collision steps counts simulation frames with one or more contacts, not distinct impacts.

## Fresh pre-command check: paired three-seed pilot

| Check | Goal reaches | Median sim time (s) | Median path (m) | Median minimum LiDAR (m) | Median contact steps |
|---|---:|---:|---:|---:|---:|
| On | 3/3 | 13.61 | 11.50 | 0.740 | 0 |
| Off | 3/3 | 10.88 | 10.54 | 0.191 | 178 |

Raw data: results/pilot_matrix.csv and results/pilot_matrix.json. In this scene, enabling the check traded longer paths and time for fewer close returns and contact frames. This is only three seeds in one scenario family, so it does not establish general safety.

## DQN and PPO pilots

The selected local NumPy models used 200,000 training steps each on seed 44 with two moving obstacles, the integrated LiDAR tracker, and safety hold. DQN used alignment reward 0.04 and reached the goal in 2 of 125 training episodes; PPO reached the goal in 0 of 125. Both direct-control policies reached 0/15 in the expanded benchmark. All rows, including failures, are in results/multifamily_benchmark.csv; isolated RL evaluation rows are in results/dqn_pilot_eval.csv and results/ppo_pilot_eval.csv.

## PPO-guided RRT* pilot

The planner uses the selected seed-44 PPO network to choose 55% of tree expansion directions; the remaining proposals use the RRT* goal-biased random sampler. It produced three collision-valid paths in results/hybrid_pilot.csv. The current PPO model has not learned closed-loop goal reaching, so this verifies integration and route validity only; it gives no evidence of a learned-guidance advantage.

## Earlier ten-seed matched flight pilot

Every method used seeds 1–10, the same initial/goal positions, two actual seeded moving obstacle trajectories, the same MuJoCo vehicle, route/policy controller timing, fresh LiDAR check, and safety hold. Classical and hybrid routes were planned against the obstacle's initial snapshot, then executed while it moved. Results:

| Method | Goal reaches | Mean path among reaches (m) | Mean planning time (s) |
|---|---:|---:|---:|
| A* | 7/10 | 10.883 | 0.368 |
| RRT | 5/10 | 13.023 | 0.005 |
| RRT* | 6/10 | 11.053 | 9.246 |
| DQN | 0/10 | — | 0 |
| PPO | 0/10 | — | 0 |
| PPO-guided RRT* | 7/10 | 11.622 | 1.408 |

This first batch uses one trajectory family. It is retained in results/six_method_benchmark.csv as the initial benchmark.

## Expanded three-family six-method pilot

The expanded benchmark used trajectory families 0–2 and seeds 1–5 per family (90 runs). Every method shared the start/goal, 1,600-step limit, vehicle, fresh LiDAR check, tracker, and safety hold. Classical and hybrid routes used initial obstacle positions and were not replanned while obstacles moved. See results/multifamily_metadata.json for configuration and results/multifamily_benchmark.csv for raw rows.

| Method | Family 0 | Family 1 | Family 2 | Total reaches | Contact runs |
|---|---:|---:|---:|---:|---:|
| A* | 5/5 | 5/5 | 5/5 | 15/15 | 1/15 |
| RRT | 3/5 | 4/5 | 3/5 | 10/15 | 0/15 |
| RRT* | 3/5 | 2/5 | 1/5 | 6/15 | 0/15 |
| DQN | 0/5 | 0/5 | 0/5 | 0/15 | 3/15 |
| PPO | 0/5 | 0/5 | 0/5 | 0/15 | 0/15 |
| PPO-guided RRT* | 3/5 | 5/5 | 4/5 | 12/15 | 0/15 |

Mean path length among successful runs: A* 11.252 m, RRT 12.527 m, RRT* 11.414 m, and hybrid 11.735 m. Mean planning times across these planner runs: A* 0.449 s, RRT 0.005 s, RRT* 9.638 s, and hybrid 1.442 s. These timings are not a matched-effort comparison because budgets differ. A* had one contact run; DQN had three contact runs, all in family 2. Goal success and collision-free execution are separate outcomes. Five seeds per family is still a small pilot; hybrid reach count does not isolate a benefit from PPO guidance.

## Reward-shaping ablation

An earlier 120,000-step one-obstacle run (seed 42) increased the dense action/goal alignment reward. DQN reached 0/75 training episodes and PPO 0/75; both also scored 0/3 on isolated evaluation. The stronger shaping increased reported returns without improving goal reach. Seed-42 checkpoints and evaluation rows remain for audit.
