# Second-round results (28 December 2026)

New macOS reconstruction results, never results of the unavailable Windows project. Each CSV has a `_metadata.json` with the command, settings and code hashes. "Clean" means the vehicle reached the goal with zero contact steps. Unless stated otherwise: trajectory families 0-2, seeds 1-20 (60 cases per row), one start and goal, 1,600-step limit, LiDAR check and safety hold on.

Seeds: settings were chosen on 101-106, checkpoints on 201-210, and training used 1000-9999. Benchmark seeds 1-5 were not fully untouched: their pilot failures were inspected during diagnosis and prompted the margin idea. Seeds 11-20 alone show the same direction (`results/v2_paired_statistics.json`).

## Corrections to the pilot

1. **PPO was trained backwards.** The policy gradient in `numpy_rl.py` had a reversed sign. In a toy task where one action always pays, that action's probability fell to about 0.0001 on 3/3 seeds; after the fix it rises above 0.9 on 3/3 (`tests/test_units.py`). Pilot PPO scores, and the policy inside the pilot hybrid, came from the faulty update.
2. **The "three-seed" fresh-check ablation had two distinct check-off outcomes.** Seeds 1 and 19 are identical because the vehicle only hit a static pillar and never met a mover.
3. **Most pilot planner stalls had a static cause.** Planners allowed routes 0.24 m from obstacles while the reactive layer pushes away inside 0.8 m, so vehicles stalled beside the pillar.
4. **`front_camera` faces backwards.** It is unchanged; a new, correctly aimed `goal_camera` is used.
5. Moving obstacles pass through pillars and each other. MuJoCo reports no contact between them, so contact counts involve the vehicle only.

## Replanning

Clean reaches out of 60. Replanning searches every 1 s from the current pose and switches route only if the current one is blocked or the new one is at least 10% shorter. "Wide" is a 0.65 m planning margin; "original" is 0.24 m. The search budget is the same in every arm: A* 0.5 m grid, RRT 2,500, RRT* 3,500 and hybrid 1,200 iterations.

| Planner | Fixed, original | Replan, original | Fixed, wide | Replan, wide | Replan from LiDAR tracks, wide |
|---|---:|---:|---:|---:|---:|
| A* | 49 | 52 | 54 | 60 | 60 |
| RRT | 41 | 46 | 50 | 54 | 54 |
| RRT* | 38 | 48 | 48 | 60 | 60 |
| PPO-guided RRT* | 41 | 49 | 52 | 58 | 58 |

| Planner | Fixed, original: reach / contact runs / contact steps / mean holds / path of reaches | Replan, wide: same measures |
|---|---|---|
| A* | 51 / 2 / 71 / 191 / 11.27 m | 60 / 0 / 0 / 92 / 11.24 m |
| RRT | 41 / 3 / 98 / 144 / 12.91 m | 54 / 0 / 0 / 52 / 12.62 m |
| RRT* | 39 / 1 / 33 / 213 / 11.41 m | 60 / 0 / 0 / 66 / 11.55 m |
| PPO-guided RRT* | 41 / 1 / 29 / 254 / 11.56 m | 58 / 0 / 0 / 84 / 11.87 m |

- The combined change helps all four planners (exact paired p of 0.0044 or lower for each, uncorrected). At the original margin, replanning alone is not conclusive for A* (p=0.38) or RRT (p=0.40).
- Failures remain: RRT 6/60 and the hybrid 2/60 ran out of time. Replanning at the original margin still had contact runs (A* 2, RRT 3, RRT* 2).
- **A failed design:** on development seeds, switching to every new route cut RRT from 12/18 to 1/18 at a 0.5 s period, because successive random routes disagree (`results/replanning_dev.csv`).
- "Replan" arms read true mover positions, as the initial snapshot does. The last column uses only the controller's LiDAR tracks, which are still labeled by geometry ID.
- **Cost:** alone on an idle M4, one search takes 0.045 s (A*), 0.004 s (RRT), 0.37 s (RRT*) and 0.13 s (hybrid), measured from the start pose (`results/v2_planner_timing.csv`). Times inside the flight CSVs are inflated by parallel jobs; there RRT* averaged 1.26 s. Simulated time pauses during a search, so planning delay is not modeled.
- With only 500 iterations (0.03-0.05 s), replanned RRT* reached 58/60 clean and the hybrid 60/60 (`results/v2_realtime.csv`).

## DQN and PPO

| Checkpoint | Benchmark start | Random starts | Quadrotor model |
|---|---:|---:|---:|
| Pilot DQN | 1/60 | not run | not run |
| Pilot PPO | 0/60 | not run | not run |
| Retrained DQN | 60/60 | 59/60 | 36/60 |
| Retrained PPO | 60/60 | 60/60 | 51/60 |

- Several things changed together: the PPO sign fix, 0.1 s action holds (was 0.01 s), obstacle seeds and families drawn per episode (was one fixed seed), half of episodes from random starts, a simpler reward, bootstrapping through timeouts, double-Q targets, and training inside the benchmark flight loop. Their separate effects were not measured.
- Three training seeds each, 200,000 decisions (up to 2 million control ticks), about 11 minutes. Every seed's selected checkpoint validated at 30/30. DQN swings between 0% and 100% from one evaluation to the next, so it depends on checkpoint selection; PPO is steadier. See `results/figures/training_curves.png`.
- **Both learned nearly the same detour every time:** along the south-east edge, away from the movers, varying by under 0.5 m across obstacle seeds. Path length is about 13.7 m, against 11.2 m for replanned A*. This is one goal in one arena.

## Does PPO guidance help RRT*?

Fixed routes, original margin, 1,200 iterations in every arm (`results/v2_guidance.csv`):

| Guidance | Clean reaches |
|---|---:|
| None (plain RRT*) | 39/60 |
| Uniform random directions | 45/60 |
| Pilot PPO | 44/60 |
| Retrained PPO | 41/60 |

No measured benefit from the learned policy (retrained PPO against none p=0.85, against random p=0.56). The pilot hybrid's lead over RRT* should not be credited to PPO.

## Sensing without geometry IDs

Camera scoring on seeds 11-16, 18 flights (`results/camera_localization.csv`):

| Condition | Detected when clearly visible | Median error | 90th percentile | Detected when partly hidden |
|---|---:|---:|---:|---:|
| Clean | 100% | 0.03 m | 0.08 m | 34% |
| Half brightness | 99.7% | 0.02 m | 0.19 m | 26% |
| 5% pixel noise | 99.4% | 0.02 m | 0.15 m | 30% |
| 10% pixel noise | 82% | 0.10 m | 0.81 m | 22% |
| 30% of detections dropped | 68% | 0.03 m | 0.08 m | 19% |

Errors are for clearly visible obstacles. Partly hidden ones can still give wrong positions, up to 7.9 m on clean images. The onboard camera had no view of a mover in 577 of 1,080 checks.

In flight, with fixed routes and the 0.65 m margin (`results/v2_perception.csv`, clean reaches):

| Safety-gate sensing | A* | RRT |
|---|---:|---:|
| Geometry-ID labels | 54 | 50 |
| LiDAR only, no IDs | 55 | 53 |
| LiDAR + camera, no IDs | 56 | 51 |
| No IDs, 30% missed and 30% LiDAR dropout | 57 | 53 |

Removing the IDs did not measurably hurt. The camera added no measurable benefit over ID-free LiDAR, and the LiDAR + camera arm had two RRT contact runs. The avoidance push still reads raw LiDAR ranges in every arm.

## Vehicle model

All six methods with the quadrotor model, replanning and the wide margin (`results/v2_vehicle.csv`), clean reaches out of 60: A* 57 (3 contact runs), RRT 52, RRT* 60, DQN 36, PPO 51, hybrid 58 (1 contact run). Controllers and policies were not retuned or retrained. See `docs/vehicle_model.md`.

## Fresh pre-command check, 60 cases

| Control | Check | Reach | Clean | Contact runs | Static / moving contact runs |
|---|---|---:|---:|---:|---:|
| Straight to goal | on | 36 | 34 | 7 | 0 / 7 |
| Straight to goal | off | 60 | 0 | 60 | 57 / 31 |
| A* route | on | 51 | 49 | 2 | 0 / 2 |
| A* route | off | 60 | 36 | 24 | 1 / 24 |

The check trades completed runs for far fewer contacts. "Off" also disables avoidance and the safety hold. Even with it on, movers still hit the vehicle in some runs, so this is not a safety guarantee.
