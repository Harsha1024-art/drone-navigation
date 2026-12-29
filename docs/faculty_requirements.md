# Faculty requirements and evidence

Status on 29 December 2026, after the final round. "Verified" means shown in simulation by the files listed. Nothing here was tested on a real drone.

| # | Requirement | Status | Evidence | Limits that remain |
|---|---|---|---|---|
| 1 | Functional simulation-based navigation system | Verified in simulation | `src/drone_nav/flight.py`, `results/v5_t1_methods.csv`, `tests/` | Known map; simulated sensors |
| 2 | Dynamic obstacle prediction and movement estimation | Verified in simulation | `src/drone_nav/sensing.py`, `results/v5_t9_prediction.csv`, `results/v5_t3_ablation.csv` | Obstacles are coloured spheres. No gain in the arena at 1 s, worse at 2 s. No flight benefit measured from adding the camera |
| 3 | Reinforcement learning navigation | Verified in simulation | `models/*_v5*`, `results/training/*_v5_*`, `docs/v5_training.md`, `results/v5_t1_methods.csv` | PPO 186 and DQN 108 clean of 250, well behind the planners. Unequal training budgets |
| 4 | Safety-constrained avoidance and adaptive paths | Verified in simulation | `src/drone_nav/safety.py`, `results/v5_t2_busy.csv`, `results/v5_t3_ablation.csv`, `results/v5_t4_conditions.csv` | A sampled check, not a guarantee. Fails on sudden turns and can cause loss of control |
| 5 | Energy-efficient navigation across environments | Partial | `src/drone_nav/energy.py`, `results/v5_t6_battery.csv`, `results/v5_t7_speed.csv` | Compared across methods, speeds and environments, but energy is modeled and not calibrated against hardware |
| 6 | Comparative evaluation against baselines | Verified in simulation | `docs/v5_plan.md`, `docs/v5_tables.md`, `results/v5_statistics.json` | The four planners cannot be separated |
| 7 | Source, technical documentation, results, report | Verified | `src/`, `HANDOFF.md`, `docs/`, `results/`, `CAPSTONE_REPORT.md` | |
| 8 | Research paper suitable for publication | Partial | `docs/research_paper.md` (live copy linked in `HANDOFF.md`) | Complete manuscript with real results and references. Not peer reviewed; needs author names, a venue's format and the supervisor's review |
| + | Usable deployed application | Verified on this Mac | `launch_app.command`, `src/drone_nav/operator_app.py`, `docs/application_guide.md`, `docs/clean_start.md` | Runs locally on one computer; not hosted online |

## Future work, outside this project's claims

Real deployment is a separate milestone: a detector trained on real images, real state estimation, a safety check with the vehicle's true limits, calibrated energy data, timing on the onboard computer, hardware-in-the-loop tests, and then supervised flights that comply with India's Drone Rules.
