# Project status

Updated 28 December 2026. All results are from this macOS reconstruction.

| Area | State | Evidence |
|---|---|---|
| Simulator and shared flight loop | Working; reproduces all 90 pilot rows | `tests/test_regression.py` |
| A*, RRT, RRT*, PPO-guided RRT* | Working | `docs/v2_results.md` |
| Periodic replanning | Done: 54-60 clean of 60 per planner, from 38-49 | `results/replanning_test_*.csv` |
| DQN and PPO | Retrained: 60/60 each on the benchmark; weaker on the quadrotor | `results/v2_policies.csv`, `results/training/` |
| Varied-course benchmark | Done: replanned planners 85-90 clean of 100, PPO 50, DQN 10 | `docs/v3_results.md`, `results/v3_methods.csv` |
| Stalled flights | Explained and fixed on unused courses: planners 92.3% to 98.3% clean, contact runs unchanged | `docs/v4_results.md` |
| Value of PPO guidance | Helps only at 100 iterations; no benefit in flight; loses at matched computing time | `results/v3_guidance_test.csv`, `results/v3_guided.csv` |
| Camera localization without IDs | Done in simulation; color, size and calibration assumed | `results/camera_localization.csv`, `docs/perception.md` |
| Vehicle fidelity | Optional quadrotor model added; point force stays the default | `docs/vehicle_model.md` |
| Report | Updated | `CAPSTONE_REPORT_DRAFT.md` |
| Defense deck | [Updated replacement](https://claude.ai/artifact/RY36kDQ1C33wyLNiBZKPYf) is the version Sai chose to keep | `HANDOFF.md` |

## Unresolved

- The planners cannot be ranked on either benchmark.
- The hybrid has no practical advantage over plain RRT* so far.
- The avoidance fix relies on simulator IDs and is untested on the quadrotor.
- DQN and PPO transfer poorly to new courses.
- Contacts still occur in some settings with the safety layer on.
- Planning delay, wind, state-estimation error and real images are not modeled.

First-round milestones are recorded in `CHANGELOG.md` and `docs/pilot_results.md`.
