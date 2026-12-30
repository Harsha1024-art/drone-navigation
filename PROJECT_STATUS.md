# Project status

Updated 30 December 2026. All results are from this macOS reconstruction in simulation.

| Area | State | Evidence |
|---|---|---|
| Navigation system on the quadrotor, without simulator labels | Working | `docs/v5_results.md` |
| Seven methods, compared on 250 unseen missions | Done | `docs/v5_tables.md` |
| Prediction, sensor and safety-check ablation | Done | `results/v5_t3_ablation.csv` |
| Prediction error against a baseline | Done | `results/v5_t9_prediction.csv` |
| Energy, battery logic, speed | Done; modeled, not calibrated | `results/v5_t6_battery.csv`, `results/v5_t7_speed.csv` |
| Application | Working on this Mac; clean start tested | `docs/clean_start.md` |
| Report, slides, video, viva questions | Done | `HANDOFF.md` |
| Research paper | Draft, on hold, kept outside this repository | |
| Repository | README, licences and clean-copy test done | `README.md`, `LICENSE`, `data/LICENSE.md` |
| Tests | 36 pass in a logged-in macOS session; 29 of them also run without graphics | `tests/`, `HANDOFF.md` |

## Unresolved

- The four planners cannot be ranked.
- No safety benefit was shown for PPO guidance or for adding the camera to the LiDAR.
- The safety check fails on sudden turns, and its emergency commands can make the quadrotor lose control.
- With the battery logic on, 2 of 50 low-battery flights still ran out in the air.
- Planning time is not charged to the flight; A* sometimes needs more than its one second.
- Moving obstacles are coloured spheres and the map is known in advance.

Earlier rounds: `CHANGELOG.md` and `docs/rounds_1_to_4_report.md`.
