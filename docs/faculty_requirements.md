# Faculty requirements and evidence

Status on 29 December 2026, **before** the final round. Updated again when that round ends.

| # | Requirement | Status | Evidence | What is missing |
|---|---|---|---|---|
| 1 | Simulation-based navigation system | Partial | `src/drone_nav/`, `results/v4_avoidance_test.csv` | Realistic environment; final test on the quadrotor model |
| 2 | Obstacle prediction and movement estimation | Partial | `src/drone_nav/camera.py` (Kalman tracks), `results/v2_perception.csv` | Prediction error against a baseline; use without simulator labels outside the original arena |
| 3 | Reinforcement learning navigation | Verified in simulation | `models/*.npz` and `.json`, `results/training/`, `results/v3_methods.csv`, `results/v4_avoidance_test.csv` | Results outside the training arena |
| 4 | Safety-constrained avoidance and adaptive paths | Partial | `docs/v2_results.md`, `docs/v4_results.md` | Avoidance without simulator labels; quadrotor test |
| 5 | Energy-efficient navigation across environments | Missing | None | Energy model, comparison, battery-aware behaviour |
| 6 | Comparison against baselines | Partial | `results/v3_methods.csv`, `results/v4_avoidance_test.csv` | APF, energy, matched test on realistic missions |
| 7 | Source, documentation, results, report | Partial | `README.md`, `HANDOFF.md`, `docs/`, `CAPSTONE_REPORT_DRAFT.md` | Final round |
| 8 | Research paper | Missing | None | Whole manuscript |
| + | Usable application | Missing | `scripts/show_flight.py` is a command-line viewer only | Operator application |
