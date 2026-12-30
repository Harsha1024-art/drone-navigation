# Changelog

## 30 December 2026

### Fixed
- Pressing Stop in the application could, rarely, end the flight in an error: landing began before a landing spot was chosen. The flight is now only changed from its own thread. The evaluated flight code and all results are unchanged.
- Tests that do not need pictures no longer create a renderer, so they run without a macOS desktop session. Before, 9 of 29 tests failed there.
- The application's tests no longer write to the user's flight log, and they report the application's own error at once instead of waiting two minutes.
- `pyproject.toml` lists Pillow, which the code always needed.

### Added
- `tests/test_graphics.py`: seven labelled camera and rendering tests, with a strict mode.
- Exact repeats of three saved final-round flights, a check of camera range and direction, a check that the application shows real pictures, and tests of its error report and Stop button.
- README for new readers, MIT licence for the code and a separate note on the OpenStreetMap data.

### Changed
- The paper draft is no longer part of the repository.

## Final round, 29 December 2026

### Added
- One flight loop for seven methods and both vehicle models, using only simulated sensor data: LiDAR and camera fusion, movement prediction, a sampled safety check, wind and degraded sensors.
- A neighbourhood environment from OpenStreetMap, with separate development and test maps, and an artificial potential field baseline.
- An energy model with battery-aware speed and early landing.
- PPO and DQN trained on sensor-based inputs, two seeds each.
- An operator application in the browser, its launch script, tests and guide.
- Plain flight footage: `results/drone_flights.mp4` and, with one flight per method, `results/drone_flights_by_method.mp4`.
- A test plan committed before the test, 3,850 scored flights, statistics, figures, failure traces, report, paper, slides and final video.

### Found
- RRT* and the hybrid completed 250 of 250 missions cleanly, RRT 248, A* 247, PPO 186, APF 167 and DQN 108.
- Prediction and the safety check each prevent contact. The camera and PPO guidance showed no measurable safety benefit.
- All ground crashes happened with the quadrotor, some after emergency commands.

### Fixed
- The prediction script failed while writing its settings file. It was corrected and run again with identical measurements.

### Changed
- The earlier report and handoff moved to `docs/rounds_1_to_4_report.md` and `docs/rounds_1_to_4_reproduce.md`.

## Fourth round, 28 December 2026

### Found
- Most planner timeouts on varied courses came from the avoidance layer stopping the vehicle in gaps under about 1.6 m, not from the planners.

### Added
- `static_avoid_radius`, `avoid_mode` and `hold_gate` options; defaults are unchanged. A static radius of 0.5 m raised planners from 92.3% to 98.3% clean on 100 unused courses, with no change in contact runs.
- Stall diagnosis, stop-point measurement, a plan fixed before the confirmation run, and a regression test for the gap failure.

## Third round, 28 December 2026

### Added
- Generated courses with varied starts, goals, pillars and obstacle counts, and a test plan fixed before the benchmark.
- Training on varied courses, including parallel PPO training with a curriculum.
- Guidance study with random and hand-written controls, six-method flights, statistics and figures.

### Found
- PPO guidance finds more routes than every control at 100 iterations, but not than no guidance at 200 or 400. It shows no benefit in flight and loses at matched computing time.
- Second-round DQN and PPO score 0/100 on new courses; retrained versions score 10 and 50.
- Replanning adds no measurable benefit on these courses once the wide margin is used.
- The first varied-course design was too easy and the first varied-course PPO too weak; both are kept on record.

## Second round, 28 December 2026

### Fixed
- PPO's policy gradient had a reversed sign and trained away from rewarded actions. First-round PPO checkpoints and hybrid runs used the faulty update.

### Added
- Periodic replanning with a switch-only-if-better rule and a configurable planning margin.
- Training in the benchmark flight loop, with separate training, validation and benchmark seeds, curves and checkpoint provenance.
- ID-free camera and LiDAR sensing, plus a correctly aimed onboard camera. The original `front_camera` faces backwards and is unchanged.
- Optional quadrotor model with tilt, rotor limits, motor lag and drag.
- Contact attribution (static or moving), parallel experiment runner, paired statistics, figures and tests.

### Changed
- Planners and LiDAR are vectorized. All 90 first-round benchmark rows still reproduce exactly.
- `drone_nav.pilot` writes to `results/pilot_demo.json` by default, so it no longer overwrites pilot evidence.

### Found
- PPO guidance shows no measurable benefit over random guidance at equal budget.
- Switching to every replanned route made RRT much worse; the result is kept in `results/replanning_dev.csv`.
- Two of the three first-round check-off runs were the same trajectory.

## First round
- Created the native macOS MuJoCo 3D simulator and project-local Python environment.
- Added two seeded moving aerial obstacles, simulated LiDAR, RGB rendering, goal control, and a fresh pre-command scan toggle.
- Added shared 3D A*, RRT, RRT*, NumPy DQN/PPO, and PPO-guided RRT* that consumes learned policy probabilities.
- Ran and saved paired check-toggle, classical route, RL training/evaluation, hybrid route, and ten-seed six-method pilot data, including failures.
- Added two distinct moving-obstacle trajectory families and ran a 90-run six-method comparison across three families.
- Added an evidence-limited eight-slide defense deck and a draft capstone report; both disclose remaining limitations.
