# Final-round results

29 December 2026. New results of this macOS reconstruction in MuJoCo, from the code, models and plan at Git tag `v5-plan`. They are not results of the original Windows project or of the AirSim study.

3,850 flights were scored (T1 to T8), 140 were repeated for timing (T10) and 80 were flown again to score the tracker (T9). No flight was dropped. All 140 repeated flights matched the first run exactly. Full tables: `docs/v5_tables.md`. Failure list: `failures` in `results/v5_statistics.json`.

## Answers to the planned questions

**1. Predicting movement reduced contact.** On the busy missions A* completed 48 of 50 without contact with prediction and 38 of 50 without it: 20 points more, 95% interval 6 to 34, paired p = 0.013.

**2. The prediction beats "it stays where it is" outdoors, not everywhere.** One second ahead, over all tracked objects in view, the error was 0.56 m against 0.74 m in the neighbourhood and 0.85 m against 1.03 m in the busy one. In the arena there was no difference (0.62 m each), and two seconds ahead the prediction was worse there (1.33 m against 1.06 m). Arena objects turn often, which a constant-velocity model cannot foresee.

**3. The four route planners were far ahead of the rest, and cannot be separated from each other.** Clean flights out of 250: RRT* 250, PPO-guided RRT* 250, RRT 248, A* 247, PPO 186, APF 167, DQN 108. RRT* against PPO, APF and DQN: p < 0.001 after Holm correction. Against RRT and A*: p = 1.0 and 0.75. Equal counts do not prove equal methods; 250 of 250 is still compatible with a true rate of 98.5%.

**4. The selection rule picks RRT, at an energy cost.** All four planners are within 3 points of the top. RRT plans fastest (5.8 ms on average, 95th percentile 46 ms, alone on the computer). Its routes are the longest, though: on missions both completed cleanly it used 1.03 kJ more than A* per mission (95% interval 0.94 to 1.13), about 29% more on the same missions. If energy matters more than computing time, A* is the better choice of the four. Its slowest search took 3.5 s, longer than the 1 s between searches.

**5. PPO guidance gives shorter routes, not safer ones.** At equal iterations the hybrid had 250 clean flights, random guidance 249 and plain RRT* 250. Its paths were 0.87 m shorter than with random guidance (0.56 to 1.18) and 1.43 m shorter than plain RRT* (1.08 to 1.78), saving 0.11 kJ and 0.15 kJ. It needed 2.2 times the planning time of RRT* (172 ms against 77 ms). It was not tested at equal computing time, so this is not evidence that it is the better planner.

## Other findings

* **Safety check:** without it, 30 of 50 busy missions were clean instead of 48 (36 points, 22 to 50).
* **Sensors:** LiDAR alone did as well as LiDAR and camera (48 of 50 each). The camera kept 9 to 13 points more objects tracked between 6 and 10 m, but also added false tracks, and no benefit in flight was measured. The camera alone was poor: 28 of 50.
* **Battery:** with a 3.3 kJ battery the energy logic completed 32 of 50 and landed 16 early; in 2 the battery still ran out in the air. Without the logic 47 of 50 ran out.
* **Speed:** flying at 2.2 instead of 1.15 m/s cut modeled energy by about 42 to 44%, with 50 and 48 of 50 clean. At 3.0 m/s the busy missions dropped to 43 of 50, with 7 ground crashes. The model leaves out aerodynamic effects that matter more at speed.
* **Wind and poor sensors:** the planners kept 49 or 50 of 50 clean; energy rose 6 to 10%.
* **Vehicle model:** the simplified vehicle never crashed. All ground crashes happened with the quadrotor, so results from the simplified model alone would hide them.

## Why flights failed

Six planner failures were replayed with `scripts/trace_failures.py`; every replay matched its saved row.

* **Sudden turns.** A* missions 5 and 14 (busy) and RRT* mission 23 (poor sensors): the object was tracked to within about 0.25 m but accelerated towards the drone. Contact came 0.5 to 1.3 s after it began closing in, and the safety check ran out of safe options only about 0.2 s before contact.
* **Loss of control.** RRT arena courses 520 and 555, and the end of A* mission 14: after an emergency command the quadrotor lost height and did not recover. In all methods 21 of the 27 ground crashes of T1 had no contact before them. The safety check assumes the vehicle can follow its commands more closely than the quadrotor can.
* **Stuck.** A* on arena course 584 stopped about 0.3 m from a pillar and ran out of time.
* **PPO, DQN and APF** mostly ran out of time (61, 115 and 79 of 250). They see a few metres around them and have no memory, so buildings can trap them. DQN also crashed 27 times.

## Limits

* Simulation only. Magenta spheres stand in for moving objects, and the map is known in advance.
* Planning time is not charged to the flight: routes appear at once, even when a search took longer than a second.
* Energy is modeled, not measured.
* One policy per algorithm was tested, trained with different budgets.
* Time, path and energy averages cover clean flights only. Compare them through the paired values, not the plain averages.
* The arena test courses come from the same generator as the training courses.
* Fifty busy missions leave wide intervals.

## Record of what went wrong during the test

The prediction script (T9) finished its measurements but stopped while writing its settings file, because of a number format. The file writing was fixed and the script run again; the measurements were identical byte for byte. Nothing in the navigation code, models or missions changed.
