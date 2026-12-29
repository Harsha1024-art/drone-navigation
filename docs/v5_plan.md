# Final-round test plan

Written 29 December 2026 and committed to Git before any flight on the test missions. New reconstruction results, never results of the unavailable Windows project or of the earlier AirSim study.

## What is new in this round

One flight loop (`src/drone_nav/flight.py`) for all methods and both vehicle models, in two environments. No simulator labels or true positions reach the navigation software: it gets noisy LiDAR ranges, noisy camera images, a drifting position estimate and the static map (`src/drone_nav/sensing.py`).

## Separation of development and test

| | Development | Test |
|---|---|---|
| Neighbourhood | Boxhagen map, missions 1-60 | Kollwitz map, missions 1-100 |
| Neighbourhood, busy | Boxhagen, 1-20 | Kollwitz, 1-50 |
| Arena | seeds 7001-7060, training 10000-99999 | seeds 501-600 |

Policies: PPO seed 82 and DQN seed 81, the better of two seeds each by validation reach (`models/selected_v5.json`). Settings were chosen on development missions only: tracker noise values, APF gain and reach, battery rules, policy checkpoints. The test missions were generated and saved before the plan, but none has been flown or looked at. The arena uses the course generator of rounds 3 and 4 with new seeds, so it is new courses of a known kind; the Kollwitz map is a new place.

## Outcomes

Each flight ends in exactly one outcome: completed, completed with contact, timeout, ground crash, battery depleted, or landed early. **Only "completed" with zero contact counts as clean.** `contact_events` counts separate touches, `contact_steps` counts 0.01 s steps.

Time limit: 3 times the reference route at 1.15 m/s, plus 20 s. Both vehicles, all methods: the same missions, sensors, noise seeds, safety layer, speed and limits.

## Tests

| | Question | Flights |
|---|---|---|
| T1 | How do the seven methods compare? | 7 methods, quadrotor, Kollwitz 1-100 and arena 501-600 |
| T2 | And when obstacles are timed to cross the path? | 7 methods, quadrotor, busy 1-50 |
| T3 | Do prediction, the safety check and each sensor matter? | A*, busy 1-50: without prediction, without the safety check, LiDAR only, camera only, true positions |
| T4 | Wind and poor sensors | A*, RRT*, PPO, APF; Kollwitz 1-50; gusts to 1.5 N; 3x sensor error with 25% LiDAR dropout |
| T5 | Simplified vehicle, reported separately | 7 methods, point force, Kollwitz 1-50 and arena 501-550 |
| T6 | Battery logic | A*, Kollwitz 1-50, 3.3 kJ battery, logic on and off |
| T7 | Energy and speed | A*, 0.8, 1.6, 2.2 and 3.0 m/s; Kollwitz 1-50 and busy 1-50 |
| T8 | Does PPO guidance beat random guidance at equal iterations? | PPO-guided RRT* with random directions, T1 and T2 missions |
| T10 | Computing time | 7 methods, arena 501-510 and busy 1-10, one flight at a time |
| T9 | Prediction error | arena 501-540, Kollwitz 1-20, busy 1-20, scored against true positions |

## Main comparisons

1. **Prediction (T2 and T3).** Clean completion with prediction minus without, same missions. Supported if the 95% bootstrap interval over missions excludes zero.
2. **Prediction error (T9).** 1 s position error of the Kalman prediction minus "the object stays where it is", for tracked objects in line of sight, with whole missions resampled. Reported per environment.
3. **Methods (T1 and T2).** Clean completion with 95% Wilson intervals, and paired exact McNemar tests against the method with the most clean flights over T1 and T2 together, Holm-corrected over the six comparisons. No method is called best unless its paired difference from each other method excludes zero.
4. **Selection rule.** Take the methods whose clean completion over T1 and T2 is within 3 points of the highest. Among them choose the lowest mean planning time in T10, provided its 95th percentile stays under the 1 s replanning period.
5. **PPO guidance (T8).** Paired difference in clean completion, energy and path length against random guidance and against plain RRT*.

Everything else is descriptive. Secondary p values are not corrected. All failures are listed.

The computer flies eight missions at once, so only T10 is used for computing time.

If the test reveals a bug that makes results wrong, the bug and the discarded files are reported, and the fix is tested on development missions before a rerun.
