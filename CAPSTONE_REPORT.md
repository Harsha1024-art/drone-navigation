# Navigation of a simulated UAV among moving obstacles

Capstone project report, final round, 29 December 2026. All results come from this macOS reconstruction in MuJoCo.

## Summary

The project delivers a working application in which a simulated quadrotor flies inspection routes, tracks moving obstacles with noisy LiDAR and a camera, predicts their movement and avoids them, using any of seven navigation methods.

On 250 unseen missions the four route planners completed 247 to 250 without touching anything. PPO completed 186, the potential field 167 and DQN 108. On the hardest 50 missions, removing movement prediction cut clean flights from 48 to 38, and removing the safety check cut them to 30. The PPO-guided planner found slightly shorter routes than RRT* but took twice as long to plan and was not measurably safer.

This is simulation. It does not show that the system is ready for a real drone.

## 1. Problem and scope

A small drone has to fly an inspection route between buildings, reach each viewpoint, and avoid things that move. This project builds that system in simulation, compares seven navigation methods on identical missions, and packages the result as an application an operator can run.

The original Windows project, its models and its records could not be recovered, so everything here was rebuilt and measured again on macOS. Rounds one to four are reported in `docs/rounds_1_to_4_report.md`. This report covers the final round, which replaces privileged simulator inputs with simulated sensors, adds a second environment, energy, prediction accuracy and a potential-field baseline, and tests everything on the quadrotor model.

## 2. Related work

A* [1], RRT [2] and RRT* [3] are the standard graph and sampling planners. Potential fields [4], velocity obstacles [5] and the dynamic window approach [6] react to nearby obstacles directly; the safety check used here belongs to that last family. DQN [7, 8] and PPO [9] are the reinforcement learning algorithms used.

Learned guidance for sampling planners has been studied with a learned sampling distribution (Neural RRT* [10]) and with a learned local planner and reachability estimate (RL-RRT [11]). The hybrid here differs in using a navigation policy to propose tree extensions. On real drones, Loquercio et al. [12] flew learned policies trained only in simulation at high speed, and Wang et al. [13] tracked and avoided moving obstacles with onboard vision. Rodrigues et al. [14] published measured power data for a delivery drone, the kind of data the energy model here would need for calibration.

## 3. System

One loop serves every method and both vehicle models (`src/drone_nav/flight.py`). Physics runs at 100 Hz, sensing and decisions at 20 Hz, the camera at 10 Hz and route planning at 1 Hz.

### 3.1 Environments

| | Arena | Neighbourhood | Neighbourhood, busy |
|---|---|---|---|
| Source | generated courses | OpenStreetMap footprints, heights, streets and trees | same map |
| Test missions | 100 | 100 | 50 |
| Route length, median (range) | 8.1 m (6.1-11.3) | 49 m (32-87) | 49 m (32-87) |
| Goals | 1 | 2 | 2 |
| Fixed obstacles | 9-14 pillars | buildings and trees | buildings and trees |
| Moving obstacles | 4-7 | 4-6 | 8-11, timed to cross the route |

Missions were designed on one public Berlin neighbourhood (Boxhagen) and tested on another (Kollwitz). Flights stay between 2 and 9 m, below most roofs. The ground is flat; missing building heights and tree sizes are assumed. Facade textures, street markings and parked cars are decoration: they have no effect on physics or LiDAR, though the camera sees them.

![Test missions in the application](results/figures/v5_scene.png)

### 3.2 What the drone senses

| Signal | Simulated error |
|---|---|
| LiDAR: 936 rays, 12 m | 0.03 m noise, 2% missing returns |
| Camera: 320x240 at 10 Hz on a yaw gimbal | 2% pixel noise |
| Own position and velocity | slow drift of 0.10 m (0.05 m vertical); 0.05 m/s |
| Map | buildings, trees and pillars known in advance |

No simulator label reaches the navigation software. True positions are used only to run the physics and score flights.

### 3.3 Tracking and prediction

LiDAR returns more than 0.4 m from any mapped surface are grouped into clusters. The camera finds magenta blobs and estimates range from their apparent size; real obstacles would need a trained detector. Each object has one Kalman filter with a constant-velocity model. Both sensors correct the same filter, each weighted by its own uncertainty. Predicted positions go to the planners (now, 0.75 s and 1.5 s ahead) and to the safety check.

### 3.4 Navigation methods

| Method | Kind | Settings |
|---|---|---|
| APF | reactive baseline | attraction to the goal, repulsion within 1 m |
| A* | grid search | 1 m grid outdoors, 0.5 m in the arena, with shortcuts |
| RRT | sampling search | up to 2,500 iterations |
| RRT* | sampling search | 1,000 iterations with rewiring |
| DQN | learned | six directions, 33 sensor values |
| PPO | learned | same input and actions |
| PPO-guided RRT* | hybrid | 1,000 iterations; the PPO network proposes tree extensions |

Planners search again every second from the estimated position, around the map and the predicted obstacles. Training is described in `docs/v5_training.md`; it used neither the test map nor the test courses.

### 3.5 Safety check

Before each command, 55 candidate velocities are simulated 2 s ahead (1 s against fixed surfaces). The candidate closest to the request that keeps 0.22 m from surfaces and 0.40 m from predicted objects is flown. If none qualifies, the one with the most room is used. This is a sampled check, not a proof of safety. All methods share it.

### 3.6 Vehicle and energy

The quadrotor has a mass of 1 kg, four thrust-limited rotors with lag, a 30 degree tilt limit and linear drag. The simplified vehicle is pushed directly towards the commanded velocity.

Power is **modeled, not measured**: momentum theory for the rotors with an assumed figure of merit of 0.6 and 0.10 m rotors, plus climb power and 8 W for electronics. Hovering takes about 100 W. Forward-flight savings, voltage sag and temperature are left out. The assumed pack holds 41.5 kJ of usable energy.

Once a second the drone compares the energy left with the energy the remaining route needs. If it is short, it flies faster, because hovering dominates and a shorter flight costs less. If that is not enough, it lands early at a clear spot.

## 4. Test method

The plan (`docs/v5_plan.md`) was committed to Git, with the code, models and missions, before any test mission was flown (tag `v5-plan`). Settings came from development missions only.

**A flight counts as clean only if every goal is reached with zero contact.** Contact, timeout, ground crash, empty battery and early landing are all failures. Contact events are separate touches; contact steps are 0.01 s intervals.

All methods fly the same missions with the same sensors, limits and safety check. Rates have 95% Wilson intervals. Differences are paired by mission, with bootstrap intervals over missions and exact McNemar tests; the six comparisons between methods are Holm-corrected.

## 5. Results

3,850 flights were scored, and 140 repeated flights matched their first run exactly. Every number is in `docs/v5_tables.md`; the findings and failures are discussed further in `docs/v5_results.md`.

### 5.1 Comparison of methods

![Clean flights by method](results/figures/v5_methods.png)

| Method | Clean | 95% interval | Contact flights | Contact events | Timeouts | Ground crashes |
|---|---|---|---|---|---|---|
| APF | 167/250 | 61–72% | 4 | 4 | 79 | 1 |
| A* | 247/250 | 97–100% | 2 | 3 | 1 | 1 |
| RRT | 248/250 | 97–100% | 1 | 1 | 0 | 2 |
| RRT* | 250/250 | 98–100% | 0 | 0 | 0 | 0 |
| DQN | 108/250 | 37–49% | 6 | 6 | 115 | 27 |
| PPO | 186/250 | 69–79% | 4 | 5 | 61 | 2 |
| PPO-guided RRT* | 250/250 | 98–100% | 0 | 0 | 0 | 0 |

RRT* is ahead of PPO, the potential field and DQN (p < 0.001, Holm-corrected). It cannot be separated from A* (p = 0.75), RRT (p = 1.0) or the hybrid (same count). The learned policies and the potential field mostly ran out of time: they see only a few metres and have no memory, so buildings trap them.

The rule fixed before the test picks **RRT**, the fastest planner within 3 points of the top. It pays for this with longer routes: 1.03 kJ more than A* per mission on average, 29%. Where energy matters more than computing time, A* is preferable among the four.

### 5.2 Prediction, safety check and sensors

![Clean flights without each part](results/figures/v5_ablation.png)

| System | Clean | Contact flights | Contact events | Ground crashes | Full system minus this (points) | Paired p |
|---|---|---|---|---|---|---|
| full system | 48/50 | 2 | 3 | 1 | – | – |
| no prediction | 38/50 | 12 | 13 | 1 | 20 (6 to 34) | 0.0129 |
| no safety check | 30/50 | 20 | 26 | 2 | 36 (22 to 50) | 4.01e-05 |
| LiDAR only | 48/50 | 2 | 2 | 0 | 0 (-8 to 8) | 1 |
| camera only | 28/50 | 22 | 34 | 11 | 40 (24 to 56) | 3.59e-05 |
| true positions | 50/50 | 0 | 0 | 0 | -4 (-10 to 0) | 0.5 |

![Prediction error for moving objects](results/figures/v5_prediction.png)

Over all tracked objects, the one-second prediction error was 0.56 m against 0.74 m for "it stays put" in the neighbourhood, and 0.85 m against 1.03 m in the busy one. In the arena it was 0.62 m for both, and at two seconds the prediction was worse there.

Adding the camera kept 9 to 13 points more objects tracked at 6 to 10 m, but no benefit in flight was measured.

### 5.3 Reinforcement learning

![Validation during training](results/figures/v5_training.png)

PPO and DQN fly missions on their own, and PPO also guides the hybrid's search. At equal iterations the hybrid's paths were 0.87 m shorter than with random guidance and 1.43 m shorter than plain RRT*, at 2.2 times the planning time of RRT* and with no measurable change in clean flights. Equal computing time was not tested.

### 5.4 Energy

![Energy and clean flights by cruise speed](results/figures/v5_speed.png)

| Method | Arena | Neighbourhood | Neighbourhood, busy |
|---|---|---|---|
| APF | +0.13 kJ (+0.07 to +0.20), n=76 | +0.17 kJ (+0.10 to +0.25), n=63 | +0.15 kJ (+0.04 to +0.25), n=27 |
| RRT | +0.47 kJ (+0.40 to +0.54), n=97 | +1.20 kJ (+1.09 to +1.32), n=100 | +1.83 kJ (+1.63 to +2.04), n=48 |
| RRT* | +0.19 kJ (+0.15 to +0.23), n=99 | +0.60 kJ (+0.52 to +0.69), n=100 | +0.76 kJ (+0.63 to +0.89), n=48 |
| DQN | +1.20 kJ (+1.00 to +1.41), n=52 | +5.82 kJ (+5.00 to +6.63), n=35 | +5.54 kJ (+4.32 to +6.90), n=19 |
| PPO | +0.69 kJ (+0.57 to +0.82), n=83 | +2.50 kJ (+2.33 to +2.66), n=70 | +3.13 kJ (+2.54 to +3.89), n=31 |
| PPO-guided RRT* | +0.13 kJ (+0.09 to +0.17), n=99 | +0.44 kJ (+0.36 to +0.55), n=100 | +0.44 kJ (+0.35 to +0.54), n=48 |

Positive values mean more modeled energy than A* on missions both methods completed cleanly.

Flying at 2.2 instead of 1.15 m/s cut modeled energy by 42 to 44% with little change in clean flights. At 3.0 m/s, 43 of 50 busy flights were clean and 7 ended in a ground crash. With a 3.3 kJ battery:

| Battery logic | Clean | Landed early | Battery ran out in the air | Contact flights |
|---|---|---|---|---|
| On | 32/50 | 16 | 2 | 0 |
| Off | 3/50 | 0 | 47 | 1 |

### 5.5 Wind, poor sensors and vehicle model

| Method | Condition | Clean | Contact flights | Timeouts | Energy |
|---|---|---|---|---|---|
| APF | normal | 31/50 | 0 | 19 | 4.63 kJ |
| APF | wind | 31/50 | 0 | 19 | 5.24 kJ |
| APF | poor sensors | 32/50 | 0 | 18 | 5.27 kJ |
| A* | normal | 50/50 | 0 | 0 | 5.09 kJ |
| A* | wind | 50/50 | 0 | 0 | 5.50 kJ |
| A* | poor sensors | 50/50 | 0 | 0 | 5.50 kJ |
| RRT* | normal | 50/50 | 0 | 0 | 5.63 kJ |
| RRT* | wind | 50/50 | 0 | 0 | 5.96 kJ |
| RRT* | poor sensors | 49/50 | 1 | 0 | 6.20 kJ |
| PPO | normal | 36/50 | 0 | 14 | 6.96 kJ |
| PPO | wind | 36/50 | 2 | 12 | 8.37 kJ |
| PPO | poor sensors | 36/50 | 1 | 13 | 7.26 kJ |

On the same missions the simplified vehicle never crashed. All ground crashes happened with the quadrotor, so the simplified model alone would have hidden them.

### 5.6 Computing time

| Method | Route planning, mean | Route planning, 95th percentile | Route planning, longest | Sensing, tracking and safety check, typical step |
|---|---|---|---|---|
| APF | 0.0 ms | 0.0 ms | 0.0 ms | 4.4 ms |
| A* | 60.3 ms | 502.4 ms | 3483.5 ms | 4.3 ms |
| RRT | 5.8 ms | 46.3 ms | 381.4 ms | 4.3 ms |
| RRT* | 76.8 ms | 157.7 ms | 265.3 ms | 4.5 ms |
| DQN | 0.0 ms | 0.0 ms | 0.0 ms | 4.3 ms |
| PPO | 0.0 ms | 0.0 ms | 0.0 ms | 4.6 ms |
| PPO-guided RRT* | 171.6 ms | 301.3 ms | 504.3 ms | 4.6 ms |

The simulator does not charge planning time to the flight. The longest A* search exceeded the 1 s between searches, so A* would sometimes fly on an old route on real hardware.

## 6. Why flights failed

Six planner failures were replayed exactly and traced.

- **Sudden turns.** An object close to the drone accelerated towards it, and the safety check ran out of safe options only about 0.2 s before contact.
- **Loss of control.** After an emergency command the quadrotor lost height and did not recover. The check assumes the vehicle follows commands more closely than it can.
- **Stuck.** One A* flight stopped near a pillar until time ran out.

## 7. The application

`launch_app.command` starts a console in the browser (`docs/application_guide.md`). The operator picks a method, environment, mission, conditions and battery, and watches the flight with the onboard camera, tracked objects, planned route, battery and events. It runs the evaluated flight code live, and six missions flown there from a fresh copy gave the same results as the saved test rows (`docs/clean_start.md`). Contact, timeouts, crashes and early landings are shown as failures. The final test results are on their own page.

## 8. Limits

- Everything is simulated. Moving obstacles are coloured spheres, and the camera rule would not work on real objects.
- Fixed obstacles are known in advance, and the position error is a bounded drift rather than a full estimator.
- The safety check is sampled and can fail. It is not a guarantee.
- Planning time is not charged to the flight.
- Energy is modeled and not calibrated.
- One policy per algorithm was tested, with different training budgets.
- Fifty busy missions on one map leave wide intervals.

## 9. Before any real flight

Real deployment is a separate project. It would need a detector trained on real images, a real state estimator, a safety check built on the vehicle's true limits, calibrated energy data, timing on the onboard computer and hardware-in-the-loop tests. Supervised low-altitude flights with a safety pilot and a kill switch would follow, in line with India's Drone Rules, 2021 [16] and any later amendments, which must be checked at that time.

## 10. Conclusion

The system meets its simulated goals: it senses, predicts, avoids and completes inspection missions, and its parts can be shown to matter. The evidence supports route planning with prediction and a safety check. It does not support a claim that the PPO-guided hybrid is the best method.

## References

[1] P. E. Hart, N. J. Nilsson, B. Raphael, IEEE Trans. Systems Science and Cybernetics 4(2), 1968, doi:10.1109/TSSC.1968.300136.

[2] S. M. LaValle, Technical Report 98-11, Iowa State University, 1998.

[3] S. Karaman, E. Frazzoli, Int. J. Robotics Research 30(7), 2011, doi:10.1177/0278364911406761.

[4] O. Khatib, Int. J. Robotics Research 5(1), 1986, doi:10.1177/027836498600500106.

[5] P. Fiorini, Z. Shiller, Int. J. Robotics Research 17(7), 1998.

[6] D. Fox, W. Burgard, S. Thrun, IEEE Robotics and Automation Magazine 4(1), 1997, doi:10.1109/100.580977.

[7] V. Mnih et al., Nature 518, 2015, doi:10.1038/nature14236.

[8] H. van Hasselt, A. Guez, D. Silver, AAAI 2016, arXiv:1509.06461.

[9] J. Schulman et al., arXiv:1707.06347, 2017.

[10] J. Wang et al., Neural RRT*, IEEE Trans. Automation Science and Engineering 17(4), 2020.

[11] H.-T. L. Chiang et al., RL-RRT, IEEE Robotics and Automation Letters, 2019, arXiv:1907.04799.

[12] A. Loquercio et al., Science Robotics 6(59), 2021, doi:10.1126/scirobotics.abg5810.

[13] Y. Wang et al., IROS 2021, arXiv:2103.05870.

[14] T. A. Rodrigues et al., Scientific Data 8, 2021, doi:10.1038/s41597-021-00930-x.

[15] E. Todorov, T. Erez, Y. Tassa, MuJoCo, IROS 2012, doi:10.1109/IROS.2012.6386109.

[16] Press Information Bureau, Government of India, Drone Rules, 2021, release 1749154.

Map data © OpenStreetMap contributors, Open Database License.
