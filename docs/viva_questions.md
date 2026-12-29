# Likely viva questions

Numbers are in `docs/v5_tables.md` and `docs/v5_results.md`. Check them there before the defence.

**What is the project in one sentence?**
A simulated quadrotor that flies inspection routes through a real neighbourhood's geometry, tracks moving obstacles with noisy LiDAR and a camera, predicts where they will be, and avoids them, with seven interchangeable navigation methods compared on the same missions.

**Is it a real drone or real footage?**
No. Everything is MuJoCo simulation. Building footprints, streets and tree positions come from OpenStreetMap; facades, cars and the moving obstacles are invented.

**What does the drone know, and what does only the simulator know?**
It knows noisy LiDAR ranges, noisy camera images, a drifting estimate of its own position, and a map of buildings and trees. True obstacle positions are used only for scoring. One test, "true positions", gives them to the drone on purpose to see what perfect sensing would add.

**How are moving obstacles detected and predicted?**
LiDAR returns that do not match the map are grouped into clusters. The camera finds coloured blobs and estimates range from their size. A Kalman filter with a constant-velocity model joins both and predicts the next two seconds. The camera's colour rule would not work on real objects; a real system needs a trained detector.

**Why compare with "it stays where it is"?**
A prediction is useful only if it beats the simplest guess. Outdoors it does: 0.56 m against 0.74 m one second ahead. In the arena, where objects turn often, it does not (0.62 m each), and at two seconds it is worse.

**What did reinforcement learning do here?**
DQN and PPO each learned to choose a direction ten times a second from 33 sensor-based numbers. They are complete navigators on their own, and PPO also guides the hybrid's search.

**Why would a planner beat a trained policy?**
The planner has the whole map and searches for a route every second. The policy sees 5 m around it, has no memory, and can fly only in six directions, so it can get stuck behind long buildings.

**Is the hybrid your best method?**
No, and the project does not claim it. It completed 250 of 250 missions cleanly, but so did plain RRT*. Its paths were about 1.4 m shorter than RRT* and 0.9 m shorter than with random guidance, at 2.2 times the planning time. The selection rule fixed before the test picks RRT, the fastest planner within 3 points of the top.

**What does the safety check do?**
Before each command it simulates the next two seconds for a set of candidate velocities and picks the one closest to the request that keeps clear of mapped surfaces and predicted obstacles. It is a sampled check with limited acceleration, not a mathematical guarantee.

**What counts as success?**
Every goal reached with zero contact. Reaching the goal after touching something is a failure, and so are timeouts, ground crashes, an empty battery and early landings.

**How is energy measured?**
It is not measured. It is estimated from rotor thrust with momentum theory, with an assumed figure of merit and pack size. It allows comparisons inside the simulation, not predictions of real flight time.

**Why did you hold back a test map?**
Settings were tuned on one neighbourhood. A second neighbourhood, never flown before the final test, shows whether the system works somewhere new. The plan was committed to Git before the test.

**Why these statistics?**
All methods fly the same missions, so differences are paired: exact McNemar tests with Holm correction for methods, bootstrap intervals over missions for differences, Wilson intervals for rates.

**What is the relation to the AirSim project?**
None of its numbers are used here. Its files were not available, so its results could not be checked, and results from different simulators should not share a table.

**What would a real flight need?**
A detector trained on real images, real state estimation and wind handling, a flight controller, timing on the onboard computer, hardware-in-the-loop tests, then supervised low-altitude flights with a safety pilot, a kill switch, and compliance with India's Drone Rules (DGCA).

**Does the camera help?**
It kept 9 to 13 points more objects tracked between 6 and 10 m. In flight, LiDAR alone did just as well: 48 of 50 each. So the project claims better tracking at distance, not better safety.

**Your planners got 250 of 250. Is that 100% safe?**
No. It is 250 simulated missions, and that count still allows a true failure rate of about 1.5%. The same RRT* planner touched an object once when the sensors were made worse.

**What goes wrong in the failed flights?**
Objects that suddenly turn towards the drone, emergency commands the quadrotor cannot follow, and for the learned policies, getting trapped behind buildings. `docs/v5_results.md` lists the traced cases.

**Is the PPO and DQN comparison fair?**
Not as a ranking of algorithms. PPO trained for 2.4 million decisions and DQN for 1.6 million, with two seeds each. It shows how these two trained policies performed.

**What would you improve first?**
The safety check. It should model the quadrotor's real acceleration and tilt limits, because every ground crash happened with the quadrotor and none with the simplified vehicle.
