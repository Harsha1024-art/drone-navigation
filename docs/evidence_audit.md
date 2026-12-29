# Evidence audit (29 December 2026)

Covers rounds one to four, tag `round4-baseline`. Backup: `backups/project_before_final_round_20261228.tar.gz` (checksum beside it, verified). Which code produced which file: `docs/result_provenance.md`.

## What came from sensors and what came from the simulator

| Input to the flight software | Main results, rounds 1-4 | ID-free path (`v2_perception.csv`, original arena only) |
|---|---|---|
| Vehicle position, velocity, attitude | **Simulator truth** | **Simulator truth** |
| Ranges to nearby surfaces | Simulated 72-ray LiDAR, noise-free | Same, with a dropout test |
| Which returns belong to a moving obstacle | **Simulator geometry ID** | Estimated: returns not explained by the static map |
| Moving obstacle position used by planners | **Simulator truth** (`obstacle_source='truth'`) | Estimated in the matching arms |
| Moving obstacle velocity | Estimated by an alpha-beta filter, from ID-labeled returns | Estimated by a constant-velocity Kalman filter |
| Camera | Not used | RGB image; needs each obstacle's paint hue and true radius |
| Pillars, walls, goal | Known map | Known map |
| Obstacle size | **Simulator truth** | Mean radius assumed |

So the headline scores (including courses 301-400) relied on privileged information. A Kalman-filtered LiDAR and camera path did exist, but it was tested only in the original arena with the point-force vehicle, gave no measured gain over LiDAR alone in flight, and its prediction error was never measured.

## Were courses 301-400 kept out of development?

**Yes, for the choice they were used to confirm.** The evidence is in the saved files:

- The stall diagnosis used courses up to 100, and the choice of fix used courses 3001-3060. No other result file contains a course from 301 to 400.
- PPO and DQN trained on seeds 10000-99999 and were selected on 2001-2030.
- `docs/v4_plan.md` was last changed at 15:54, before the test file was written at 16:01, on 28 December. The project was not in Git then, so file times are the only record of the order. That is weaker proof than a commit.

**They are used up now.** Their results have been read, replayed in the demo video (394 and 338) and discussed, so they cannot support any new claim. The final evaluation uses new seeds, a test plan committed to Git before the flights, and a neighbourhood not used in development.

## How failures were counted

- "Clean" means goal reached with zero contact steps. Timeouts, contacts and crashes were never counted as clean.
- **Gap:** contact counts omit ground crashes, because the flight ends at 0.22 m height before the contact is recorded. This hid one DQN crash in the fourth-round test (course 394) and 12 DQN crashes in the second-round quadrotor test from the contact columns. They were already counted as failures, so clean scores do not change. The new flight loop records a ground crash as its own outcome.
- `collision_steps` counts 0.01 s steps in contact. `contact_events` counts separate touches. One long touch is many steps but one event.

## Other limits of the earlier evidence

- Moving obstacles could pass through pillars and each other.
- The fourth-round fix was never flown on the quadrotor model.
- No energy, battery or artificial potential field (APF) results existed.

## Earlier AirSim study

Its code and logs are not in this project, and only a written summary is available. Its numbers cannot be checked here. They are not used in any table, chart or conclusion of this project.
