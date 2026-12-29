# Drone navigation capstone

A simulated quadrotor that flies inspection routes among moving obstacles. It senses with noisy LiDAR and a camera, predicts how objects will move, avoids them, and can use any of seven navigation methods: A*, RRT, RRT*, an artificial potential field (APF), DQN, PPO, and RRT* guided by the PPO policy.

Everything is simulation (MuJoCo, on Apple silicon macOS). Nothing here shows that the system is ready for a real drone.

## Start the application

Double-click `launch_app.command`, or run:

```bash
./launch_app.command
```

The first start sets up Python and needs the internet. See `docs/application_guide.md`.

## Main results

Missions completed with no contact, on courses and a map not used in development (29 December 2026):

| Method | Arena (100) | Neighbourhood (100) | Busy (50) | All (250) |
|---|---:|---:|---:|---:|
| RRT* | 100 | 100 | 50 | 250 |
| PPO-guided RRT* | 100 | 100 | 50 | 250 |
| RRT | 98 | 100 | 50 | 248 |
| A* | 99 | 100 | 48 | 247 |
| PPO | 84 | 70 | 32 | 186 |
| APF | 76 | 63 | 28 | 167 |
| DQN | 53 | 35 | 20 | 108 |

The top four cannot be ranked. On the busy missions, A* fell from 48 to 38 of 50 without movement prediction and to 30 without the safety check. PPO guidance made routes slightly shorter at about twice the planning time, with no measurable safety gain.

## Where things are

| | |
|---|---|
| `CAPSTONE_REPORT.md` | report |
| `docs/v5_results.md`, `docs/v5_tables.md` | findings, failures and all tables |
| `docs/v5_plan.md` | test plan, fixed before the test |
| `docs/faculty_requirements.md` | requirement checklist with evidence |
| `docs/v5_training.md` | how the policies were trained |
| `docs/viva_questions.md` | likely questions |
| `results/` | raw results of every flight, statistics, figures, final video |
| `HANDOFF.md` | commands and things to know |
| `docs/rounds_1_to_4_report.md` | earlier rounds |

The original Windows project could not be recovered, and the AirSim study's files were not available. No number here comes from either. Map data © OpenStreetMap contributors, Open Database License.
