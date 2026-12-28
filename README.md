# Drone Navigation Project

Fresh reconstruction of a 3D UAV navigation capstone for Apple Silicon macOS. The missing Windows code, model weights, and experimental records cannot be recovered, so all results will be newly generated and clearly labeled.

## Simulator decision

MuJoCo is the initial backend: native macOS ARM Python wheels are available, with 3D physics, collision, camera rendering, and ray casting. AirSim's current Apple Silicon support is limited to source builds of SimLibs and a headless runtime; Unreal and rendered Blocks integration are not validated for Mac. Webots is a supported cross-platform alternative, but MuJoCo gives this project a compact, scriptable local path for physics and benchmark automation. The native runtime and RGB offscreen rendering are verified on this host.

## Methods

A*, RRT, RRT*, DQN, PPO, and PPO-guided RRT*, all flown in one shared loop. DQN and PPO are compact NumPy implementations, so no PyTorch is needed. The hybrid queries a trained PPO policy during its search.

## Current evidence

Runs reaching the goal with no contact, out of 60 matched cases (28 December 2026):

| Method | Clean reaches |
|---|---:|
| A*, replanned | 60 |
| RRT, replanned | 54 |
| RRT*, replanned | 60 |
| DQN | 60 |
| PPO | 60 |
| PPO-guided RRT*, replanned | 58 |

That is one simulated arena with one goal. On 100 harder courses with varied starts, goals and obstacles, clean reaches out of 100 were:

| Method | Clean reaches |
|---|---:|
| A*, replanned | 87 |
| RRT, replanned | 89 |
| RRT*, replanned | 85 |
| DQN, trained on varied courses | 10 |
| PPO, trained on varied courses | 50 |
| PPO-guided RRT*, replanned | 90 |

Most planner failures came from the avoidance layer stopping the vehicle in narrow gaps. With that corrected, the planners reached 97 to 100 of 100 on a further set of unused courses, and PPO 79.

The planners are too close to rank. PPO guidance helped RRT* only at a very small iteration budget, not in flight. None of this is a safety guarantee or evidence of flight readiness.

- `docs/v4_results.md`: why flights stalled, and the fix
- `docs/v3_results.md`: varied courses and the PPO guidance test
- `docs/v2_results.md`: original arena, including failures
- `CAPSTONE_REPORT_DRAFT.md`: report
- `HANDOFF.md`: commands and next steps
- `PROJECT_STATUS.md`: status
- `docs/pilot_results.md`: first round, superseded in part
