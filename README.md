# Drone navigation among moving obstacles

A simulated quadrotor that flies inspection routes between real building outlines while objects cross its path. It works only from noisy LiDAR, a camera and a drifting position estimate, predicts where each moving object is going, and checks every command before flying it.

![The drone avoiding moving objects between buildings](docs/images/flight.gif)

*RRT\* on a busy test mission, in real time. Pink: moving objects. Green: goals. Map data © OpenStreetMap contributors.*

## What is in it

- **Sensing and prediction:** a 936-ray LiDAR scan and a 320 × 240 camera, joined by one Kalman filter per moving object.
- **Seven navigation methods behind one interface:** A\*, RRT, RRT\*, an artificial potential field (APF), DQN, PPO, and a hybrid in which the PPO policy guides the RRT\* search. DQN and PPO are written and trained from scratch in NumPy.
- **A safety check:** 55 candidate velocities are simulated ahead at every decision, 20 times a second, and the safe one closest to the request is flown.
- **An energy model:** the drone flies faster or lands early when the battery cannot cover the route.
- **A browser console:** launch missions, watch the camera and map live, and see failures reported as failures.
- **A test designed before it was run:** 3,850 scored flights, with the plan, code, models and missions committed first (tag `v5-plan`).

## Results

A flight counts only if it reaches every goal with **zero contact**. All methods flew the same 250 missions, on a map and courses not used in development.

| Method | Arena (100) | Neighbourhood (100) | Busy (50) | All (250) |
|---|---:|---:|---:|---:|
| RRT* | 100 | 100 | 50 | **250** |
| PPO-guided RRT* | 100 | 100 | 50 | **250** |
| RRT | 98 | 100 | 50 | **248** |
| A* | 99 | 100 | 48 | **247** |
| PPO | 84 | 70 | 32 | 186 |
| APF | 76 | 63 | 28 | 167 |
| DQN | 53 | 35 | 20 | 108 |

![Clean flights without each part](results/figures/v5_ablation.png)

- **Prediction and the safety check matter.** On the busy missions A\* fell from 48 to 38 of 50 without prediction, and to 30 without the safety check.
- **The top four cannot be ranked.** Their differences are within noise.
- **The hybrid was not safer than plain RRT\*.** Its routes were 1.4 m shorter on average, but planning took 2.2 times as long.
- **The camera added no measurable benefit** over LiDAR alone.

## Run it

You need a Mac with Apple silicon, Python 3.12 (`brew install python@3.12`) and an internet connection for the first start. It has only been tested on macOS. In the project folder:

```bash
./launch_app.command
```

The first start sets up everything, then the console opens in your browser. Choose a method and an environment and press **Launch**. More in the [application guide](docs/application_guide.md).

To run the tests afterwards:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover tests
```

There are 36, and they take about a minute. They fly several complete missions and check that saved benchmark flights repeat exactly. Seven need a logged-in macOS desktop, because they draw camera pictures. Without one, those seven are reported as not checked.

## How it works

```mermaid
flowchart LR
    S[LiDAR, camera, position estimate] --> T[Track and predict moving objects]
    T --> N[Navigation method]
    T --> C[Safety check]
    N --> C
    C --> Q[Quadrotor in MuJoCo]
    Q --> S
```

| File in `src/drone_nav` | What it does |
|---|---|
| `flight.py` | one complete flight: start reading here |
| `sensing.py` | LiDAR, camera, object tracking |
| `planning.py`, `apf.py` | the planners and the potential field |
| `numpy_rl.py` | DQN and PPO |
| `safety.py`, `energy.py` | safety check and energy model |
| `operator_app.py` | the browser console's server |

## Limitations

- Simulation only. Nothing here shows that the system is ready for a real drone.
- Moving objects are coloured spheres, and buildings are mapped in advance. A real camera would need a trained detector.
- The safety check can fail. Sudden turns towards the drone caused contact, and some emergency commands made the quadrotor lose control.
- Energy is modeled, not measured on hardware.
- The simulator does not charge planning time to the flight.

## Read more

- [Final report](CAPSTONE_REPORT.md)
- [Findings and failures](docs/v5_results.md), [all tables](docs/v5_tables.md) and [the test plan](docs/v5_plan.md)
- [Final video](results/final_video.mp4), 3 min 15 s
- [How the policies were trained](docs/v5_training.md)
- [Commands to reproduce every result](HANDOFF.md)

## Licence

The code is under the [MIT licence](LICENSE). The map data is not: it comes from OpenStreetMap under the Open Database License, see [data/LICENSE.md](data/LICENSE.md). Physics by [MuJoCo](https://mujoco.org) (Apache 2.0), installed as a dependency along with NumPy, Matplotlib, Pillow and Gymnasium.
