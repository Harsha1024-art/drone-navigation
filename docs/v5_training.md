# Training the final PPO and DQN policies

The policies choose one of six directions (forward, back, left, right, up, down in the world frame) ten times a second. They are small neural networks (33 inputs, two hidden layers of 128 units) written and trained in NumPy (`src/drone_nav/numpy_rl.py`).

| | |
|---|---|
| Input, 33 numbers | direction and distance to the goal, velocity, height above the floor and below the ceiling, 24 LiDAR ranges up to 5 m. No absolute position, no obstacle list, no simulator labels (`local_observation` in `flight.py`) |
| Training data | generated on the fly: arena courses with seeds 10000-99999 and random start and goal pairs on the Boxhagen development map, with 1-6 moving objects |
| Training simulator | `src/drone_nav/fast_env.py`: a point that follows the command with a 0.35 s lag, with ranges traced through the map. It is **not** MuJoCo, and has no safety layer |
| Reward | progress in metres, -0.02 a step, a penalty for being closer than 0.45 m, -6 for a crash, +10 for a goal |
| Budget | PPO 2.4 million decisions per run, DQN 1.6 million; two seeds per algorithm (81, 82), 8 workers, 10 to 22 minutes each. The budgets differ, so this is not an equal-data comparison of the two algorithms |
| PPO | clip objective, GAE (0.99, 0.95), 4,096 decisions per update, 6 epochs, batch 256, learning rate 3e-4 falling to 3e-5, entropy 0.01 |
| DQN | double DQN, replay 400,000, batch 256, 48 updates per 512 decisions, target copy every 1,500 updates, exploration 1.0 to 0.05 over the first 30% |
| Validation | arena 7031-7060 and Boxhagen missions 31-60, 16 times per run, without the safety layer. The best check is kept |
| Test | arena 501-600 and the whole Kollwitz map. Never loaded in training or validation |

The hybrid planner uses the same PPO network: at every tree extension it runs the policy at the tree node with ranges traced from that node, and biases the sample towards the policy's direction.

## Reproduce

```bash
for s in 81 82; do PYTHONPATH=src .venv/bin/python scripts/train_v5.py --algorithm ppo --seed $s; PYTHONPATH=src .venv/bin/python scripts/train_v5.py --algorithm dqn --seed $s --decisions 1600000; done
```

```bash
.venv/bin/python scripts/select_v5.py
```

Learning curves are in `results/training/*_v5_seed_*.csv` and `results/figures/v5_training.png`. The chosen checkpoints and every candidate's validation scores are in `models/selected_v5.json`. Runs repeat the same random draws on the same machine and library versions; other machines can differ in rounding.

Note: `city.py` was made faster while PPO seed 82 was training. That run kept the code it had loaded; the new lookup returns the same distances to within 1e-14 m.

## Limits

* The training simulator is simpler than the test simulator, so part of any gap between training and test is a simulation gap.
* Six fixed directions make the flown path longer than a planned one.
* Two seeds show that results vary; they are too few to rank algorithms in general.
* All data are synthetic. No real flight data were used.
