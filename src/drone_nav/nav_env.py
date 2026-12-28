"""Training environment that runs the exact benchmark flight loop.

Differences from the pilot environment in rl_env.py, which is kept for the old checkpoints:
- steps MujocoPilot itself, so training and evaluation share one control and safety path;
- holds each action for decision_ticks control ticks (0.1 s by default, not 0.01 s);
- draws a new trajectory family and seed each episode from a training-only range.
The 33-value observation and six actions are unchanged, so PPO-guided RRT* can use the policy.
"""
from __future__ import annotations
import numpy as np
from .layout import make_layout
from .pilot import MujocoPilot, ACTIONS, GOAL_RADIUS

TRAIN_SEEDS = (1000, 9999)          # inclusive; benchmark uses 1-20, development 101-130
VALIDATION_SEEDS = tuple(range(201, 211))
# Generated courses: benchmark 1-300, validation 2001-2030, development 3001-3040.
VARIED_TRAIN_SEEDS = (10000, 99999)
VARIED_VALIDATION_SEEDS = tuple(range(2001, 2031))


class PilotEnv:
    def __init__(self, seed=0, decision_ticks=10, max_ticks=1600, families=(0, 1, 2), seed_range=TRAIN_SEEDS, random_start=0., contact_cost=.05, varied=False):
        self.sim = MujocoPilot(0, policy_interval=decision_ticks); self.rng = np.random.default_rng(seed)
        self.decision_ticks = decision_ticks; self.max_ticks = max_ticks; self.families = tuple(families); self.seed_range = seed_range
        self.varied = varied; self.density = lambda: 1.; self.random_start = random_start; self.contact_cost = contact_cost

    def reset(self, seed=None, family=None):
        """Explicit seed and family give a fixed evaluation case from the standard start."""
        fixed = seed is not None
        if not fixed: seed = int(self.rng.integers(self.seed_range[0], self.seed_range[1]+1)); family = int(self.rng.choice(self.families))
        if self.varied: self.sim = MujocoPilot(seed, policy_interval=self.decision_ticks, layout=make_layout(seed, 1. if fixed else self.density()))
        else: self.sim.reset(seed, family)
        if not fixed and self.rng.random() < self.random_start: self._random_start()
        self.sim.place_movers(); self.distance = float(np.linalg.norm(self.sim.goal-self.sim.data.xpos[self.sim.uav])); self.first_tick = self.sim.tick
        return self.sim.observation(self.sim.lidar()[0])

    def _random_start(self):
        """Exploring start: a free pose anywhere in the arena at a random obstacle phase."""
        sim = self.sim; sim.data.time = float(self.rng.uniform(0, 12))
        for _ in range(50):
            sim.data.qpos[:3] = self.rng.uniform([-5, -5, .8], [5, 5, 3.2]); sim.place_movers()
            if sim.lidar()[0].min() > .7: return

    def step(self, action):
        reward = -.02; contacts = 0; success = fallen = False
        for _ in range(self.decision_ticks):
            p, _, _ = self.sim.advance(ACTIONS[int(action)]); success = np.linalg.norm(p-self.sim.goal) < GOAL_RADIUS; fallen = self.sim.crashed(p)
            if success or fallen: break
            contacts += any(self.sim.contacts())
            if self.sim.tick-self.first_tick >= self.max_ticks: break
        d = float(np.linalg.norm(p-self.sim.goal)); reward += (self.distance-d)-self.contact_cost*contacts+10.*success-5.*fallen; self.distance = d
        terminal = bool(success or fallen); timeout = not terminal and self.sim.tick-self.first_tick >= self.max_ticks
        return self.sim.observation(self.sim.lidar()[0]), float(reward), terminal, timeout, {'success': bool(success), 'contacts': contacts, 'distance_m': d}
