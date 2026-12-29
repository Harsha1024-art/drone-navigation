"""Fast training environment for the size-independent policies (v5).

Replaces MuJoCo with a point that follows velocity commands with a 0.35 s lag, and MuJoCo rays
with ranges traced through the same distance functions the planners use. There is no safety layer
here, so the policy must learn to keep clear itself. Final results always come from the full
MuJoCo loop in flight.py.

Training tasks: arena courses from seeds 10000-99999 and random start/goal pairs on the
development map (boxhagen). The test map is never loaded here.
"""
from __future__ import annotations
import math
import numpy as np
from .city import CEILING, FLOOR, Mission, Shuttle, load_map, mission, trace
from .flight import ACTIONS, local_observation
from .layout import make_layout
from .planning import LIDAR_RAYS, CollisionWorld

ARENA_SEEDS = (10000, 99999); VALIDATION = [('arena', s) for s in range(7031, 7061)]+[('boxhagen', s) for s in range(31, 61)]
DT, LAG, SPEED = .1, .35, 1.15


def _movers(rng, world, a, b, count, long):
    out = []
    for _ in range(12*count):
        if len(out) == count: break
        c = a+(b-a)*rng.uniform(.15, .9)+rng.normal(0, 1.2, 3)*[1, 1, .4]; ang = rng.uniform(0, 2*math.pi); d = np.array([math.cos(ang), math.sin(ang), rng.uniform(-.15, .15)])*rng.uniform(.8, long)
        if world.edge_free(c-d, c+d) and np.linalg.norm(c-a) > 2: out.append(Shuttle(tuple(c-d), tuple(c+d), float(2*math.pi*np.linalg.norm(d)/rng.uniform(.3, 1.5)), float(rng.uniform(0, 6.28))))
    return tuple(out)


def random_task(rng, progress, city_share=.6):
    """Short and sparse at first, full difficulty from 60% of training."""
    ease = min(1., .35+progress*1.1); count = int(round(rng.integers(3, 7)*ease))
    if rng.random() > city_share:
        l = make_layout(int(rng.integers(*ARENA_SEEDS)), 1. if rng.random() < ease else rng.uniform(.3, 1)); a, b = np.array(l.start), np.array(l.goal)
        return Mission('arena', 0, l.start, (l.goal,), _movers(rng, CollisionWorld(l.pillars, vehicle_radius=.6), a, b, count, 2.5), ((-5.7, 5.7), (-5.7, 5.7), (.35, 5.7)), float(np.linalg.norm(b-a)), pillars=l.pillars)
    city = load_map('boxhagen')
    while True:
        a = np.r_[rng.uniform(city.lo+30, city.hi-30), rng.uniform(2.3, 7.5)]; ang = rng.uniform(0, 2*math.pi); b = a+np.r_[np.array([math.cos(ang), math.sin(ang)])*rng.uniform(6, 8+22*ease), 0]; b[2] = rng.uniform(2.5, 7.5)
        if (b[:2] < city.lo+20).any() or (b[:2] > city.hi-20).any() or city.building_distance(np.array([a, b])).min() < 1.3: continue
        lo, hi = np.minimum(a, b)[:2]-10, np.maximum(a, b)[:2]+10; m = Mission('city', 0, tuple(a), (tuple(b),), (), ((lo[0], hi[0]), (lo[1], hi[1]), (FLOOR, CEILING)), float(np.linalg.norm(b-a)), 'boxhagen')
        if m.static_distance(np.array([a, b])).min() < 1.1: continue
        return Mission('city', 0, m.start, m.goals, _movers(rng, m.world((), .6), a, b, count, 5.), m.bounds, m.reference_m, 'boxhagen')


class FastEnv:
    def __init__(self, seed=0): self.rng = np.random.default_rng(seed); self.progress = 0.

    def reset(self, fixed=None):
        m = self.m = mission(*fixed) if fixed else random_task(self.rng, self.progress); self.fixed = fixed is not None; self.leg = 0; self.t = 0. if fixed else float(self.rng.uniform(0, 60)); self.p = np.array(m.start, float); self.v = np.zeros(3); self.steps = 0
        self.z = m.bounds[2]; self.limit = int((3*m.reference_m/SPEED+20)/DT); self.goal = np.array(m.goals[0]); self.d = np.linalg.norm(self.goal-self.p); return self.observe()

    def observe(self):
        c = np.array(self.m.centers(self.t)).reshape(-1, 3); near = c[np.linalg.norm(c-self.p, axis=1) < 5.5]; f = lambda q: np.minimum(self.m.static_distance(q), (np.sqrt(((q[:, None]-near)**2).sum(axis=2))-.35).min(axis=1)) if len(near) else self.m.static_distance(q)
        r = trace(f, self.p, LIDAR_RAYS, 5.)+self.rng.normal(0, .03, len(LIDAR_RAYS)); self.ranges = r; return local_observation(self.p, self.v, self.goal, np.maximum(r, 0), self.z)

    def step(self, a):
        cmd = SPEED*ACTIONS[a]; keep = math.exp(-DT/LAG); self.p = self.p+cmd*DT+(self.v-cmd)*LAG*(1-keep); self.v = cmd+(self.v-cmd)*keep; self.t += DT; self.steps += 1
        if not self.z[0]-.5 < self.p[2] < self.z[1]+.3: self.p[2] = np.clip(self.p[2], self.z[0]-.5, self.z[1]+.3); self.v[2] = 0.
        c = np.array(self.m.centers(self.t)).reshape(-1, 3); room = min(self.m.static_distance(self.p[None])[0], (np.linalg.norm(c-self.p, axis=1)-.35).min() if len(c) else 9.)-.2
        d = float(np.linalg.norm(self.goal-self.p)); reward = self.d-d-.02-.25*max(0., .45-room); self.d = d; crash = room < 0; reached = not crash and d < .5; done = False
        if crash: reward -= 6; done = True
        if reached:
            reward += 10; self.leg += 1
            if self.fixed and self.leg < len(self.m.goals): self.goal = np.array(self.m.goals[self.leg]); self.d = float(np.linalg.norm(self.goal-self.p)); reached = False
            else: done = True
        timeout = not done and self.steps >= self.limit
        return self.observe(), float(reward), done, timeout, {'success': bool(reached), 'crash': bool(crash)}
