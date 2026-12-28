"""Seeded courses with varied start, goal, pillars and movers, for the harder benchmark.

A course is fully determined by its seed. The original scene is not a Layout: passing
layout=None to MujocoPilot keeps the original code path.
"""
from __future__ import annotations
from dataclasses import dataclass
import re
import numpy as np
from .planning import AStar3D, CollisionWorld, Obstacle

SOLVABLE_MARGIN = .5
COLORS = ('0.95 0.55 0.05 1', '0.63 0.24 0.84 1', '0.10 0.65 0.60 1', '0.90 0.80 0.10 1')


@dataclass(frozen=True)
class Mover:
    """A sphere swinging about a center with its own speed and phase on each axis."""
    center: tuple
    amplitude: tuple
    rate: tuple
    phase: tuple
    radius: float

    def at(self, t): return np.asarray(self.center)+np.asarray(self.amplitude)*np.sin(np.asarray(self.rate)*t+np.asarray(self.phase))


@dataclass(frozen=True)
class Layout:
    seed: int
    start: tuple
    goal: tuple
    pillars: tuple
    movers: tuple

    def centers(self, t): return [m.at(t) for m in self.movers]

    def world(self, centers, margin):
        return CollisionWorld(self.pillars+tuple(Obstacle(tuple(c), m.radius) for c, m in zip(centers, self.movers)), vehicle_radius=margin)

    def xml(self, base):
        """The original scene with its pillars, movers and start pose replaced."""
        xml = re.sub(r'<geom name="pillar_[^>]*/>', '', base); xml = re.sub(r'<body name="moving_obstacle.*?</body>', '', xml)
        parts = [f'<geom name="pillar_{i}" type="cylinder" pos="{p.center[0]} {p.center[1]} {p.center[2]}" size="{p.radius} {p.z_half}" rgba="0.82 0.25 0.16 1"/>' for i, p in enumerate(self.pillars)]
        parts += [f'<body name="mover_{i}" mocap="true"><geom name="mover_geom_{i}" type="sphere" size="{m.radius}" rgba="{COLORS[i % 4]}"/></body>' for i, m in enumerate(self.movers)]
        assert '<body name="uav"' in xml and 'moving_obstacle' not in xml
        return xml.replace('<body name="uav"', ''.join(parts)+'<body name="uav"')


def make_layout(seed, density=1.):
    """9-14 pillars, 4-7 movers, start and goal at least 6 m apart.

    A draw is kept only if a 0.5 m grid search finds a static route at a 0.5 m margin, the
    straight line is blocked by a pillar, and movers start clear of both ends. density below 1
    gives sparser courses, used only for the training curriculum.
    """
    rng = np.random.default_rng([seed, 20261228]); full = density >= 1
    count = lambda lo, hi: rng.integers(lo, hi) if full else int(round(density*rng.integers(lo, hi)))
    while True:
        start, goal = rng.uniform([-4.8, -4.8, 1.], [4.8, 4.8, 3.], (2, 3))
        if np.linalg.norm(goal-start) < 6: continue
        pillars = []
        for _ in range(count(11, 19)):
            r = rng.uniform(.3, .6); half = 2.9 if rng.random() < .7 else rng.uniform(.8, 1.5); xy = rng.uniform(-4.6, 4.6, 2)
            if min(np.linalg.norm(xy-start[:2]), np.linalg.norm(xy-goal[:2])) < r+1.1: continue
            pillars.append(Obstacle((float(xy[0]), float(xy[1]), float(half)), float(r), float(half)))
        movers = []
        for _ in range(count(4, 8)):
            amp = rng.uniform([.5, .5, .1], [2., 2., .3])
            movers.append(Mover(tuple(rng.uniform([-3, -3, 1.2], [3, 3, 2.6])), tuple(amp), tuple(np.minimum(rng.uniform(.25, .6, 3), 1./amp)), tuple(rng.uniform(0, 2*np.pi, 3)), float(rng.uniform(.3, .4))))
        out = Layout(int(seed), tuple(start), tuple(goal), tuple(pillars), tuple(movers)); static = CollisionWorld(out.pillars, vehicle_radius=SOLVABLE_MARGIN)
        if full and (not 9 <= len(pillars) <= 14 or static.edge_free(start, goal)): continue
        if any(min(np.linalg.norm(m.at(0)-start), np.linalg.norm(m.at(0)-goal)) < 1.6 for m in movers): continue
        if AStar3D(static).plan(start, goal): return out
