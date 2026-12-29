"""Shared safety layer: checks every commanded velocity against LiDAR points and predicted tracks."""
from __future__ import annotations
import itertools, math
import numpy as np
from .sensing import OBJECT_RADIUS

BODY = .20
_DIRS = np.array([d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)], float); _DIRS /= np.linalg.norm(_DIRS, axis=1, keepdims=True)
CANDIDATES = np.vstack([np.zeros(3), _DIRS, .5*_DIRS])
TIMES = np.arange(1, 11)*.2


class VelocityShield:
    """Picks the velocity closest to the requested one that keeps predicted separation.

    Each candidate is rolled out for 2 s (1 s against static points) with a first-order speed
    response. If no candidate keeps the separation, the one with the most room is used, so the
    vehicle moves out of the way of an approaching object and does not just stop.
    """
    def __init__(self, static_gap=.22, moving_gap=.40, lag=.35): self.static_gap = static_gap; self.moving_gap = moving_gap; self.lag = lag; self.interventions = self.infeasible = 0

    def __call__(self, p, v, wanted, speed, points, tracks, z_limits, use_motion=True):
        cand = np.vstack([wanted, .5*wanted, CANDIDATES*speed]); settle = self.lag*(1-np.exp(-TIMES/self.lag)); path = cand[:, None]*TIMES[None, :, None]+(v-cand)[:, None]*settle[None, :, None]
        room = np.full(len(cand), 9.); rel = points-p; d2 = (rel*rel).sum(axis=1); rel = rel[d2 < 2.8**2]
        if len(rel) > 160: rel = rel[np.argsort(d2[d2 < 2.8**2])[:160]]
        if len(rel):
            early = path[:, :5].reshape(-1, 3); d = np.sqrt(np.maximum((early**2).sum(1)[:, None]+(rel**2).sum(1)-2*early@rel.T, 0)).min(axis=1).reshape(len(cand), 5); room = np.minimum(room, d.min(axis=1)-BODY-self.static_gap)
        for q, u in tracks:
            future = q-p+(u*TIMES[:, None] if use_motion else 0); d = np.linalg.norm(path-future, axis=2); room = np.minimum(room, d.min(axis=1)-BODY-OBJECT_RADIUS-self.moving_gap)
        z = p[2]+path[:, 4, 2]; room = np.minimum(room, np.minimum(z-z_limits[0], z_limits[1]-z))
        if room[0] >= 0: return wanted, False
        self.interventions += 1; ok = room >= 0
        if ok.any(): cost = ((cand-wanted)**2).sum(axis=1); cost[~ok] = np.inf; return cand[int(np.argmin(cost))], True
        self.infeasible += 1; return cand[int(np.argmax(room))], True
