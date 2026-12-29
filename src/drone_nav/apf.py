"""Artificial potential field baseline (Khatib, 1986): no search, no learning."""
from __future__ import annotations
import numpy as np


class PotentialField:
    name = 'APF'
    def __init__(self, gain=.35, reach=2.0, body=.2): self.gain = gain; self.reach = reach; self.body = body

    def heading(self, p, goal, points, tracks):
        """points: LiDAR hits on static surfaces. tracks: (position, velocity) of moving objects."""
        pull = (goal-p)/(np.linalg.norm(goal-p)+1e-9); push = np.zeros(3); rel = p-points; d = np.linalg.norm(rel, axis=1); near = d < self.reach
        if near.any():
            # One repulsive term per 45-degree sector, from its closest point, so that a wide wall counts once per side.
            rel, d = rel[near], d[near]; sector = (np.arctan2(rel[:, 1], rel[:, 0])/(np.pi/4)).round().astype(int) % 8+8*(np.abs(rel[:, 2]) > .8*d)
            for s in np.unique(sector): i = np.flatnonzero(sector == s)[np.argmin(d[sector == s])]; push += self._push(rel[i], d[i])
        for q, _ in tracks: r = p-q; n = np.linalg.norm(r); push += self._push(r, max(n-.35, .05)) if n-.35 < self.reach else 0
        f = pull+push; return f/(np.linalg.norm(f)+1e-9)

    def _push(self, rel, d): g = max(d-self.body, .05); return self.gain*(1/g-1/self.reach)/g*rel/(np.linalg.norm(rel)+1e-9) if g < self.reach else np.zeros(3)
