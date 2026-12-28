"""Periodic route replanning during flight."""
from __future__ import annotations
import time
import numpy as np
from .planning import make_world

LEGACY_MARGIN = .24


def length(route): return float(sum(np.linalg.norm(b-a) for a, b in zip(route, route[1:])))


def plan_with_fallback(make_planner, centers, start, goal, margin, seed, world=make_world):
    """Plan at the requested margin, then at the body-only margin if that finds nothing."""
    started = time.perf_counter(); route = []; used = margin
    for used in dict.fromkeys((margin, min(margin, LEGACY_MARGIN))):
        route = make_planner(world(centers, used), seed).plan(start, goal)
        if route: break
    return route, used, time.perf_counter()-started


class PeriodicReplanner:
    """Search again from the current pose every period_s, against current mover positions.

    obstacle_source 'truth' reads simulator positions, the same information the initial
    snapshot planner receives. 'lidar' uses only the controller's own LiDAR tracks. A failed
    search keeps the previous route and is counted.

    adoption 'always' switches to every new route. 'improve' switches only if the rest of the
    current route is now blocked, or the new route is at least 10% shorter than what remains;
    this stops randomized planners from sending the vehicle back and forth. Simulated time does not advance while a
    search runs, so wall-clock cost is reported separately and never hidden.
    """
    def __init__(self, make_planner, period_s=1., margin=LEGACY_MARGIN, obstacle_source='truth', seed=0, adoption='improve'):
        if obstacle_source not in ('truth', 'lidar'): raise ValueError(obstacle_source)
        if adoption not in ('always', 'improve'): raise ValueError(adoption)
        self.adoption = adoption; self.adopted = 0
        self.make_planner = make_planner; self.period_s = period_s; self.margin = margin
        self.obstacle_source = obstacle_source; self.seed = seed; self.times = []; self.failures = 0; self.fallbacks = 0

    def centers(self, sim):
        if self.obstacle_source == 'truth': return [sim.data.mocap_pos[i].copy() for i in sim.mocaps]
        out = []
        for body, radius in zip(sim.moving_bodies, sim.moving_radii):
            tr = sim.tracker.tracks.get(body)
            if tr is None or sim.data.time-tr['time'] > 1.: out.append((0., 0., -50.)); continue  # unseen: absent
            away = tr['position']-sim.data.xpos[sim.uav]  # LiDAR sees the near surface, so step in by one radius
            out.append(tr['position']+radius*away/(np.linalg.norm(away)+1e-9))
        return out

    def maybe_replan(self, sim, tick):
        every = max(1, round(self.period_s/sim.model.opt.timestep))
        if tick == 0 or tick % every: return
        seed = self.seed*1000+len(self.times)+1
        centers = self.centers(sim); here = sim.data.xpos[sim.uav].copy()
        route, used, elapsed = plan_with_fallback(self.make_planner, centers, here, sim.goal, self.margin, seed, sim.world)
        self.times.append(elapsed)
        if not route: self.failures += 1; return
        self.fallbacks += used != self.margin
        if self.adoption == 'improve' and sim.route:
            rest = [here]+sim.route[sim.route_index:]
            if sim.world(centers, used).route_free(rest) and length(route) > .9*length(rest): return
        sim.set_route(route); self.adopted += 1

    def summary(self):
        t = self.times or [0.]
        return {'replan_count': len(self.times), 'replan_adopted': self.adopted, 'replan_failures': self.failures, 'replan_margin_fallbacks': self.fallbacks,
                'replan_total_s': float(np.sum(t)), 'replan_mean_s': float(np.mean(t)), 'replan_max_s': float(np.max(t)),
                'replans_over_period': int(np.sum(np.asarray(t) > self.period_s))}
