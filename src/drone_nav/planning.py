"""Shared 3D collision geometry and the A*, RRT, RRT*, and PPO-guided RRT* planners.

The searches are array-based for speed but keep the sampling order, tie-breaking, and
collision rule of the first pilot implementation, so a given seed gives the same route.
tests/test_regression.py checks that against the saved pilot CSV.
"""
from __future__ import annotations
from dataclasses import dataclass
import heapq
import math
import numpy as np

EDGE_SPACING = .12
LIDAR_RAYS = np.asarray([[math.cos(e)*math.cos(a), math.cos(e)*math.sin(a), math.sin(e)]
                         for a in np.linspace(-math.pi, math.pi, 24, endpoint=False) for e in (-.42, 0, .42)])


class GoalHeuristic:
    """Not learned: prefers the axis directions that point at the goal. A control for PPO guidance."""
    def __init__(self, sharpness=3.): self.sharpness = sharpness

    def probs(self, obs):
        d = np.atleast_2d(obs)[:, 6:9]; d = d/(np.linalg.norm(d, axis=1, keepdims=True)+1e-9)
        e = np.exp(self.sharpness*(d@PPOGuidedRRTStar.ACTIONS.T)); return e/e.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class Obstacle:
    """A sphere, or an upright cylinder when z_half is given."""
    center: tuple[float, float, float]
    radius: float
    z_half: float | None = None


STATIC_OBSTACLES = (Obstacle((0, .2, 1.45), .42, 1.45), Obstacle((-2, 2.7, 1.15), .48, 1.15))
MOVING_RADII = (.38, .34)


class CollisionWorld:
    """Simple conservative geometry used consistently by the 3D planners.

    vehicle_radius is the planning margin added to every obstacle: 0.24 m is the original
    body-only margin.
    """
    def __init__(self, obstacles=(), bounds=((-5.7, 5.7), (-5.7, 5.7), (0.35, 5.7)), vehicle_radius=.24):
        self.obstacles = tuple(obstacles)
        self.bounds = np.asarray(bounds, float)
        self.vehicle_radius = vehicle_radius
        spheres = [o for o in self.obstacles if o.z_half is None]
        cylinders = [o for o in self.obstacles if o.z_half is not None]
        self._sc = np.asarray([o.center for o in spheres], float).reshape(-1, 3)
        self._sr = np.asarray([o.radius for o in spheres], float)
        self._cc = np.asarray([o.center for o in cylinders], float).reshape(-1, 3)
        self._cr = np.asarray([o.radius for o in cylinders], float)
        self._ch = np.asarray([o.z_half for o in cylinders], float)

    def free_points(self, pts):
        pts = np.asarray(pts, float)
        ok = ((pts >= self.bounds[:, 0]) & (pts <= self.bounds[:, 1])).all(axis=1)
        if len(self._sc):
            d = pts[:, None]-self._sc
            ok &= ~(np.sqrt((d*d).sum(axis=2)) < self._sr+self.vehicle_radius).any(axis=1)
        if len(self._cc):
            d = pts[:, None]-self._cc
            flat = np.sqrt((d[..., :2]**2).sum(axis=2))
            ok &= ~((np.abs(d[..., 2]) <= self._ch+self.vehicle_radius) & (flat < self._cr+self.vehicle_radius)).any(axis=1)
        return ok

    def free(self, p):
        return bool(self.free_points(np.asarray(p, float)[None])[0])

    def edge_free(self, a, b, spacing=EDGE_SPACING):
        a = np.asarray(a, float); b = np.asarray(b, float)
        n = max(1, int(np.linalg.norm(b-a)/spacing))
        return bool(self.free_points(a+(b-a)*np.arange(n+1)[:, None]/n).all())

    def edges_free(self, a, targets, spacing=EDGE_SPACING):
        """edge_free from one point to several targets, checked as a single batch."""
        a = np.asarray(a, float); targets = np.asarray(targets, float).reshape(-1, 3)
        if not len(targets): return np.zeros(0, bool)
        delta = targets-a
        n = np.maximum(1, (np.sqrt((delta*delta).sum(axis=1))/spacing).astype(int))
        owner = np.repeat(np.arange(len(targets)), n+1)
        t = np.concatenate([np.arange(k+1) for k in n])
        ok = self.free_points(a+delta[owner]*t[:, None]/n[owner, None])
        return np.bincount(owner, weights=~ok, minlength=len(targets)) == 0

    def route_free(self, route):
        return bool(len(route)) and all(self.edge_free(a, b) for a, b in zip(route, route[1:]))

    def ray_ranges(self, p, rays=LIDAR_RAYS, max_range=5.):
        """Analytic ranges to the true (uninflated) obstacles, floor, and arena walls."""
        p = np.asarray(p, float); best = np.full(len(rays), max_range)
        with np.errstate(divide='ignore', invalid='ignore'):
            for c, r in zip(self._sc, self._sr):
                m = p-c; b = rays@m; disc = b*b-(m@m-r*r); t = -b-np.sqrt(np.where(disc >= 0, disc, np.nan))
                best = np.where((t > 0) & (t < best), t, best)
            for c, r, h in zip(self._cc, self._cr, self._ch):
                m = p-c; a = (rays[:, :2]**2).sum(axis=1); b = rays[:, :2]@m[:2]
                disc = b*b-a*(m[:2]@m[:2]-r*r); t = (-b-np.sqrt(np.where(disc >= 0, disc, np.nan)))/a
                best = np.where((t > 0) & (np.abs(m[2]+t*rays[:, 2]) <= h) & (t < best), t, best)
                for cap in (h, -h):
                    t = (cap-m[2])/rays[:, 2]; xy = m[:2]+t[:, None]*rays[:, :2]
                    best = np.where((t > 0) & ((xy*xy).sum(axis=1) <= r*r) & (t < best), t, best)
            t = -p[2]/rays[:, 2]; best = np.where((t > 0) & (t < best), t, best)
            for axis in (0, 1):
                for wall in (5.9, -5.9):
                    t = (wall-p[axis])/rays[:, axis]
                    best = np.where((t > 0) & (np.abs(p[2]+t*rays[:, 2]-3) <= 3) & (t < best), t, best)
        return best


def make_world(moving_centers, margin=.24):
    """Collision world for the benchmark scene with movers frozen at the given centers."""
    movers = tuple(Obstacle(tuple(c), r) for c, r in zip(moving_centers, MOVING_RADII))
    return CollisionWorld(STATIC_OBSTACLES+movers, vehicle_radius=margin)


class AStar3D:
    name = 'A*'

    def __init__(self, world, spacing=.5): self.world = world; self.spacing = spacing

    def plan(self, start, goal):
        start = np.asarray(start, float); goal = np.asarray(goal, float); lo = self.world.bounds[:, 0]
        key = lambda p: tuple(int(x) for x in np.rint((np.asarray(p)-lo)/self.spacing))
        point = lambda k: lo+np.asarray(k)*self.spacing
        s, g = key(start), key(goal); queue = [(np.linalg.norm(start-goal), 0., s)]; cost = {s: 0.}; prev = {}; closed = set()
        dirs = np.asarray([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)])
        lengths = [float(np.linalg.norm(d))*self.spacing for d in dirs]
        while queue:
            _, gc, u = heapq.heappop(queue)
            if u in closed: continue
            if u == g:
                ks = [u]
                while ks[-1] != s: ks.append(prev[ks[-1]])
                path = [start]+[point(k) for k in ks[::-1][1:-1]]+[goal]
                return self._shortcut(path)
            closed.add(u); cells = np.asarray(u)+dirs; pts = lo+cells*self.spacing
            ok = self.world.edges_free(point(u), pts); h = np.sqrt(((pts-goal)**2).sum(axis=1))
            for i in np.flatnonzero(ok):
                v = tuple(cells[i].tolist())
                if v in closed: continue
                nv = gc+lengths[i]
                if nv < cost.get(v, math.inf):
                    cost[v] = nv; prev[v] = u; heapq.heappush(queue, (nv+h[i], nv, v))
        return []

    def _shortcut(self, path):
        out = [path[0]]; i = 0
        while i < len(path)-1:
            j = len(path)-1
            while j > i+1 and not self.world.edge_free(path[i], path[j]): j -= 1
            out.append(path[j]); i = j
        return out


class RRT3D:
    name = 'RRT'; goal_bias = .12

    def __init__(self, world, seed=0, iterations=2500, step=.65):
        self.world = world; self.rng = np.random.default_rng(seed); self.iterations = iterations; self.step = step

    def _steer(self, a, b):
        d = b-a; n = np.linalg.norm(d); return b if n <= self.step else a+d/n*self.step

    def _sample(self, goal):
        return goal if self.rng.random() < self.goal_bias else self.rng.uniform(self.world.bounds[:, 0], self.world.bounds[:, 1])

    def _propose(self, nodes, count, goal):
        """Pick the tree node to extend and the new point to extend it to."""
        sample = self._sample(goal); d = nodes[:count]-sample
        near = int(np.argmin(np.sqrt((d*d).sum(axis=1))))
        return near, self._steer(nodes[near], sample)

    def plan(self, start, goal):
        goal = np.asarray(goal, float); nodes = np.zeros((self.iterations+2, 3)); nodes[0] = start; parents = [-1]; n = 1
        for _ in range(self.iterations):
            near, nxt = self._propose(nodes, n, goal)
            if not self.world.edge_free(nodes[near], nxt): continue
            nodes[n] = nxt; parents.append(near); n += 1
            if np.linalg.norm(nxt-goal) <= self.step and self.world.edge_free(nxt, goal):
                nodes[n] = goal; parents.append(n-1); return self._extract(nodes, parents, n)
        return []

    @staticmethod
    def _extract(nodes, parents, idx):
        out = []
        while idx >= 0: out.append(np.asarray(nodes[idx]).copy()); idx = parents[idx]
        return out[::-1]


class RRTStar3D(RRT3D):
    name = 'RRT*'; goal_bias = .16

    def __init__(self, world, seed=0, iterations=3500, step=.65, rewire_radius=1.25):
        super().__init__(world, seed, iterations, step); self.rewire_radius = rewire_radius

    def plan(self, start, goal):
        goal = np.asarray(goal, float); size = 2*self.iterations+2
        nodes = np.zeros((size, 3)); costs = np.zeros(size); parents = np.full(size, -1); nodes[0] = start; n = 1; goal_idx = None
        for _ in range(self.iterations):
            near, nxt = self._propose(nodes, n, goal)
            if not self.world.edge_free(nodes[near], nxt): continue
            d = nodes[:n]-nxt; dist = np.sqrt((d*d).sum(axis=1)); hood = np.flatnonzero(dist <= self.rewire_radius)
            options = np.append(hood, near); parent = int(options[np.argmin(costs[options]+dist[options])])
            if not self.world.edge_free(nodes[parent], nxt): parent = near
            idx = n; nodes[idx] = nxt; parents[idx] = parent; costs[idx] = costs[parent]+dist[parent]; n += 1
            better = hood[(costs[idx]+dist[hood] < costs[hood]) & (hood != 0)]
            better = better[self.world.edges_free(nxt, nodes[better])]
            parents[better] = idx; costs[better] = costs[idx]+dist[better]
            gap = np.linalg.norm(nxt-goal)
            if gap <= self.step and self.world.edge_free(nxt, goal):
                total = costs[idx]+gap
                if goal_idx is None or total < costs[goal_idx]:
                    nodes[n] = goal; parents[n] = idx; costs[n] = total; goal_idx = n; n += 1
        return self._extract(nodes, parents, goal_idx) if goal_idx is not None else []


class PPOGuidedRRTStar(RRTStar3D):
    """RRT* whose expansion direction comes from a PPO policy for a fixed share of proposals.

    policy=None replaces the policy with uniform random directions. That is a control for
    experiments, not a seventh method. ray_model 'approximate' is the pilot's sphere-only
    range model; 'analytic' matches the ranges the policy sees in MuJoCo.
    """
    name = 'PPO-guided RRT*'
    ACTIONS = np.asarray([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)

    def __init__(self, world, policy, seed=0, iterations=3500, step=.65, rewire_radius=1.25, guidance=.55, ray_model='approximate'):
        super().__init__(world, seed, iterations, step, rewire_radius)
        self.policy = policy; self.guidance = guidance; self.ray_model = ray_model; self.policy_queries = 0

    def _ranges(self, p):
        if self.ray_model == 'analytic': return self.world.ray_ranges(p)
        hit = np.full(len(LIDAR_RAYS), 5.)
        for o in self.world.obstacles:
            rel = np.asarray(o.center, float)-p; proj = LIDAR_RAYS@rel; closest = rel-proj[:, None]*LIDAR_RAYS
            miss = np.sqrt((closest*closest).sum(axis=1))
            hit = np.where((proj > 0) & (miss < o.radius+self.world.vehicle_radius) & (proj < hit), proj, hit)
        return hit

    def _observation(self, p, goal):
        return np.r_[p/6., np.zeros(3), (goal-p)/10., self._ranges(p).reshape(24, 3).min(axis=1)/5.].astype(np.float32)

    def plan(self, start, goal):
        self._probs = {}
        return super().plan(start, goal)

    def _propose(self, nodes, count, goal):
        near, nxt = super()._propose(nodes, count, goal)
        if self.rng.random() < self.guidance:
            if near not in self._probs:
                self._probs[near] = np.full(6, 1/6) if self.policy is None else self.policy.probs(self._observation(nodes[near], goal)[None])[0]
            self.policy_queries += self.policy is not None
            nxt = nodes[near]+self.ACTIONS[int(self.rng.choice(6, p=self._probs[near]))]*self.step
        return near, nxt
