"""Real neighbourhoods from OpenStreetMap as flight environments, and physically consistent movers.

Map data (c) OpenStreetMap contributors, ODbL. Building footprints and storeys are real where
tagged. Assumed: 3.2 m per storey plus 1 m of roof, 10 m for buildings with no height tag, tree
sizes (drawn per tree from its OSM id), and flat ground. Flight is limited to 2-9 m height.

Physics and looks are kept apart: collision and LiDAR geometry is in geom group 3, everything
drawn only for the camera and the viewer is in group 2 and cannot be touched or sensed by LiDAR.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
import json, math
from functools import lru_cache
from pathlib import Path
import numpy as np
from .layout import make_layout
from .planning import AStar3D, CollisionWorld, Obstacle, LIDAR_RAYS

ROOT = Path(__file__).resolve().parents[2]
CEILING, FLOOR, RES, FAR = 9., 2., .25, 12.
MAPS = {'boxhagen': 'development', 'kollwitz': 'test'}
MAGENTA = '0.95 0.10 0.85 1'


@dataclass(frozen=True)
class Shuttle:
    """A sphere flying back and forth on a straight segment with a sinusoidal speed profile.

    It does not react to the vehicle. Generators keep the whole segment clear of static geometry
    and keep movers clear of each other at all times. a == b is a hovering, unmapped object.
    """
    a: tuple
    b: tuple
    period: float
    phase: float
    radius: float = .35

    def at(self, t):
        a, b = np.asarray(self.a), np.asarray(self.b); s = .5+.5*np.sin(2*math.pi*np.asarray(t)/self.period+self.phase)
        return a+(b-a)*(s[..., None] if np.ndim(s) else s)

    @property
    def peak_speed(self): return math.pi*math.dist(self.a, self.b)/self.period


def _rings(e):
    if e['type'] == 'way': return [e['geometry']]
    open_, out = [m['geometry'] for m in e['members'] if m.get('geometry')], []
    while open_:
        ring = list(open_.pop())
        while ring[0] != ring[-1]:
            for i, w in enumerate(open_):
                if w[0] == ring[-1]: ring += w[1:]; open_.pop(i); break
                if w[-1] == ring[-1]: ring += w[::-1][1:]; open_.pop(i); break
            else: break
        if ring[0] == ring[-1]: out.append(ring)
    return out


def _simplify(p, tol=.2):
    """Drop vertices closer than tol to the line between their neighbours."""
    p = [q for q in p]; i = 0
    while len(p) > 3 and i < len(p):
        a, q, b = p[i-1], p[i], p[(i+1) % len(p)]; d = b-a; n = np.linalg.norm(d)
        if np.linalg.norm(q-a) < tol or (n > 0 and abs(d[0]*(q-a)[1]-d[1]*(q-a)[0])/n < tol): p.pop(i); i = max(0, i-1)
        else: i += 1
    return np.array(p)


def _distance(pts, rings):
    """Signed 2D distance to a set of closed rings, negative inside (even-odd rule)."""
    best = np.full(len(pts), np.inf); inside = np.zeros(len(pts), bool); x, y = pts.T
    for r in rings:
        for a, b in zip(r, np.roll(r, -1, axis=0)):
            d = b-a; s = np.clip(((pts-a)@d)/(d@d), 0, 1); best = np.minimum(best, np.hypot(x-a[0]-s*d[0], y-a[1]-s*d[1]))
            if a[1] != b[1]: inside ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0])
    return np.where(inside, -best, best)


class CityMap:
    def __init__(self, name):
        raw = json.loads((ROOT/f'data/osm/berlin_{name}_raw.json').read_text())['elements']; self.name = name
        pts = np.array([(g['lat'], g['lon']) for e in raw if 'geometry' in e and 'building' in e.get('tags', {}) for g in e['geometry']]); lat0, lon0 = self.origin = (pts.min(axis=0)+pts.max(axis=0))/2
        kx = 111320*math.cos(math.radians(lat0)); xy = lambda g: np.array([(q['lon']-lon0)*kx if isinstance(q, dict) else q for q in g])
        local = lambda ring: np.array([((q['lon']-lon0)*kx, (q['lat']-lat0)*110574) for q in ring])
        self.buildings, self.roads, self.trees = [], [], []
        for e in raw:
            t = e.get('tags', {})
            if 'building' in t:
                rings = [_simplify(local(r)[:-1]) for r in _rings(e)]; rings = [r for r in rings if len(r) >= 3]
                try: h = float(t['height'])
                except (KeyError, ValueError):
                    try: h = float(t['building:levels'])*3.2+1
                    except (KeyError, ValueError): h = 10.
                if rings: self.buildings.append((rings, h))
            elif 'highway' in t and 'geometry' in e: self.roads.append((local(e['geometry']), t['highway']))
        for e in raw:
            if e.get('tags', {}).get('natural') != 'tree': continue
            rng = np.random.default_rng(e['id']); r = rng.uniform(1.6, 2.8); clear = rng.uniform(2.6, 4.2)  # crown radius, crown base height
            p = local([e])[0]; self.trees.append((p[0], p[1], r, clear+r, rng.uniform(.14, .24)))
        self.trees = np.array(self.trees); allp = np.vstack([r for rs, _ in self.buildings for r in rs])
        self.lo = np.floor(allp.min(axis=0))-10; self.hi = np.ceil(allp.max(axis=0))+10; self._grids()
        keep = self.lookup(self.tall, self.trees[:, :2]) > .4; self.trees = self.trees[keep]

    def _grids(self):
        cache = ROOT/f'.cache/{self.name}_{RES}.npz'
        if cache.exists():
            z = np.load(cache); self.tall, self.low, self.low_h = z['tall'], z['low'], z['low_h']; return
        n = np.ceil((self.hi-self.lo)/RES).astype(int)+1; self.tall = np.full(n, FAR, np.float32); self.low = self.tall.copy(); self.low_h = np.zeros(n, np.float32)
        for rings, h in self.buildings:
            p = np.vstack(rings); i0 = np.maximum(((p.min(axis=0)-FAR-self.lo)/RES).astype(int), 0); i1 = np.minimum(((p.max(axis=0)+FAR-self.lo)/RES).astype(int)+2, n)
            gx, gy = np.meshgrid(np.arange(i0[0], i1[0]), np.arange(i0[1], i1[1]), indexing='ij'); d = _distance(np.column_stack([gx.ravel(), gy.ravel()])*RES+self.lo, rings).reshape(gx.shape)
            s = np.s_[i0[0]:i1[0], i0[1]:i1[1]]
            if h >= CEILING+1: self.tall[s] = np.minimum(self.tall[s], d)
            else: closer = d < self.low[s]; self.low[s] = np.where(closer, d, self.low[s]); self.low_h[s] = np.where(closer, h, self.low_h[s])
        cache.parent.mkdir(exist_ok=True); tmp = cache.with_name(f'{cache.stem}_{id(self)}.npz'); np.savez(tmp, tall=self.tall, low=self.low, low_h=self.low_h); tmp.replace(cache)

    def lookup(self, grid, xy):
        """Bilinear interpolation."""
        q = (np.asarray(xy, float)[..., :2]-self.lo)/RES; q = np.clip(q, 0, np.array(grid.shape)-1.001); i = q.astype(int); f = q-i; x, y = i[..., 0], i[..., 1]; u, v = f[..., 0], f[..., 1]
        return grid[x, y]*(1-u)*(1-v)+grid[x+1, y]*u*(1-v)+grid[x, y+1]*(1-u)*v+grid[x+1, y+1]*u*v

    def building_distance(self, pts):
        """Distance to the nearest building, negative inside. Low buildings can be overflown."""
        pts = np.asarray(pts, float); n0, n1 = self.tall.shape; qx = (pts[..., 0]-self.lo[0])/RES; qy = (pts[..., 1]-self.lo[1])/RES
        qx = np.minimum(np.maximum(qx, 0), n0-1.001); qy = np.minimum(np.maximum(qy, 0), n1-1.001); x = qx.astype(np.intp); y = qy.astype(np.intp); u = qx-x; v = qy-y; k = x*n1+y
        w00 = (1-u)*(1-v); w10 = u*(1-v); w01 = (1-u)*v; w11 = u*v; mix = lambda g: g.take(k)*w00+g.take(k+n1)*w10+g.take(k+1)*w01+g.take(k+n1+1)*w11; tall = mix(self.tall)
        if self.low.take(k).min(initial=FAR) >= FAR-.5: return tall
        d = mix(self.low); up = pts[..., 2]-self.low_h.take((qx+.5).astype(np.intp)*n1+(qy+.5).astype(np.intp)); low = np.where(up > 0, np.hypot(np.maximum(d, 0), np.maximum(up, 0)), np.maximum(d, np.where(d < 0, up, -np.inf)))
        return np.minimum(tall, low)


@lru_cache(maxsize=2)
def load_map(name): return CityMap(name)


class CityWorld(CollisionWorld):
    """Collision world for the planners: mapped buildings and trees plus spheres for moving obstacles."""
    def __init__(self, city, obstacles, bounds, vehicle_radius):
        super().__init__(obstacles, bounds, vehicle_radius); self.city = city

    def free_points(self, pts):
        pts = np.asarray(pts, float); ok = super().free_points(pts)
        if ok.any(): ok[ok] = self.city.building_distance(pts[ok]) >= self.vehicle_radius
        return ok

    def ray_ranges(self, p, rays=LIDAR_RAYS, max_range=5.):
        return trace(lambda q: np.minimum(self.city.building_distance(q), sphere_cylinder_distance(q, self._sc, self._sr, self._cc, self._cr, self._ch)), p, rays, max_range)


def sphere_cylinder_distance(q, sc, sr, cc, cr, ch):
    d = q[:, 2].copy()                                    # the ground
    if len(sc): d = np.minimum(d, (np.sqrt(((q[:, None]-sc)**2).sum(axis=2))-sr).min(axis=1))
    if len(cc):
        rel = q[:, None]-cc; side = np.sqrt((rel[..., :2]**2).sum(axis=2))-cr; up = np.abs(rel[..., 2])-ch
        d = np.minimum(d, (np.hypot(np.maximum(side, 0), np.maximum(up, 0))+np.minimum(np.maximum(side, up), 0)).min(axis=1))
    return d


def trace(distance, p, rays, max_range):
    """Ranges by stepping each ray forward by the distance to the nearest surface."""
    t = np.zeros(len(rays)); live = np.ones(len(rays), bool)
    for _ in range(40):
        d = distance(p+rays[live]*t[live, None]); t[live] += np.maximum(d, .02); idx = np.flatnonzero(live); live[idx[(d < .03) | (t[idx] >= max_range)]] = False
        if not live.any(): break
    return np.minimum(t, max_range)


@dataclass(frozen=True)
class Mission:
    """Everything that defines one flight. kind is 'city' or 'arena'."""
    kind: str
    seed: int
    start: tuple
    goals: tuple
    movers: tuple
    bounds: tuple
    reference_m: float
    map_name: str = ''
    pillars: tuple = ()
    facades: tuple = ()
    _static: dict = field(default_factory=dict, repr=False, compare=False, hash=False)

    @property
    def goal(self): return self.goals[0]

    def centers(self, t): return [m.at(t) for m in self.movers]

    def _obstacles(self):
        """Trees near the mission as crown spheres and trunk cylinders, or the arena's pillars."""
        if 'o' not in self._static:
            if self.kind == 'arena': self._static['o'] = tuple(self.pillars)
            else:
                b = np.asarray(self.bounds); t = load_map(self.map_name).trees; near = ((t[:, :2] > b[:2, 0]-8) & (t[:, :2] < b[:2, 1]+8)).all(axis=1)
                self._static['o'] = tuple(o for x, y, r, z, tr in t[near] for o in (Obstacle((x, y, z), r), Obstacle((x, y, z/2), tr, z/2)))
        return self._static['o']

    def world(self, spheres, margin):
        """spheres: (center, radius) pairs, or plain centers of this mission's movers."""
        extra = tuple(Obstacle(tuple(s[0]), float(s[1])) if len(s) == 2 else Obstacle(tuple(s), m.radius) for s, m in zip(spheres, self.movers+(None,)*len(spheres)))
        if self.kind == 'arena': return CollisionWorld(self.pillars+extra, bounds=self.bounds, vehicle_radius=margin)
        return CityWorld(load_map(self.map_name), self._obstacles()+extra, self.bounds, margin)

    def static_distance(self, pts):
        """Distance to mapped static surfaces including the ground, used as the onboard map."""
        if 'w' not in self._static: self._static['w'] = self.world((), 0.)
        w = self._static['w']; pts = np.asarray(pts, float).reshape(-1, 3); d = sphere_cylinder_distance(pts, w._sc, w._sr, w._cc, w._cr, w._ch)
        if self.kind == 'arena': return np.minimum(d, 5.9-np.abs(pts[:, :2]).max(axis=1))
        return np.minimum(d, w.city.building_distance(pts))


def consistent_movers(rng, static, near, start, goals, count, radius=.35, horizon_s=300., spread=2., length=(3., 12.), speed=(.4, 1.6), hovering=0, meet=None):
    """Movers whose whole path is clear of static geometry and of every other mover, for all of horizon_s."""
    t = np.arange(0, horizon_s, .05); movers, tracks = [], []; gap = static(radius+.25)
    for _ in range(4000):
        if len(movers) == count: return tuple(movers)
        pick = int(rng.integers(len(near))); c = near[pick]+rng.uniform([-spread, -spread, -.8], [spread, spread, .8])*(1 if meet is None else [.15, .15, .4]); hover = len(movers) < hovering
        ang = rng.uniform(0, 2*math.pi); d = np.array([math.cos(ang), math.sin(ang), rng.uniform(-.15, .15)])*rng.uniform(*length)/2*(not hover)
        if not gap.edge_free(c-d, c+d): continue
        peak = rng.uniform(*speed); m = Shuttle(tuple(c-d), tuple(c+d), float(math.pi*2*np.linalg.norm(d)/peak) if not hover else 1., float(rng.uniform(0, 2*math.pi)), radius)
        if meet is not None and not hover: m = replace(m, phase=float((-2*math.pi*(meet[pick]+rng.normal(0, .7))/m.period) % (2*math.pi)))
        path = m.at(t); early = path[:80]
        if np.linalg.norm(early-start, axis=1).min() < 2.5: continue
        if hover and min(np.linalg.norm(c-g) for g in [start, *goals]) < 2.5: continue
        if any(np.linalg.norm(path-q, axis=1).min() < 2*radius+.2 for q in tracks): continue
        movers.append(m); tracks.append(path)
    return None


def _densify(route, step=1.):
    out = [route[0]]
    for a, b in zip(route, route[1:]): n = max(1, int(np.linalg.norm(b-a)/step)); out += [a+(b-a)*k/n for k in range(1, n+1)]
    return np.array(out)


def make_mission(seed, map_name):
    """Launch point, then two facade viewpoints 2.5 m from a wall, with 4-6 movers across the route."""
    rng = np.random.default_rng([seed, 5, sorted(MAPS).index(map_name)]); city = load_map(map_name)
    edges = [(a, b) for rings, h in city.buildings if h > CEILING+1 for r in rings for a, b in zip(r, np.roll(r, -1, axis=0)) if np.linalg.norm(b-a) > 5]; inner = (city.lo+45, city.hi-45)
    def viewpoint():
        while True:
            a, b = edges[rng.integers(len(edges))]; d = (b-a)/np.linalg.norm(b-a); n = np.array([d[1], -d[0]]); m = a+(b-a)*rng.uniform(.3, .7)
            if city.building_distance(np.r_[m+n*.5, 5.]) < 0: n = -n
            p = np.r_[m+2.5*n, rng.uniform(3., 7.5)]
            if (p[:2] < inner[0]).any() or (p[:2] > inner[1]).any() or city.building_distance(p) < 2.2: continue
            return p, np.r_[m, p[2]]
    while True:
        p1, w1 = viewpoint(); start = np.r_[p1[:2]+rng.uniform(-28, 28, 2), 2.5]
        if not 18 < np.linalg.norm(start-p1) < 32: continue
        for _ in range(60):
            p2, w2 = viewpoint()
            if 12 < np.linalg.norm(p2-p1) < 28: break
        else: continue
        pts = np.array([start, p1, p2]); bounds = tuple(map(tuple, np.column_stack([np.r_[pts[:, :2].min(axis=0)-12, FLOOR], np.r_[pts[:, :2].max(axis=0)+12, CEILING]])))
        out = Mission('city', int(seed), tuple(start), (tuple(p1), tuple(p2)), (), bounds, 0., map_name, facades=(tuple(w1), tuple(w2)))
        if min(out.static_distance(pts)) < 1.2: continue
        w = out.world((), .8)
        if w.edge_free(start, p1) and w.edge_free(p1, p2): continue
        legs = [AStar3D(w, spacing=1.).plan(a, b) for a, b in ((start, p1), (p1, p2))]
        if not all(legs): continue
        length = sum(np.linalg.norm(b-a) for leg in legs for a, b in zip(leg, leg[1:]))
        if length > 90: continue
        near = _densify(legs[0]+legs[1][1:]); movers = consistent_movers(rng, lambda m: out.world((), m), near[5:], start, (p1, p2), int(rng.integers(4, 7)), hovering=1)
        if movers: return Mission('city', int(seed), tuple(start), out.goals, movers, bounds, float(length), map_name, facades=out.facades)


def make_arena(seed):
    """The varied 12 m courses with the same pillars, start and goal, but with consistent movers."""
    base = make_layout(seed); rng = np.random.default_rng([seed, 5, 99]); start, goal = np.asarray(base.start), np.asarray(base.goal); static = lambda m: CollisionWorld(base.pillars, bounds=((-5.2, 5.2), (-5.2, 5.2), (.7, 5.2)), vehicle_radius=m)
    bounds = ((-5.7, 5.7), (-5.7, 5.7), (.35, 5.7)); route = AStar3D(CollisionWorld(base.pillars, vehicle_radius=.5)).plan(start, goal); count = len(base.movers)
    while True:
        near = rng.uniform([-4., -4., 1.2], [4., 4., 2.8], (300, 3)); movers = consistent_movers(rng, static, near, start, (goal,), count, spread=.5, length=(1.5, 5.), speed=(.3, 1.2))
        if movers: break
        count -= 1
    return Mission('arena', int(seed), tuple(start), (tuple(goal),), movers, bounds, float(sum(np.linalg.norm(b-a) for a, b in zip(route, route[1:]))), pillars=base.pillars)


def make_busy(seed, map_name):
    """The same mission with 8-11 movers timed to cross the shortest route when the vehicle would be there.

    A stress test: each crossing point lies on the route and is passed at 0.8-2.0 m/s at the moment a
    vehicle flying that route at 1.15 m/s arrives, give or take 0.7 s.
    """
    m = mission(map_name, seed); rng = np.random.default_rng([seed, 6, 2]); w = m.world((), .8); points = [np.array(m.start)]+[np.array(g) for g in m.goals]
    route = _densify([q for a, b in zip(points, points[1:]) for q in AStar3D(w, spacing=1.).plan(a, b)]); when = np.r_[0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]/1.15; count = int(rng.integers(8, 12))
    while True:
        movers = consistent_movers(rng, lambda r: m.world((), r), route[5:], points[0], m.goals, count, length=(3., 10.), speed=(.8, 2.), hovering=1, meet=when[5:])
        if movers: return replace(m, movers=movers, _static={})
        count -= 1


def to_json(m):
    plain = lambda v: v.tolist() if hasattr(v, 'tolist') else [plain(x) for x in v] if isinstance(v, (tuple, list)) else v
    return {k: plain(getattr(m, k)) for k in ('kind', 'seed', 'start', 'goals', 'bounds', 'reference_m', 'map_name', 'facades')} | {
        'movers': [{k: plain(getattr(s, k)) for k in ('a', 'b', 'period', 'phase', 'radius')} for s in m.movers], 'pillars': [[plain(p.center), p.radius, p.z_half] for p in m.pillars]}


def from_json(d):
    tup = lambda v: tuple(tup(x) for x in v) if isinstance(v, list) else v
    return Mission(d['kind'], d['seed'], tup(d['start']), tup(d['goals']), tuple(Shuttle(**{k: tup(v) for k, v in s.items()}) for s in d['movers']), tup(d['bounds']), d['reference_m'], d['map_name'],
                   tuple(Obstacle(tup(c), r, h) for c, r, h in d['pillars']), tup(d['facades']))


@lru_cache(maxsize=4)
def _saved(kind):
    f = ROOT/f'data/missions/{kind}.json'; return json.loads(f.read_text())['missions'] if f.exists() else {}


@lru_cache(maxsize=64)
def mission(kind, seed):
    """The saved mission if there is one (data/missions), otherwise generated from the seed."""
    saved = _saved(kind).get(str(seed))
    if saved: return from_json(saved)
    if kind.endswith('-busy'): return make_busy(seed, kind[:-5])
    return make_arena(seed) if kind == 'arena' else make_mission(seed, kind)
