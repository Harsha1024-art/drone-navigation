"""Onboard sensing without simulator labels, and fused tracking and prediction of moving obstacles.

What the flight software receives:
- LiDAR ranges with noise and dropouts. No identities.
- RGB images from a yaw-stabilised camera that looks along the direction of travel.
- A position and velocity estimate with drifting error, standing in for a GPS and inertial filter.
- The static map (mapped buildings and trees, or the arena's pillars). LiDAR points far from
  everything on the map are treated as unmapped objects.
Still assumed: attitude and camera pose relative to the vehicle are exact, moving obstacles are
magenta and about 0.35 m in radius. The true mover positions are never read here.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import mujoco
import numpy as np

AZIMUTHS, ELEVATIONS = 72, 13
RAYS = np.array([[math.cos(e)*math.cos(a), math.cos(e)*math.sin(a), math.sin(e)] for a in np.linspace(-math.pi, math.pi, AZIMUTHS, endpoint=False) for e in np.arange(-6, 7)*.14])
MAX_RANGE, OBJECT_RADIUS = 12., .35
POLICY_RAYS = np.array([3*i*ELEVATIONS+j for i in range(24) for j in (3, 6, 9)])   # the 24 x 3 rays the policies know
_PHYSICS = np.array([0, 0, 0, 1, 0, 0], np.uint8)


@dataclass(frozen=True)
class Noise:
    lidar_std: float = .03
    lidar_dropout: float = .02
    position_std: tuple = (.10, .10, .05)     # slowly drifting error
    drift_s: float = 20.
    velocity_std: float = .05
    pixel_std: float = .02


QUIET = Noise(0., 0., (0., 0., 0.), 20., 0., 0.)


class StateEstimate:
    """True state plus a first-order Gauss-Markov position error and white velocity noise."""
    def __init__(self, noise, rng, dt):
        self.n = noise; self.rng = rng; self.keep = math.exp(-dt/noise.drift_s); self.std = np.array(noise.position_std); self.error = rng.normal(0, 1, 3)*self.std

    def __call__(self, p, v):
        self.error = self.keep*self.error+math.sqrt(1-self.keep**2)*self.std*self.rng.normal(0, 1, 3)
        return p+self.error, v+self.n.velocity_std*self.rng.normal(0, 1, 3)


def scan(model, data, body, noise, rng):
    n = len(RAYS); ids = np.full(n, -1, np.int32); dist = np.zeros(n)
    mujoco.mj_multiRay(model, data, data.xpos[body].copy(), RAYS.ravel(), _PHYSICS, 1, body, ids, dist, None, n, mujoco.mjMAXVAL)   # ids are discarded. A cutoff of MAX_RANGE wrongly drops large walls
    r = np.where((dist < 0) | (dist > MAX_RANGE), MAX_RANGE, dist); hit = r < MAX_RANGE
    if noise.lidar_std: r = np.where(hit, np.clip(r+rng.normal(0, noise.lidar_std, n), .02, MAX_RANGE), r)
    if noise.lidar_dropout: r = np.where(rng.random(n) < noise.lidar_dropout, MAX_RANGE, r)
    return r


class ForwardCamera:
    """RGB at 10 Hz from a gimbal that turns towards the travel direction at up to 90 degrees per second."""
    WIDTH, HEIGHT, FOVY = 320, 240, 70.
    MIN_PIXELS = 5

    def __init__(self, model, noise, rng):
        self.renderer = mujoco.Renderer(model, self.HEIGHT, self.WIDTH); self.camera = mujoco.MjvCamera(); self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE; self.camera.distance = .01
        self.option = mujoco.MjvOption(); self.option.geomgroup[:] = [0, 0, 1, 0, 0, 0]; self.noise = noise; self.rng = rng; self.yaw = None; self.focal = .5*self.HEIGHT/math.tan(math.radians(self.FOVY)/2); self.last = None; self.boxes = []

    def aim(self, direction, dt):
        want = math.atan2(direction[1], direction[0])
        if self.yaw is None: self.yaw = want
        turn = (want-self.yaw+math.pi) % (2*math.pi)-math.pi; self.yaw += float(np.clip(turn, -math.pi/2*dt, math.pi/2*dt))

    def image(self, data, p):
        f = np.array([math.cos(self.yaw), math.sin(self.yaw), 0]); self.camera.lookat[:] = p+.01*f; self.camera.azimuth = math.degrees(self.yaw); self.camera.elevation = 0
        self.renderer.update_scene(data, self.camera, self.option); rgb = np.zeros((self.HEIGHT, self.WIDTH, 3), np.uint8); self.renderer.render(out=rgb)
        if not rgb[::24, ::32].any(): raise RuntimeError('the camera returned no image')
        if self.noise.pixel_std: rgb = np.clip(rgb+self.rng.normal(0, 255*self.noise.pixel_std, rgb.shape), 0, 255).astype(np.uint8)
        self.last = rgb; return rgb

    def detect(self, rgb):
        """(unit direction, range, touches border, partly hidden) of each magenta blob. Range comes from apparent size."""
        x = rgb.astype(np.int16); r, g, b = x[..., 0], x[..., 1], x[..., 2]; m = (np.minimum(r, b)-g > 45) & (np.abs(r-b)*5 < 3*np.maximum(r, b)); todo = set(zip(*(q.tolist() for q in np.nonzero(m)))); out = []; self.boxes = []
        while todo:
            stack = [todo.pop()]; blob = []
            while stack:
                y, x = stack.pop(); blob.append((y, x))
                for q in ((y+1, x), (y-1, x), (y, x+1), (y, x-1)):
                    if q in todo: todo.remove(q); stack.append(q)
            if len(blob) < self.MIN_PIXELS: continue
            a = np.array(blob); (y0, x0), (y1, x1) = a.min(axis=0), a.max(axis=0); cy, cx = (y0+y1)/2, (x0+x1)/2; edge = y0 == 0 or x0 == 0 or y1 == self.HEIGHT-1 or x1 == self.WIDTH-1
            u, v = (cx+.5-self.WIDTH/2)/self.focal, (cy+.5-self.HEIGHT/2)/self.focal; c, s = math.cos(self.yaw), math.sin(self.yaw); d = np.array([c+s*u, s-c*u, -v]); size = np.linalg.norm(d); half = max(y1-y0+1, x1-x0+1)/2/self.focal/size
            rng = OBJECT_RADIUS/math.sin(min(half, 1.2)); w, h = x1-x0+1, y1-y0+1; out.append((d/size, rng, bool(edge), bool(max(w, h) > 1.35*min(w, h)+1))); self.boxes.append((int(x0), int(y0), int(x1), int(y1), rng))
        return out

    def close(self): self.renderer.close()


class Track:
    __slots__ = ('x', 'P', 'time', 'seen', 'born', 'hits', 'sources')

    def __init__(self, z, R, now, source):
        self.x = np.r_[z, 0, 0, 0]; self.P = np.zeros((6, 6)); self.P[:3, :3] = R; self.P[3:, 3:] = np.eye(3)*1.; self.time = self.seen = self.born = now; self.hits = 1; self.sources = {source: now}

    def predict(self, now, accel):
        dt = now-self.time
        if dt <= 0: return
        F = np.eye(6); F[:3, 3:] = np.eye(3)*dt; q = accel**2; Q = np.zeros((6, 6)); I = np.eye(3); Q[:3, :3] = I*dt**3/3; Q[:3, 3:] = Q[3:, :3] = I*dt**2/2; Q[3:, 3:] = I*dt
        self.x = F@self.x; self.P = F@self.P@F.T+q*Q; self.time = now

    def update(self, z, R, now, source):
        S = self.P[:3, :3]+R; K = np.linalg.solve(S, self.P[:3]).T; self.x = self.x+K@(z-self.x[:3]); self.P = self.P-K@self.P[:3]; self.P = (self.P+self.P.T)/2; self.seen = now; self.hits += 1; self.sources[source] = now


class FusionTracker:
    """One constant-velocity Kalman filter per object, updated by both sensors.

    Fusion is at measurement level: a LiDAR cluster and a camera detection of the same object
    correct the same state, each weighted by its own covariance. The camera is accurate across
    the line of sight and poor along it; the LiDAR cluster is about equally good in all directions.
    """
    GATE = 16.          # squared Mahalanobis distance
    TIMEOUT_S = 1.
    CONFIRM = 3

    def __init__(self, static_distance, accel=.4, tolerance=.4, repeat=4.):
        self.repeat = repeat  # consecutive scans hit the same spots, so their errors are not independent
        self.static_distance = static_distance; self.accel = accel; self.tolerance = tolerance; self.items = {}; self.next = 0; self.unmapped = np.zeros((0, 3))

    def clusters(self, origin, ranges):
        hit = np.flatnonzero(ranges < MAX_RANGE-.01); pts = origin+RAYS[hit]*ranges[hit, None]; self.unmapped = points = pts[(self.static_distance(pts) > self.tolerance)]; out = []; left = np.ones(len(points), bool)
        for i in range(len(points)):
            if not left[i]: continue
            group = np.zeros(len(points), bool); group[i] = True; front = [i]; left[i] = False
            while front:
                j = front.pop(); near = left & (((points-points[j])**2).sum(axis=1) < .36); left &= ~near; group |= near; front += np.flatnonzero(near).tolist()
            c = points[group].mean(axis=0); away = c-origin; d = np.linalg.norm(away)+1e-9; out.append(c+away/d*OBJECT_RADIUS*(.95 if group.sum() < 3 else .75))
        return out

    def step(self, now):
        for k in [k for k, t in self.items.items() if now-t.seen > self.TIMEOUT_S or (t.hits < self.CONFIRM and now-t.seen > .35)]: del self.items[k]
        for t in self.items.values(): t.predict(now, self.accel)

    def _associate(self, z, R, used):
        best, score = None, self.GATE
        for k, t in self.items.items():
            if k in used: continue
            e = z-t.x[:3]; m = float(e@np.linalg.solve(t.P[:3, :3]+R, e))
            if m < score: best, score = k, m
        return best

    def lidar(self, origin, ranges, now):
        used = set()
        for z in self.clusters(origin, ranges): self._apply(z, self._spread(z-origin, .10, .08, .03)*self.repeat, now, 'lidar', used)

    def camera(self, origin, detections, now):
        used = set()
        for d, rng, edge, partial in detections:
            if edge or rng > 10: continue
            self._apply(origin+d*rng, self._spread(d*rng, (.4 if partial else .10)*rng, .06, .012)*self.repeat, now, 'camera', used)

    @staticmethod
    def _spread(rel, along, base, per_m):
        """Covariance with one standard deviation along the line of sight and another across it."""
        n = np.linalg.norm(rel)+1e-9; d = rel/n; across = math.hypot(base, per_m*n); return np.eye(3)*across**2+np.outer(d, d)*(along**2-across**2)

    def _apply(self, z, R, now, source, used):
        k = self._associate(z, R, used)
        if k is None:
            if any(np.linalg.norm(z-t.x[:3]) < .8 for t in self.items.values()): return
            k = self.next; self.next += 1; self.items[k] = Track(z, R, now, source)
        else: self.items[k].update(z, R, now, source)
        used.add(k)

    def confirmed(self): return {k: t for k, t in self.items.items() if t.hits >= self.CONFIRM}
