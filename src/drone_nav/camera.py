"""Localization of the moving obstacles without simulator geometry IDs.

Taken from the image: which pixels have an obstacle's hue, and the outline they form.
Assumed as calibration: camera intrinsics, exact camera pose, each obstacle's paint hue, and
its true radius (range comes from apparent size). LiDAR returns carry no identity here; the
known static map (pillars, walls, floor) removes static returns. Nothing in this file reads
mocap positions, segmentation renders, or LiDAR geom IDs.
"""
from __future__ import annotations
import math
import mujoco
import numpy as np
from .planning import CollisionWorld, STATIC_OBSTACLES, MOVING_RADII

ONBOARD = 'goal_camera'
HUES_DEG = (33.3, 279.)          # orange and purple paint, from the scene file's rgba values
WIDTH, HEIGHT, FOVY = 640, 480, 90.


def add_goal_camera(xml):
    """Insert an onboard camera yawed 40 degrees, towards the goal.

    The original front_camera looks along -x, away from travel. It is left unchanged.
    """
    c, s = math.cos(math.radians(40)), math.sin(math.radians(40))
    camera = f'<camera name="{ONBOARD}" pos="{.24*c:.4f} {.24*s:.4f} 0.04" xyaxes="{s:.6f} {-c:.6f} 0 0 0 1" fovy="{FOVY}"/>'
    marker = '<camera name="front_camera"'; assert marker in xml
    return xml.replace(marker, camera+marker)


def hue_mask(rgb, hue, tolerance=9., min_saturation=.35, min_value=.10):
    r, g, b = np.moveaxis(rgb.astype(np.float32)/255, 2, 0); hi = np.maximum(np.maximum(r, g), b)
    span = hi-np.minimum(np.minimum(r, g), b); safe = np.where(span > 0, span, 1)
    h = np.where(hi == r, ((g-b)/safe) % 6, np.where(hi == g, (b-r)/safe+2, (r-g)/safe+4))*60
    return (hi > min_value) & (span > min_saturation*hi) & (np.abs((h-hue+180) % 360-180) < tolerance)


def box_sum(x, k):
    """Sum over a k by k window centered on each pixel, zero outside the array."""
    r = k//2; c = np.pad(x.astype(np.float64), ((r+1, r), (r+1, r))+((0, 0),)*(x.ndim-2)).cumsum(axis=0).cumsum(axis=1)
    return c[k:, k:]-c[:-k, k:]-c[k:, :-k]+c[:-k, :-k]


def block_mean(rgb, k=4):
    h, w = rgb.shape[:2]; return rgb.reshape(h//k, k, w//k, k, 3).astype(np.float32).mean(axis=(1, 3))


def obstacle_mask(rgb, coarse, hue, k=4):
    """Find the hue's main blob on the k-times smaller image, then refine it at full size nearby."""
    live = np.pad(hue_mask(coarse, hue), 1); todo = live.copy(); best = []
    while todo.any():
        stack = [tuple(np.argwhere(todo)[0])]; todo[stack[0]] = False; blob = []
        while stack:
            y, x = stack.pop(); blob.append((y-1, x-1))
            for q in ((y+1, x), (y-1, x), (y, x+1), (y, x-1), (y+1, x+1), (y-1, x-1), (y+1, x-1), (y-1, x+1)):
                if todo[q]: todo[q] = False; stack.append(q)
        if len(blob) > len(best): best = blob
    out = np.zeros(rgb.shape[:2], bool)
    if not best: return out
    b = np.array(best); (y0, x0), (y1, x1) = np.maximum(b.min(axis=0)-3, 0)*k, (b.max(axis=0)+4)*k
    patch = rgb[y0:y1, x0:x1]; near = np.zeros(coarse.shape[:2], bool); near[b[:, 0], b[:, 1]] = True; near = box_sum(near, 3) > 0
    weight = box_sum(np.ones(patch.shape[:2]), 3)[..., None]; mask = box_sum(hue_mask(box_sum(patch, 3)/weight, hue), 5) >= 13
    out[y0:y1, x0:x1] = mask & np.kron(near, np.ones((k, k), bool))[y0:y1, x0:x1]; return out


class CalibratedCamera:
    """Pixel-to-ray geometry plus sphere localization from the outline cone."""
    def __init__(self, width=WIDTH, height=HEIGHT, fovy=FOVY):
        self.width, self.height = width, height; self.focal = .5*height/math.tan(math.radians(fovy)/2)

    def rays(self, xx, yy):
        """Unit rays in the MuJoCo camera frame: x right, y up, looking along -z."""
        r = np.column_stack([(xx+.5-self.width/2)/self.focal, -(yy+.5-self.height/2)/self.focal, -np.ones(len(xx))])
        return r/np.linalg.norm(r, axis=1, keepdims=True)

    def localize(self, mask, radius, rng, min_pixels=25, min_coverage=7):
        """Fit the tangent cone of a sphere to a mask outline. Returns a camera-frame center or None.

        Outline rays b satisfy b.n = 1 with n = axis/cos(half angle). RANSAC on that linear
        equation rejects outline pixels created by an occluder or the image border.
        """
        if mask.sum() < min_pixels: return None
        m = np.pad(mask, 1); core = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
        yy, xx = np.where(mask & ~core); inside = (xx > 0) & (xx < self.width-1) & (yy > 0) & (yy < self.height-1)
        xx, yy = xx[inside], yy[inside]
        if len(xx) < 12: return None
        b = self.rays(xx, yy); trips = b[rng.integers(len(b), size=(80, 3))]; good = np.abs(np.linalg.det(trips)) > 1e-7
        if not good.any(): return None
        n = np.linalg.solve(trips[good], np.ones((good.sum(), 3, 1)))[..., 0]; size = np.linalg.norm(n, axis=1); n = n[size > 1.00001]
        if not len(n): return None
        def error(n): size = np.linalg.norm(n, axis=-1, keepdims=True); return np.abs(np.arccos(np.clip(n@b.T/size, -1, 1))-np.arccos(1/size))
        tol = 1.2/self.focal; best = n[np.argmax((error(n) < tol).sum(axis=1))]; keep = error(best[None])[0] < tol
        if keep.sum() < max(10, .3*len(b)): return None
        n = np.linalg.lstsq(b[keep], np.ones(keep.sum()), rcond=None)[0]; size = np.linalg.norm(n)
        if size <= 1.00001: return None
        # Refuse short arcs: a partly hidden sphere should give a miss, not a confident wrong range.
        axis = n/size; side = np.cross(axis, [0, 1., 0]); side /= np.linalg.norm(side); up = np.cross(side, axis)
        angle = np.arctan2(b[keep]@up, b[keep]@side); covered = len(np.unique(((angle+math.pi)/(2*math.pi)*12).astype(int) % 12))
        if covered < min_coverage: return None
        # Outline pixels lie inside the sphere image, so the edge is about half a pixel further out.
        half = math.acos(1/size)+.5/self.focal; distance = radius/math.sin(half)
        return None if distance > 14 else n/size*distance


class ImageDetector:
    """Renders RGB from one camera and returns world-frame centers, one or none per obstacle."""
    def __init__(self, model, camera=ONBOARD, seed=0, noise_std=0., gain=1., miss_rate=0.):
        self.model = model; self.camera = camera; self.id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        self.geometry = CalibratedCamera(fovy=float(model.cam_fovy[self.id])); self.renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
        self.rng = np.random.default_rng(seed); self.noise_std = noise_std; self.gain = gain; self.miss_rate = miss_rate

    def image(self, data):
        self.renderer.update_scene(data, camera=self.camera); return self.degrade(self.renderer.render())

    def degrade(self, rgb):
        """Apply the configured brightness gain and pixel noise."""
        if self.noise_std or self.gain != 1: rgb = np.clip(rgb*self.gain+self.rng.normal(0, 255*self.noise_std, rgb.shape), 0, 255).astype(np.uint8)
        return rgb

    def detect(self, data, rgb=None):
        rgb = self.image(data) if rgb is None else self.degrade(rgb)
        coarse = block_mean(rgb); pos = data.cam_xpos[self.id]; R = data.cam_xmat[self.id].reshape(3, 3); out = []
        for hue, radius in zip(HUES_DEG, MOVING_RADII):
            c = None if self.rng.random() < self.miss_rate else self.geometry.localize(obstacle_mask(rgb, coarse, hue), radius, self.rng)
            out.append(None if c is None else pos+R@c)
        return out

    def close(self): self.renderer.close()


class SensorTracker:
    """Constant-velocity Kalman tracks from unlabeled LiDAR clusters and camera detections.

    A detection joins the nearest predicted track inside the gate, or starts a new one.
    """
    def __init__(self, gate=.9, timeout_s=1., accel=1.5, lidar_std=.12, camera_std=.08, dropout=0., seed=0):
        self.static = CollisionWorld(STATIC_OBSTACLES); self.gate = gate; self.timeout = timeout_s; self.accel = accel
        self.lidar_std = lidar_std; self.camera_std = camera_std; self.dropout = dropout; self.rng = np.random.default_rng(seed); self.items = {}; self.next = 0

    def lidar_centers(self, origin, ranges, rays):
        mean_radius = float(np.mean(MOVING_RADII))
        moving = (ranges < 4.99) & (ranges < self.static.ray_ranges(origin, rays)-.12)
        if self.dropout: moving &= self.rng.random(len(ranges)) >= self.dropout
        points = list(origin+rays[moving]*ranges[moving, None]); centers = []
        while points:
            group = [points.pop()]; grew = True
            while grew:
                near = [i for i, p in enumerate(points) if min(np.linalg.norm(p-q) for q in group) < .55]; grew = bool(near)
                for i in reversed(near): group.append(points.pop(i))
            mean = np.mean(group, axis=0); away = mean-origin
            centers.append(mean+.8*mean_radius*away/np.linalg.norm(away))
        return centers

    def predict(self, now):
        for k in [k for k, t in self.items.items() if now-t['seen'] > self.timeout]: del self.items[k]
        for t in self.items.values():
            dt = now-t['time']
            if dt <= 0: continue
            F = np.array([[1, dt], [0, 1]]); t['x'] = F@t['x']; q = self.accel**2
            t['P'] = F@t['P']@F.T+q*np.array([[dt**3/3, dt**2/2], [dt**2/2, dt]]); t['time'] = now

    def update(self, detections, std, now):
        used = set()
        for z in detections:
            free = [k for k in self.items if k not in used]
            k = min(free, key=lambda k: np.linalg.norm(self.items[k]['x'][0]-z), default=None)
            if k is None or np.linalg.norm(self.items[k]['x'][0]-z) > self.gate:
                k = self.next; self.next += 1; self.items[k] = {'x': np.stack([z, np.zeros(3)]), 'P': np.diag([std**2, 1.]), 'time': now, 'seen': now}
            else:
                t = self.items[k]; K = t['P'][:, 0]/(t['P'][0, 0]+std**2); t['x'] = t['x']+K[:, None]*(z-t['x'][0])
                t['P'] = t['P']-np.outer(K, t['P'][0]); t['seen'] = now
            used.add(k)

    def surface_tracks(self, origin):
        """Tracks in the safety gate's format, which expects the near surface and not the center."""
        out = {}
        for k, t in self.items.items():
            away = t['x'][0]-origin; out[k] = {'position': t['x'][0]-.8*np.mean(MOVING_RADII)*away/(np.linalg.norm(away)+1e-9), 'velocity': t['x'][1], 'time': t['seen']}
        return out


class SensorPerception:
    """Replaces geometry-ID association inside MujocoPilot. The camera runs at 10 Hz."""
    def __init__(self, model, use_camera=True, seed=0, miss_rate=0., noise_std=0., lidar_dropout=0., camera_period=10):
        self.detector = ImageDetector(model, seed=seed, miss_rate=miss_rate, noise_std=noise_std) if use_camera else None
        self.tracker = SensorTracker(dropout=lidar_dropout, seed=seed+1); self.camera_period = camera_period

    def tracks(self, sim, ranges, origin):
        now = sim.data.time; self.tracker.predict(now)
        self.tracker.update(self.tracker.lidar_centers(origin, ranges, sim.rays), self.tracker.lidar_std, now)
        if self.detector and sim.tick % self.camera_period == 0:
            self.tracker.update([z for z in self.detector.detect(sim.data) if z is not None], self.tracker.camera_std, now)
        return self.tracker.surface_tracks(origin)

    def close(self):
        if self.detector: self.detector.close()
