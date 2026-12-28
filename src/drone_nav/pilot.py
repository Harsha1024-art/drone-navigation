"""Shared MuJoCo flight loop: sensing, tracking, safety hold, and route or policy control.

Defaults reproduce the original pilot. New behaviour is opt-in through constructor options.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np, mujoco
from .scenario import moving_obstacle_position
from .perception import ConstantVelocityTracker, SafetySupervisor
from .planning import LIDAR_RAYS, make_world
from .vehicle import VEHICLES

ROOT = Path(__file__).resolve().parents[2]
ACTIONS = np.asarray([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
START = np.array([-4., -3., 1.3]); GOAL = np.array([4.2, 3.9, 1.8]); GOAL_RADIUS = .38


class MujocoPilot:
    """policy_interval: ticks each policy action is held (1 = original).
    range_gate: ignore mover returns beyond the 5 m LiDAR limit. The original loop clipped the
      range but kept the identity, which placed far movers at 5 m.
    track_timeout_s: drop tracks not refreshed for this long (None = keep forever, original).
    perception: None uses simulator geometry IDs to label LiDAR returns (original, privileged).
      A dict of camera.SensorPerception options uses the ID-free sensor path instead.
    layout: a layout.Layout for a generated course; None is the original scene.
    static_avoid_radius: range at which pillars and walls start to push the vehicle away (movers: always 0.8 m).
    avoid_mode: 'push' is the original. 'slide' removes the part of the push that opposes the heading
      unless something is closer than 0.4 m, so an obstacle steers the vehicle but does not stop it.
    hold_gate: False disables only the predicted-conflict stop, for diagnosis.
    """
    def __init__(self, seed, fresh_check=True, scenario_family=0, vehicle='point_force', policy_interval=1,
                 range_gate=False, track_timeout_s=None, replanner=None, perception=None, layout=None,
                 static_avoid_radius=.8, avoid_mode='push', hold_gate=True):
        name = lambda kind, n: mujoco.mj_name2id(self.model, kind, n)
        body, geom = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM
        from .camera import SensorPerception, add_goal_camera
        xml = (ROOT/'models/uav_scene.xml').read_text(); self.layout = layout
        if layout is not None:
            if perception is not None: raise ValueError('the color-based sensor path only knows the original two obstacles')
            xml = layout.xml(xml)
        self.model = mujoco.MjModel.from_xml_string(add_goal_camera(xml) if perception is not None else xml)
        self.uav = name(body, 'uav')
        pairs = [('moving_obstacle', 'moving_body'), ('moving_obstacle_b', 'moving_body_b')] if layout is None else [(f'mover_{i}', f'mover_geom_{i}') for i in range(len(layout.movers))]
        self.moving_bodies = [name(body, b) for b, _ in pairs]; self.moving_geoms = [name(geom, g) for _, g in pairs]
        self.mocaps = [int(self.model.body_mocapid[b]) for b in self.moving_bodies]; self.mocap, self.mocap2 = (self.mocaps+[-1, -1])[:2]
        self.moving_radii = [float(self.model.geom_size[g, 0]) for g in self.moving_geoms]
        self.mass = float(self.model.body_mass[self.uav]); self.goal = GOAL.copy() if layout is None else np.asarray(layout.goal); self.rays = LIDAR_RAYS
        self.fresh_check = fresh_check; self.policy_interval = int(policy_interval)
        self.range_gate = range_gate; self.track_timeout_s = track_timeout_s; self.replanner = replanner
        if avoid_mode not in ('push', 'slide'): raise ValueError(avoid_mode)
        self.static_avoid_radius = static_avoid_radius; self.avoid_mode = avoid_mode; self.hold_gate = hold_gate
        self.vehicle = VEHICLES[vehicle](self.mass); self.policy = None; self.policy_kind = None
        self.reset(seed, scenario_family); self.sensors = SensorPerception(self.model, **perception) if perception is not None else None

    def reset(self, seed, scenario_family=0):
        self.seed = seed; self.scenario_family = int(scenario_family); self.data = mujoco.MjData(self.model)
        self.data.qpos[:3] = START if self.layout is None else self.layout.start; self.data.qpos[3:7] = [1, 0, 0, 0]; mujoco.mj_forward(self.model, self.data)
        self.tracker = ConstantVelocityTracker(); self.safety = SafetySupervisor(); self.vehicle.reset()
        self.route = None; self.route_index = 1; self.tick = 0; self._heading = None

    def set_route(self, path): self.route = [np.asarray(p, float) for p in path]; self.route_index = 1

    def set_policy(self, policy, kind): self.policy = policy; self.policy_kind = kind

    def place_movers(self):
        t = self.data.time
        for index, mocap in enumerate(self.mocaps):
            self.data.mocap_pos[mocap] = moving_obstacle_position(t, self.seed, index, self.scenario_family) if self.layout is None else self.layout.movers[index].at(t)
        mujoco.mj_forward(self.model, self.data)

    def lidar(self):
        origin = self.data.xpos[self.uav].copy(); n = len(self.rays); gids = np.full(n, -1, np.int32); dist = np.zeros(n)
        mujoco.mj_multiRay(self.model, self.data, origin, self.rays.ravel(), None, 1, self.uav, gids, dist, None, n, mujoco.mjMAXVAL)
        ranges = np.where(dist < 0, 5., np.minimum(dist, 5.))
        if self.range_gate: gids = np.where(dist > 5., -1, gids)
        return ranges, gids, origin

    def observation(self, ranges):
        p = self.data.xpos[self.uav]; v = self.data.qvel[:3]
        return np.r_[p/6., v/2., (self.goal-p)/10., ranges.reshape(24, 3).min(axis=1)/5.].astype(np.float32)

    def _policy_direction(self, ranges):
        if self._heading is None or self.tick % self.policy_interval == 0:
            obs = self.observation(ranges)
            action = self.policy.act(obs, eps=0) if self.policy_kind == 'dqn' else self.policy.act(obs, deterministic=True)
            self._heading = ACTIONS[action]
        return self._heading.copy()

    def _label_by_geometry_id(self, ranges, gids, origin):
        for geom, body in zip(self.moving_geoms, self.moving_bodies):
            hits = np.where(gids == geom)[0]
            if len(hits):
                points = origin+self.rays[hits]*ranges[hits, None]
                self.tracker.update([{'body_id': body, 'lidar_point': points.mean(axis=0)}], self.data.time)
        if self.track_timeout_s is not None:
            self.tracker.tracks = {k: t for k, t in self.tracker.tracks.items() if self.data.time-t['time'] <= self.track_timeout_s}

    def command(self, heading=None):
        p = self.data.xpos[self.uav].copy(); ranges, gids, origin = self.lidar()
        if self.sensors is not None: self.tracker.tracks = self.sensors.tracks(self, ranges, origin)
        else: self._label_by_geometry_id(ranges, gids, origin)
        if heading is not None: heading = np.asarray(heading, float).copy()
        elif self.policy is not None: heading = self._policy_direction(ranges)
        else:
            target = self.goal
            if self.route:
                while self.route_index < len(self.route)-1 and np.linalg.norm(p-self.route[self.route_index]) < .45: self.route_index += 1
                target = self.route[min(self.route_index, len(self.route)-1)]
            heading = (target-p)/(np.linalg.norm(target-p)+1e-9)
        near = ranges < .8 if self.static_avoid_radius == .8 else ranges < np.where(np.isin(gids, self.moving_geoms), .8, self.static_avoid_radius)
        if self.fresh_check and np.any(near):
            away = -self.rays[near].mean(axis=0)
            if self.avoid_mode == 'slide' and ranges.min() > .4: away = away-min(0., float(away@heading))*heading
            if np.linalg.norm(away) > 1e-6: heading = .45*heading+.85*away/np.linalg.norm(away)
        heading = heading/(np.linalg.norm(heading)+1e-9); target_vel = 1.15*heading
        hold = self.fresh_check and self.hold_gate and self.safety.should_hold(p, target_vel, self.tracker.tracks)
        if hold: target_vel = np.zeros(3)
        self.vehicle.apply(self.data, self.uav, target_vel, self.model.opt.timestep)
        return float(ranges.min()), bool(hold)

    def contacts(self):
        """Return (touching static geometry, touching a moving obstacle) for this tick."""
        static = moving = False
        for c in self.data.contact[:self.data.ncon]:
            if {int(c.geom1), int(c.geom2)} & set(self.moving_geoms): moving = True
            else: static = True
        return static, moving

    def advance(self, heading=None):
        """Run one 0.01 s control tick and return (position, clearance, hold)."""
        self.place_movers()
        if self.replanner is not None: self.replanner.maybe_replan(self, self.tick)
        clearance, hold = self.command(heading); mujoco.mj_step(self.model, self.data); self.tick += 1
        return self.data.xpos[self.uav].copy(), clearance, hold

    def world(self, centers, margin):
        return make_world(centers, margin) if self.layout is None else self.layout.world(centers, margin)

    def crashed(self, p): return not np.isfinite(p).all() or p[2] < .22

    def run(self, steps=2600, render=False):
        renderer = mujoco.Renderer(self.model, height=480, width=640) if render else None; frame = None
        trace = []; minimum = math.inf; collisions = static_steps = moving_steps = events = holds = 0; success = touching = False
        for i in range(steps):
            p, clearance, hold = self.advance(); minimum = min(minimum, clearance); holds += int(hold)
            if i % 10 == 0: trace.append(p.copy())
            if renderer and i % 20 == 0: renderer.update_scene(self.data, camera='overview'); frame = renderer.render()
            if np.linalg.norm(p-self.goal) < GOAL_RADIUS: success = True; break
            static, moving = self.contacts(); contact = static or moving
            collisions += contact; static_steps += static; moving_steps += moving; events += contact and not touching; touching = contact
            if self.crashed(p): break
        if renderer: renderer.close()
        if self.sensors is not None: self.sensors.close()
        length = sum(np.linalg.norm(b-a) for a, b in zip(trace, trace[1:]))
        result = {'scenario_family': self.scenario_family, 'seed': self.seed, 'success': success, 'steps': i+1, 'sim_time_s': float(self.data.time),
                  'path_length_m': float(length), 'minimum_lidar_range_m': minimum, 'collision_steps': int(collisions), 'safety_hold_steps': holds,
                  'final_position_m': self.data.xpos[self.uav].tolist(), 'goal_m': self.goal.tolist(), 'fresh_precommand_check': self.fresh_check,
                  'controller': 'policy' if self.policy is not None else ('route' if self.route else 'goal'),
                  'static_contact_steps': int(static_steps), 'moving_contact_steps': int(moving_steps), 'contact_events': int(events), 'vehicle': self.vehicle.name}
        last = np.asarray(trace[-50:]); result['last_5s_extent_m'] = float(np.linalg.norm(np.ptp(last, axis=0)))
        if self.replanner is not None: result.update(self.replanner.summary())
        return result, frame


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seed', type=int, default=7); ap.add_argument('--scenario-family', type=int, choices=(0, 1, 2), default=0)
    ap.add_argument('--steps', type=int, default=2600); ap.add_argument('--render', action='store_true'); ap.add_argument('--disable-fresh-check', action='store_true')
    ap.add_argument('--vehicle', choices=sorted(VEHICLES), default='point_force'); ap.add_argument('--output', default='results/pilot_demo.json'); a = ap.parse_args()
    result, frame = MujocoPilot(a.seed, not a.disable_fresh_check, a.scenario_family, vehicle=a.vehicle).run(a.steps, a.render)
    out = ROOT/a.output; out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(result, indent=2)+'\n')
    if frame is not None:
        from PIL import Image; Image.fromarray(frame).save(out.with_suffix('.png'))
    print(json.dumps(result, indent=2)); return 0 if result['success'] else 2


if __name__ == '__main__': raise SystemExit(main())
