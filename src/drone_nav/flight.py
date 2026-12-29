"""The integrated navigation system: sense, track, predict, plan, check, fly, and watch the battery.

One loop serves every method and both vehicle models. Physics runs at 100 Hz, sensing and
decisions at 20 Hz, the camera at 10 Hz, replanning at 1 Hz. The navigation side sees only
sensing.py outputs, the static map and the goal list. True positions are read only to run the
physics and to score the flight (methods whose names start with score_).
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import math, time
import mujoco
import numpy as np
from .apf import PotentialField
from .city import mission as load_mission
from .energy import BATTERY_J, HOVER_W, Battery, power
from .looks import mission_looks
from .numpy_rl import DQN, PPO
from .planning import AStar3D, PPOGuidedRRTStar, RRT3D, RRTStar3D
from .replanning import length
from .safety import BODY, VelocityShield
from .scene import mission_xml
from .sensing import MAX_RANGE, OBJECT_RADIUS, POLICY_RAYS, QUIET, RAYS, ForwardCamera, FusionTracker, Noise, StateEstimate, scan
from .vehicle import VEHICLES

METHODS = ('APF', 'A*', 'RRT', 'RRT*', 'DQN', 'PPO', 'PPO-guided RRT*')
PLANNERS = ('A*', 'RRT', 'RRT*', 'PPO-guided RRT*')
ACTIONS = PPOGuidedRRTStar.ACTIONS
DEGRADED = Noise(.09, .25, (.30, .30, .15), 20., .15, .06)
SPEEDS = (1.15, 1.5, 2.)           # allowed cruise speeds for the battery logic, m/s
DT, DECIDE, CAMERA, REPLAN = .01, 5, 10, 100       # seconds; the rest in physics ticks
OUTCOMES = ('completed', 'completed_with_contact', 'timeout', 'ground_crash', 'battery_depleted', 'landed_low_battery', 'landed_after_contact', 'landed_by_operator')


@dataclass(frozen=True)
class Config:
    method: str = 'RRT*'
    vehicle: str = 'quadrotor'
    sensors: str = 'fusion'          # fusion, lidar, camera, or truth (privileged, for comparison only)
    noisy: bool = True
    degraded: bool = False           # 3x sensor and position error, 25% LiDAR dropout
    predict: bool = True             # False: planner and shield treat tracked objects as standing still
    shield: bool = True
    speed: float = 1.15
    margins: tuple = (.65, .45, .28) # tried in order
    rrt_iterations: int = 2500
    rrt_star_iterations: int = 1000
    hybrid_iterations: int = 1000
    guidance: str = 'ppo'            # ppo or uniform
    dqn_model: str = 'models/dqn_v5.npz'
    ppo_model: str = 'models/ppo_v5.npz'
    goal_radius: float = .5
    apf_gain: float = .05
    apf_reach: float = 1.
    wind_n: float = 0.               # peak horizontal force in newtons; gusts swing between 20% and 100% of it. The navigator is not told
    battery_j: float = BATTERY_J
    battery_guard: bool = True
    time_factor: float = 3.


def local_observation(p, v, goal, ranges, z_limits):
    """33 values with no absolute position, so one policy can serve maps of any size.

    ranges: the 24 azimuths x 3 elevations of LIDAR_RAYS, clipped to 5 m.
    """
    rel = goal-p; d = np.linalg.norm(rel); rel = rel*min(1., 8./(d+1e-9)); z = (p[2]-z_limits[0])/2
    return np.r_[min(z, 1.5), min((z_limits[1]-p[2])/2, 1.5), min(d, 30.)/30, v/2., rel/8., np.minimum(ranges, 5.).reshape(24, 3).min(axis=1)/5.].astype(np.float32)


class LocalGuidedRRTStar(PPOGuidedRRTStar):
    """PPO-guided RRT* whose policy reads local_observation at every expanded node."""
    z_limits = (0., 6.)
    def _observation(self, p, goal): return local_observation(p, np.zeros(3), goal, self.world.ray_ranges(p), self.z_limits)


_agents = {}
def _agent(cls, path):
    if path not in _agents:
        from .pilot import ROOT
        _agents[path] = cls.load(ROOT/path)
    return _agents[path]


class Navigator:
    """Turns estimates into a requested heading. Holds no simulator handle."""
    def __init__(self, mission, cfg, seed):
        self.m = mission; self.cfg = cfg; self.seed = seed; self.kind = cfg.method; self.city = mission.kind == 'city'; self.goal_index = 0
        self.route = []; self.route_index = 1; self.route_margin = None; self.margins = []; self.plan_times = []; self.plan_failures = self.adopted = 0; self.apf = PotentialField(cfg.apf_gain, cfg.apf_reach); self.held = None; self.z_limits = mission.bounds[2]
        self.agent = _agent(DQN, cfg.dqn_model) if self.kind == 'DQN' else _agent(PPO, cfg.ppo_model) if self.kind == 'PPO' or (self.kind == 'PPO-guided RRT*' and cfg.guidance == 'ppo') else None

    @property
    def goal(self): return np.asarray(self.m.goals[self.goal_index])

    def planner(self, world, seed):
        c = self.cfg; step, near = (1.5, 3.) if self.city else (.65, 1.25)
        if self.kind == 'A*': return AStar3D(world, spacing=1. if self.city else .5)
        if self.kind == 'RRT': return RRT3D(world, seed, c.rrt_iterations, step)
        if self.kind == 'RRT*': return RRTStar3D(world, seed, c.rrt_star_iterations, step, near)
        g = LocalGuidedRRTStar(world, self.agent, seed, c.hybrid_iterations, step, near, ray_model='analytic'); g.z_limits = self.z_limits; return g

    def replan(self, p, tracks):
        """Search from the estimated position around the map and the predicted object positions."""
        started = time.perf_counter(); route = []; p = np.array([*p[:2], np.clip(p[2], self.z_limits[0]+.05, self.z_limits[1]-.05)]); near = [(q, u) for q, u in tracks if np.linalg.norm(q-p) < 9]
        spheres = [(q+u*h, OBJECT_RADIUS) for q, u in near for h in ((0., .75, 1.5) if self.cfg.predict and np.linalg.norm(u) > .15 else (0.,))]; count = len(self.plan_times)
        for margin in self.cfg.margins:
            world = self.m.world(spheres, margin)
            if not world.free(p) or not world.free(self.goal): continue
            route = self.planner(world, self.seed*1000+count+1).plan(p, self.goal)
            if route: break
        self.plan_times.append(time.perf_counter()-started)
        if not route: self.plan_failures += 1; return False
        if self.route:
            rest = [p]+self.route[self.route_index:]
            if margin <= self.route_margin+1e-9 and world.route_free(rest) and length(route) > .9*length(rest): return False
        self.route = [np.asarray(q, float) for q in route]; self.route_index = 1; self.route_margin = margin; self.margins.append(margin); self.adopted += 1; return True

    def remaining(self, p):
        """Flight distance still to go: along the route, then straight between later goals."""
        legs = [p]+(self.route[self.route_index:] if self.route else [self.goal])+[np.asarray(g) for g in self.m.goals[self.goal_index+1:]]
        return length([np.asarray(q) for q in legs])

    def heading(self, p, v, ranges, static_points, tracks, tick):
        if self.kind == 'APF': return self.apf.heading(p, self.goal, static_points, tracks)
        if self.kind in ('DQN', 'PPO'):
            if self.held is None or tick % 10 == 0:
                obs = local_observation(p, v, self.goal, ranges[POLICY_RAYS], self.z_limits); self.held = ACTIONS[self.agent.act(obs, eps=0) if self.kind == 'DQN' else self.agent.act(obs, deterministic=True)]
            return self.held
        if not self.route: return np.zeros(3)
        while self.route_index < len(self.route)-1 and np.linalg.norm(p-self.route[self.route_index]) < .45: self.route_index += 1
        d = self.route[min(self.route_index, len(self.route)-1)]-p; return d/(np.linalg.norm(d)+1e-9)


class Flight:
    def __init__(self, mission, cfg=Config(), seed=0, label=None, looks=None, record=False, keep_camera=False):
        self.mission = mission; self.cfg = cfg; self.label = label or mission.map_name or mission.kind; self.model = mujoco.MjModel.from_xml_string(mission_xml(mission, looks), looks[2] if looks else {}); self.data = mujoco.MjData(self.model); name = lambda k, n: mujoco.mj_name2id(self.model, k, n); body = mujoco.mjtObj.mjOBJ_BODY
        self.uav = name(body, 'uav'); self.mocaps = [int(self.model.body_mocapid[name(body, f'mover_{i}')]) for i in range(len(mission.movers))]; self.mover_geoms = {name(mujoco.mjtObj.mjOBJ_GEOM, f'mover_geom_{i}') for i in range(len(mission.movers))}
        self.rng = np.random.default_rng([seed, mission.seed, 41]); self.noise = DEGRADED if cfg.degraded else Noise() if cfg.noisy else QUIET; angle = np.random.default_rng([mission.seed, 8]).uniform(0, 2*math.pi); self.wind = cfg.wind_n*np.array([math.cos(angle), math.sin(angle), 0.]); self.estimate = StateEstimate(self.noise, self.rng, DT*DECIDE); self.vehicle = VEHICLES[cfg.vehicle](1.); self.vehicle.reset()
        self.nav = Navigator(mission, cfg, mission.seed); self.tracker = FusionTracker(mission.static_distance); self.camera = ForwardCamera(self.model, self.noise, self.rng) if cfg.sensors in ('fusion', 'camera') or keep_camera else None
        self.shield = VelocityShield(); self.battery = Battery(cfg.battery_j); self.data.qpos[:3] = mission.start; self.data.qpos[3:7] = [1, 0, 0, 0]; self.place_movers()
        self.tick = 0; self.mode = 'mission'; self.landing_reason = 'low battery'; self.speed = cfg.speed; self.events = []; self.log_rows = [] if record else None; self.target = np.zeros(3); self.p = np.array(mission.start); self.v = np.zeros(3); self.ranges = np.full(len(RAYS), MAX_RANGE); self.tracks = []; self.intervening = False; self.static_points = np.zeros((0, 3)); self.landing_spot = None
        self.path = [self.p.copy()]; self.travel = 0.; self.contact_steps = self.contact_events = self.static_events = self.mover_events = 0; self.touching = False; self.clear_static = self.clear_mover = math.inf; self.decide_times = []; self.outcome = None; self.reached = 0; self.leg_times = []; self.power_w = HOVER_W
        self.limit_s = cfg.time_factor*mission.reference_m/1.15+20; self.note('launched', f'{cfg.method}, {cfg.vehicle}, {len(mission.goals)} goal(s)')

    @property
    def time(self): return self.tick*DT

    def note(self, kind, text): self.events.append({'t': round(self.time, 2) if hasattr(self, 'tick') else 0., 'kind': kind, 'text': text})

    def place_movers(self):
        for i, m in zip(self.mocaps, self.mission.movers): self.data.mocap_pos[i] = m.at(self.data.time)
        mujoco.mj_forward(self.model, self.data)

    # -- sensing and decisions -------------------------------------------------------------
    def sense(self):
        self.p, self.v = self.estimate(self.data.xpos[self.uav].copy(), self.data.qvel[:3].copy()); self.ranges = scan(self.model, self.data, self.uav, self.noise, self.rng); now = self.time
        if self.cfg.sensors == 'truth':
            hit = self.ranges < MAX_RANGE-.01; self.static_points = self.p+RAYS[hit]*self.ranges[hit, None]; self.static_points = self.static_points[self.mission.static_distance(self.static_points) < .4]
            self.tracks = [(m.at(now)+self.p-self.data.xpos[self.uav], (m.at(now+.01)-m.at(now-.01))/.02) for m in self.mission.movers if np.linalg.norm(m.at(now)-self.data.xpos[self.uav]) < 10]; return
        self.tracker.step(now)
        if self.cfg.sensors in ('fusion', 'lidar'): self.tracker.lidar(self.p, self.ranges, now)
        if self.camera is not None and self.tick % CAMERA == 0:
            self.camera.aim(self.nav.goal-self.p if np.linalg.norm(self.v[:2]) < .3 else self.v, DT*CAMERA); found = self.camera.detect(self.camera.image(self.data, self.data.xpos[self.uav]))
            if self.cfg.sensors != 'lidar': self.tracker.camera(self.p, found, now)
        hit = self.ranges < MAX_RANGE-.01; pts = self.p+RAYS[hit]*self.ranges[hit, None]; self.static_points = pts[self.mission.static_distance(pts) < self.tracker.tolerance]
        self.tracks = [(t.x[:3].copy(), t.x[3:].copy()) for t in self.tracker.confirmed().values()]

    def decide(self):
        started = time.perf_counter(); self.sense(); z = self.nav.z_limits; limits = (z[0]-.8 if self.mission.kind == 'city' else z[0]+.1, z[1]+.5)
        if self.mode == 'landing': wanted, limits = self.landing_velocity(), (-9., z[1]+.5)
        else:
            if self.nav.kind in PLANNERS and self.tick % REPLAN == 0 and self.nav.replan(self.p, self.tracks) and self.nav.adopted > 1: self.note('replanned', f'new route, {length(self.nav.route):.0f} m')
            wanted = self.speed*self.nav.heading(self.p, self.v, self.ranges, self.static_points, self.tracks, self.tick)
            left = np.linalg.norm(self.nav.goal-self.p)
            if self.speed > 1.4: wanted = wanted*min(1., max(.4, left/2.))
            if self.cfg.battery_guard and self.tick % 100 == 0: self.check_battery()
        if self.cfg.shield:
            self.target, now = self.shield(self.p, self.v, wanted, self.speed, self.static_points if self.mode != 'landing' else self.static_points[self.static_points[:, 2] > .4], self.tracks, limits, self.cfg.predict)
            if now and not self.intervening and self.tracks and min(np.linalg.norm(q-self.p) for q, _ in self.tracks) < 3: self.note('avoiding', 'steering around a tracked object')
            self.intervening = now
        else: self.target = wanted
        self.decide_times.append(time.perf_counter()-started)

    def abort(self, reason='operator'):
        """Stop the mission and land nearby."""
        if self.outcome or self.mode == 'landing': return
        self.mode = 'landing'; self.landing_reason = reason; self.landing_spot = self.pick_spot(); self.note('operator stop', 'the operator ended the mission: landing')

    def check_battery(self):
        """Once a second: if the rest of the mission does not fit in the battery at this speed, fly
        faster (hover power dominates, so energy per metre falls with speed); if it does not fit at
        any allowed speed, land while there is still energy to do so."""
        usable = self.battery.left-.03*self.battery.capacity; need = lambda u: self.nav.remaining(self.p)*1.2/u*HOVER_W*1.05
        if need(self.speed) <= usable: return
        for u in SPEEDS:
            if u > self.speed and need(u) <= usable: self.speed = u; self.note('saving energy', f'{self.battery.left/1000:.1f} kJ left: speeding up to {u} m/s'); return
        if self.speed < SPEEDS[-1] and need(SPEEDS[-1]) <= 1.15*usable: self.speed = SPEEDS[-1]; self.note('saving energy', f'{self.battery.left/1000:.1f} kJ left: speeding up to {self.speed} m/s, may still have to land early'); return
        if need(self.speed) > 1.15*usable: self.mode = 'landing'; self.landing_spot = self.pick_spot(); self.note('low battery', f'{self.battery.left/1000:.1f} kJ left, about {need(self.speed)/1000:.1f} kJ needed: landing')

    def pick_spot(self):
        """Nearest place at ground level with 1 m of mapped clearance, reachable straight at the current height."""
        p = self.p; g = np.stack(np.meshgrid(np.arange(-8, 8.1), np.arange(-8, 8.1)), -1).reshape(-1, 2); g = g[np.argsort((g**2).sum(axis=1))]; w = self.mission.world((), .5)
        for d in g:
            low = np.r_[p[:2]+d, 1.]; high = np.r_[p[:2]+d, p[2]]
            if self.mission.static_distance(low[None])[0] >= .99 and self.mission.static_distance(np.linspace(low, high, 12)).min() > .8 and self.mission.static_distance(np.linspace(p, high, 16)).min() > .4: return p[:2]+d
        return p[:2].copy()

    def landing_velocity(self):
        off = self.landing_spot-self.p[:2]; d = np.linalg.norm(off); side = off/(d+1e-9)*min(1., d); return np.r_[side, -.6 if d < .5 and self.p[2] > 1 else -.35 if d < .5 else 0.]

    # -- physics and scoring ---------------------------------------------------------------
    def step(self):
        """Advance one 0.01 s physics tick. Returns False once the flight is over."""
        if self.outcome: return False
        self.place_movers()
        if self.tick % DECIDE == 0: self.decide()
        if self.battery.empty: self.data.xfrc_applied[self.uav] = 0; self.power_w = 0.
        else:
            self.vehicle.apply(self.data, self.uav, self.target, DT)
            rotors = self.vehicle.rotors if hasattr(self.vehicle, 'rotors') else np.full(4, np.linalg.norm(self.data.xfrc_applied[self.uav, :3])/4); self.power_w = power(rotors, float(self.data.qvel[2])); self.battery.draw(self.power_w, DT)
        if self.cfg.wind_n: self.data.xfrc_applied[self.uav, :3] += self.wind*(.75+.25*math.sin(2*math.pi*self.time/3.7)*math.sin(2*math.pi*self.time/1.3)*2)/1.25
        mujoco.mj_step(self.model, self.data); self.tick += 1; self.score_tick(); return self.outcome is None

    def score_tick(self):
        p = self.data.xpos[self.uav].copy(); static = moving = False; ground = False
        for c in self.data.contact[:self.data.ncon]:
            pair = {int(c.geom1), int(c.geom2)}
            if pair & self.mover_geoms: moving = True
            elif mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)) == 'ground': ground = True
            else: static = True
        touch = static or moving; self.contact_steps += touch
        if touch and not self.touching: self.contact_events += 1; self.mover_events += moving; self.static_events += static; self.note('contact', 'touched a moving object' if moving else 'touched a building, tree or wall')
        self.touching = touch
        if self.tick % 5 == 0:
            self.travel += float(np.linalg.norm(p-self.path[-1])); self.path.append(p); low = self.mode == 'landing' or self.battery.empty; walls = p[None]
            d = self.mission.static_distance(walls)[0]
            if not low: self.clear_static = min(self.clear_static, float(d)-BODY)
            for m in self.mission.movers: self.clear_mover = min(self.clear_mover, float(np.linalg.norm(m.at(self.data.time)-p))-m.radius-BODY)
            if self.log_rows is not None and self.tick % 10 == 0: self.log_rows.append(self.telemetry(p))
        if ground or p[2] < .22 or not np.isfinite(p).all():
            if self.battery.empty: self.finish('battery_depleted', 'battery ran out in the air')
            elif self.mode == 'landing' and self.data.qvel[2] > -1.: self.finish('landed_after_contact' if self.contact_events else 'landed_by_operator' if self.landing_reason == 'operator' else 'landed_low_battery', f'landed early ({self.landing_reason}); mission not completed')
            else: self.finish('ground_crash', 'hit the ground')
        elif self.mode == 'mission' and np.linalg.norm(p-self.nav.goal) < self.cfg.goal_radius:
            self.reached += 1; self.leg_times.append(round(self.time, 2)); self.note('viewpoint', f'reached goal {self.reached} of {len(self.mission.goals)}')
            if self.reached == len(self.mission.goals): self.finish('completed_with_contact' if self.contact_events else 'completed', 'mission completed'+(' but with contact' if self.contact_events else ' without contact'))
            else: self.nav.goal_index += 1; self.nav.route = []; self.nav.replan(self.p, self.tracks) if self.nav.kind in PLANNERS else None
        elif self.time >= self.limit_s: self.finish('timeout', 'ran out of time before finishing')

    def finish(self, outcome, text): self.outcome = outcome; self.note(outcome, text)

    def telemetry(self, p):
        return {'t': round(self.time, 2), 'p': np.round(p, 3).tolist(), 'est': np.round(self.p, 3).tolist(), 'tracks': [np.round(np.r_[q, u], 2).tolist() for q, u in self.tracks], 'power_w': round(self.power_w, 1), 'used_j': round(self.battery.used, 1), 'mode': self.mode, 'avoiding': bool(self.intervening)}

    def result(self):
        t = np.array(self.nav.plan_times or [0.]); d = np.array(self.decide_times); q = np.array(self.data.xpos[self.uav])
        return {'method': self.cfg.method, 'environment': self.label, 'seed': self.mission.seed, 'vehicle': self.cfg.vehicle, 'outcome': self.outcome, 'clean': self.outcome == 'completed', 'goals_reached': self.reached, 'goals': len(self.mission.goals),
                'contact_steps': int(self.contact_steps), 'contact_events': int(self.contact_events), 'static_contact_events': int(self.static_events), 'mover_contact_events': int(self.mover_events), 'min_static_clearance_m': round(min(self.clear_static, 99.), 3), 'min_mover_clearance_m': round(min(self.clear_mover, 99.), 3),
                'final_speed_mps': self.speed, 'path_length_m': round(self.travel, 2), 'time_s': round(self.time, 2), 'reference_m': round(self.mission.reference_m, 2), 'movers': len(self.mission.movers), 'energy_j': round(self.battery.used, 1), 'mean_power_w': round(self.battery.used/max(self.time, .01), 1), 'battery_left_j': round(self.battery.left, 1),
                'plan_count': len(self.nav.plan_times), 'plan_mean_s': round(float(t.mean()), 4), 'plan_p95_s': round(float(np.quantile(t, .95)), 4), 'plan_max_s': round(float(t.max()), 4), 'plan_failures': self.nav.plan_failures, 'routes_adopted': self.nav.adopted, 'min_margin_used_m': min(self.nav.margins, default=''),
                'decide_mean_ms': round(1000*float(np.median(d)), 3), 'shield_interventions': self.shield.interventions, 'shield_infeasible': self.shield.infeasible, 'final_position': np.round(q, 2).tolist()}

    def run(self):
        while self.step(): pass
        self.close(); return self.result()

    def close(self):
        if self.camera: self.camera.close(); self.camera = None


def fly(kind, seed, **config):
    """kind: 'arena', or a map name. The same arguments always give the same flight."""
    m = load_mission(kind, seed); return Flight(m, Config(**config), label=kind, looks=mission_looks(m)).run()
