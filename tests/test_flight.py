"""Checks of the integrated flight system that need no graphics.

Flights here use the LiDAR-only sensor setting, which creates no renderer. The same kind of
checks with the camera are in test_graphics.py. All but the saved row use development missions.
"""
import csv, math, unittest
from dataclasses import replace
import numpy as np
from drone_nav.city import CityWorld, Shuttle, from_json, load_map, make_arena, mission, to_json
from drone_nav.energy import HOVER_W, Battery, power
from drone_nav.flight import Config, Flight, fly
from drone_nav.safety import VelocityShield
from drone_nav.pilot import ROOT
from drone_nav.sensing import FusionTracker, QUIET, RAYS, scan

TIMINGS = ('plan_mean_s', 'plan_p95_s', 'plan_max_s', 'decide_mean_ms')  # depend on the computer, not on the flight


def saved_row(table, **match):
    with open(ROOT/f'results/{table}.csv') as f: rows = [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in match.items())]
    assert len(rows) == 1, (table, match, len(rows)); return {k: v for k, v in rows[0].items() if k != 'arm' and k not in TIMINGS}


def without_timings(result): return {k: v if isinstance(v, str) else str(v) for k, v in result.items() if k not in TIMINGS}


class Missions(unittest.TestCase):
    def test_movers_never_touch_anything(self):
        t = np.arange(0, 300, .1)
        for kind, seed in (('boxhagen', 3), ('boxhagen-busy', 2), ('arena', 7003)):
            m = mission(kind, seed); paths = [s.at(t) for s in m.movers]
            for i, (s, p) in enumerate(zip(m.movers, paths)):
                self.assertGreater(m.static_distance(p).min(), s.radius)
                for q in paths[:i]: self.assertGreater(np.linalg.norm(p-q, axis=1).min(), 2*s.radius)

    def test_saved_missions_match_the_generator(self):
        self.assertEqual(to_json(make_arena(7001)), to_json(mission('arena', 7001)))
        m = mission('boxhagen', 5); self.assertEqual(to_json(from_json(to_json(m))), to_json(m))

    def test_test_map_is_not_the_development_map(self):
        self.assertGreater(np.abs(np.array(load_map('boxhagen').origin)-load_map('kollwitz').origin).max(), .02)


class Geometry(unittest.TestCase):
    def test_lidar_agrees_with_the_map(self):
        """MuJoCo ray hits on static geometry must lie on the surfaces the planners assume."""
        for kind, seed in (('boxhagen', 4), ('arena', 7002)):
            f = Flight(replace(mission(kind, seed), movers=()), Config(sensors='lidar', noisy=False)); p = f.data.xpos[f.uav].copy(); r = scan(f.model, f.data, f.uav, QUIET, f.rng); hit = r < 11.9
            d = f.mission.static_distance(p+RAYS[hit]*r[hit, None]); self.assertGreater(hit.sum(), 300); self.assertLess(np.quantile(np.abs(d), .98), .15)


class Outcomes(unittest.TestCase):
    def straight(self, kind, seed, **change):
        f = Flight(mission(kind, seed), Config(method='A*', sensors='lidar', shield=False, **change)); f.nav.replan = lambda p, t: setattr(f.nav, 'route', [p, f.nav.goal]) or False; return f, f.run()

    def test_flying_into_a_wall_is_never_clean(self):
        hits = [self.straight('boxhagen', s)[1] for s in (1, 2, 4)]; self.assertTrue(any(r['static_contact_events'] for r in hits))
        for r in hits: self.assertFalse(r['clean'] and r['contact_events'])

    def test_contact_with_a_mover_is_recorded(self):
        m = mission('arena', 7001); a, g = np.array(m.start), np.array(m.goal); c = a+(g-a)*.35; f = Flight(replace(m, movers=(Shuttle(tuple(c), tuple(c), 1., 0.),), pillars=(), _static={}), Config(method='A*', sensors='lidar', shield=False)); f.nav.replan = lambda p, t: setattr(f.nav, 'route', [p, f.nav.goal]) or False; r = f.run()
        self.assertGreater(r['mover_contact_events'], 0); self.assertNotEqual(r['outcome'], 'completed'); self.assertGreaterEqual(r['contact_steps'], r['contact_events'])

    def test_empty_battery_is_a_failure_and_the_guard_lands(self):
        off, on = (fly('boxhagen', 8, method='A*', sensors='lidar', battery_j=2000, battery_guard=g) for g in (False, True)); self.assertEqual(off['outcome'], 'battery_depleted'); self.assertEqual(on['outcome'], 'landed_low_battery'); self.assertFalse(on['clean']); self.assertGreater(on['battery_left_j'], 0)

    def test_same_arguments_same_flight(self):
        a, b = (fly('arena', 7004, method='RRT*', sensors='lidar') for _ in range(2)); self.assertEqual(without_timings(a), without_timings(b))

    def test_saved_lidar_only_row_repeats(self):
        """A final-round flight, compared in every column except computing times."""
        self.assertEqual(without_timings(fly('kollwitz-busy', 2, method='A*', sensors='lidar')), saved_row('v5_t3_ablation', arm='LiDAR only', environment='kollwitz-busy', seed=2))


class Parts(unittest.TestCase):
    def test_hover_power_matches_momentum_theory(self):
        t = 9.81/4; ideal = 4*t*math.sqrt(t/(2*1.225*math.pi*.1**2)); self.assertAlmostEqual(HOVER_W, ideal/.6+8, places=6); self.assertGreater(power(np.full(4, t), 1.), HOVER_W); b = Battery(100.); b.draw(60, 2); self.assertTrue(b.empty)

    def test_tracker_learns_velocity_without_labels(self):
        rng = np.random.default_rng(0); t = FusionTracker(lambda p: np.full(len(p), 9.)); v = np.array([.8, -.4, 0.])
        for i in range(60): q = np.array([4., 0, 2])+v*i*.05; t.step(i*.05); d = q/np.linalg.norm(q); t.camera(np.zeros(3), [(d, np.linalg.norm(q)*(1+rng.normal(0, .05)), False, False)], i*.05)
        (track,), = [tuple(t.confirmed().values())]; self.assertLess(np.linalg.norm(track.x[3:]-v), .4)

    def test_shield_moves_away_from_an_approaching_object(self):
        s = VelocityShield(); v, changed = s(np.zeros(3), np.zeros(3), np.zeros(3), 1.15, np.zeros((0, 3)), [(np.array([2.2, 0, 0]), np.array([-1.2, 0, 0]))], (-5, 5)); self.assertTrue(changed); self.assertGreater(np.linalg.norm(v), .3)
        v, changed = s(np.zeros(3), np.zeros(3), np.array([1.15, 0, 0]), 1.15, np.zeros((0, 3)), [], (-5, 5)); self.assertFalse(changed)


if __name__ == '__main__': unittest.main()
