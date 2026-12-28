import unittest
import numpy as np
import mujoco
from drone_nav.layout import make_layout, SOLVABLE_MARGIN
from drone_nav.nav_env import PilotEnv, TRAIN_SEEDS, VALIDATION_SEEDS, VARIED_TRAIN_SEEDS, VARIED_VALIDATION_SEEDS
from drone_nav.numpy_rl import DQN, PPO, softmax
from drone_nav.pilot import MujocoPilot, GOAL, START
from drone_nav.planning import AStar3D, CollisionWorld, PPOGuidedRRTStar, RRT3D, make_world, LIDAR_RAYS
from drone_nav.scenario import moving_obstacle_position


class Learning(unittest.TestCase):
    def test_ppo_learns_the_paying_action(self):
        for seed in range(3):
            a = PPO(4, 6, seed); o = np.ones((256, 4))
            for _ in range(60):
                p = a.probs(o); act = np.array([a.rng.choice(6, p=q) for q in p]); r = (act == 2)*1.; a.update(o, act, p[np.arange(256), act], r-r.mean(), r)
            self.assertGreater(a.probs(o[:1])[0, 2], .9)

    def test_ppo_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(0); z = rng.normal(size=6); old = .2; adv = 1.3; k = 2; c = .01
        def loss(z): p = softmax(z); return -adv*p[k]/old+c*(p*np.log(p)).sum()
        p = softmax(z); logp = np.log(p); g = (p-np.eye(6)[k])*adv*p[k]/old+c*p*(logp-(p*logp).sum())
        num = [(loss(z+1e-6*e)-loss(z-1e-6*e))/2e-6 for e in np.eye(6)]; np.testing.assert_allclose(g, num, atol=1e-6)

    def test_dqn_learns_the_paying_action(self):
        d = DQN(4, 6, 0, 1e-3); o = np.ones(4)
        for i in range(600): d.add(o, i % 6, float(i % 6 == 4), o, 1)
        for _ in range(400): d.update(double=True)
        self.assertEqual(d.act(o), 4)

    def test_training_seeds_do_not_leak(self):
        benchmark = set(range(1, 21)); self.assertFalse(benchmark & set(VALIDATION_SEEDS)); self.assertGreater(TRAIN_SEEDS[0], 130)
        env = PilotEnv(0)
        for _ in range(20): env.reset(); self.assertTrue(TRAIN_SEEDS[0] <= env.sim.seed <= TRAIN_SEEDS[1])


class Geometry(unittest.TestCase):
    def test_analytic_rays_match_mujoco(self):
        sim = MujocoPilot(3, scenario_family=1); rng = np.random.default_rng(1)
        for _ in range(40):
            sim.data.time = rng.uniform(0, 16); sim.data.qpos[:3] = rng.uniform([-5, -5, .5], [5, 5, 4]); sim.place_movers()
            world = make_world([sim.data.mocap_pos[sim.mocap], sim.data.mocap_pos[sim.mocap2]]); p = sim.data.xpos[sim.uav].copy()
            if not world.free(p): continue
            np.testing.assert_allclose(world.ray_ranges(p), sim.lidar()[0], atol=1e-6)

    def test_routes_are_collision_free_and_hybrid_queries_policy(self):
        world = make_world([moving_obstacle_position(0, 101, i, 0) for i in (0, 1)], .5); ppo = PPO(33, 6, 0)
        hybrid = PPOGuidedRRTStar(world, ppo, seed=1, iterations=800)
        for planner in (AStar3D(world), RRT3D(world, seed=1), hybrid): self.assertTrue(world.route_free(planner.plan(START, GOAL)), planner.name)
        self.assertGreater(hybrid.policy_queries, 200)


class VariedCourses(unittest.TestCase):
    def test_courses_repeat_vary_and_match_the_simulator(self):
        self.assertEqual(make_layout(3001), make_layout(3001)); self.assertNotEqual(make_layout(3001).goal, make_layout(3002).goal)
        for seed in (3001, 3002, 3003):
            layout = make_layout(seed); sim = MujocoPilot(seed, layout=layout); sim.data.time = 2.; sim.place_movers()
            self.assertEqual(len(sim.mocaps), len(layout.movers)); world = layout.world(layout.centers(2.), .24)
            np.testing.assert_allclose(world.ray_ranges(np.array(layout.start)), sim.lidar()[0], atol=1e-6)
            self.assertTrue(CollisionWorld(layout.pillars, vehicle_radius=SOLVABLE_MARGIN).route_free([np.array(layout.start)]*2))

    def test_varied_training_seeds_do_not_leak(self):
        self.assertGreater(VARIED_TRAIN_SEEDS[0], 3040); self.assertFalse(set(VARIED_VALIDATION_SEEDS) & set(range(1, 301)))
        env = PilotEnv(1, varied=True, seed_range=VARIED_TRAIN_SEEDS); goals = set()
        for _ in range(5): env.reset(); goals.add(tuple(env.sim.goal)); self.assertGreaterEqual(env.sim.seed, VARIED_TRAIN_SEEDS[0])
        self.assertEqual(len(goals), 5)


class Camera(unittest.TestCase):
    def setUp(self):
        self.sim = MujocoPilot(1, perception={}); self.data = self.sim.data; self.det = self.sim.sensors.detector

    def tearDown(self): self.sim.sensors.close()

    def place(self, *centers):
        self.data.mocap_pos[self.sim.mocap], self.data.mocap_pos[self.sim.mocap2] = centers; mujoco.mj_forward(self.sim.model, self.data); return self.det.detect(self.data)

    def test_two_visible_spheres(self):
        truth = np.array([-1.5, -1.8, 1.4]), np.array([-1., .5, 2.])
        for got, want in zip(self.place(*truth), truth): self.assertLess(np.linalg.norm(got-want), .12)

    def test_hidden_or_absent_sphere_is_a_miss(self):
        behind_pillar = np.array([.67, .82, 1.45])
        self.assertIsNone(self.place(behind_pillar, (0, 0, -30))[0]); self.assertIsNone(self.place((-5., -5., 1.5), (0, 0, -30))[1])

    def test_detector_uses_pixels_not_ids(self):
        self.sim.model.geom('moving_body').rgba[:] = [.2, .2, .2, 1]  # same geometry and ID, no paint
        self.assertIsNone(self.place((-1.5, -1.8, 1.4), (0, 0, -30))[0])


class Flight(unittest.TestCase):
    def test_env_and_pilot_share_dynamics(self):
        class Fixed:
            def act(self, obs, deterministic=True): return int(obs[0]*1e4) % 6
        env = PilotEnv(0); obs = env.reset(202, 1); sim = MujocoPilot(202, True, 1, policy_interval=10); sim.set_policy(Fixed(), 'ppo')
        for _ in range(30):
            obs, *_ = env.step(Fixed().act(obs))
        for _ in range(300): sim.advance()
        np.testing.assert_allclose(env.sim.data.qpos, sim.data.qpos, atol=1e-6)

    def test_narrow_gap_stops_the_original_push_only(self):
        layout = make_layout(84); route = AStar3D(layout.world(layout.centers(0), .65)).plan(np.asarray(layout.start), np.asarray(layout.goal))
        def reached(**options):
            sim = MujocoPilot(84, layout=layout, **options); sim.set_route(route); return sim.run(2000)[0]['success']
        self.assertFalse(reached()); self.assertTrue(reached(static_avoid_radius=.5)); self.assertTrue(reached(avoid_mode='slide'))

    def test_quadrotor_hovers_and_tracks(self):
        sim = MujocoPilot(101, vehicle='quadrotor'); sim.data.qpos[:3] = [-4, -4, 3]
        for v, t in ((np.zeros(3), 200), (np.array([1., 0, 0]), 300)):
            for _ in range(t): sim.vehicle.apply(sim.data, sim.uav, v, .01); mujoco.mj_step(sim.model, sim.data)
            self.assertLess(np.linalg.norm(sim.data.qvel[:3]-v), .12)
        self.assertGreater(sim.vehicle.max_tilt_seen, 3)


if __name__ == '__main__': unittest.main()
