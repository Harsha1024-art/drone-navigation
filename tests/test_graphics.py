"""Camera and rendering checks. They need a logged-in macOS desktop session.

MuJoCo draws through CoreGraphics. A process that cannot reach the macOS window server, such as
one in a sandboxed coding assistant or a remote shell, cannot create a renderer at all. Only for
that exact error this file is skipped, with a message, and the summary counts it as one skip. Any other
problem is a failure. To make missing graphics a failure too, set DRONE_REQUIRE_GRAPHICS=1.
"""
import io, os, sys, unittest, urllib.request
import mujoco
import numpy as np
from PIL import Image
from drone_nav.city import mission
from drone_nav.flight import Config, Flight, fly
from drone_nav.pilot import MujocoPilot
from test_app import AppCase
from test_flight import saved_row, without_timings

NO_DESKTOP = 'invalid CoreGraphics connection'


def setUpModule():
    try: mujoco.Renderer(mujoco.MjModel.from_xml_string('<mujoco/>'), 8, 8).close()
    except Exception as e:
        if NO_DESKTOP not in str(e) or os.environ.get('DRONE_REQUIRE_GRAPHICS') == '1': raise
        print('\nNOT CHECKED: the 7 camera and rendering tests. This process cannot reach the macOS desktop; run them from Terminal.', file=sys.stderr); raise unittest.SkipTest('needs a logged-in macOS desktop session')


class SphereDetector(unittest.TestCase):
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


class FlightWithCamera(unittest.TestCase):
    def test_same_arguments_same_flight(self):
        a, b = (fly('arena', 7004, method='RRT*') for _ in range(2)); self.assertEqual(without_timings(a), without_timings(b))

    def test_saved_final_round_rows_repeat(self):
        """The full system and the camera-only system, compared in every column except computing times."""
        self.assertEqual(without_timings(fly('kollwitz-busy', 2, method='A*')), saved_row('v5_t2_busy', arm='main', method='A*', environment='kollwitz-busy', seed=2))
        self.assertEqual(without_timings(fly('kollwitz-busy', 2, method='A*', sensors='camera')), saved_row('v5_t3_ablation', arm='camera only', environment='kollwitz-busy', seed=2))

    def test_the_camera_measures_a_visible_object(self):
        """Direction and range of a detected object must agree with where the simulator put it."""
        f = Flight(mission('arena', 7001), Config(noisy=False)); self.addCleanup(f.close); p = f.data.xpos[f.uav].copy(); seen = 0
        for i, m in enumerate(f.mission.movers):
            away = m.at(0.)-p; f.camera.yaw = float(np.arctan2(away[1], away[0]))
            for d, reach, edge, hidden in f.camera.detect(f.camera.image(f.data, p)):
                if edge or hidden: continue
                gaps = [np.linalg.norm(p+d*reach-q.at(0.)) for q in f.mission.movers]; k = int(np.argmin(gaps)); far = np.linalg.norm(f.mission.movers[k].at(0.)-p); seen += 1; self.assertLess(gaps[k], .05+.1*far)
        self.assertGreater(seen, 0)


class AppWithPictures(AppCase):
    def test_a_mission_shows_real_pictures_and_finishes(self):
        self.assertEqual(self.call('/api/missions', {'method': 'A*', 'environment': 'boxhagen', 'seed': 3, 'battery': 'critical', 'rate': 20})[0], 201); s = self.wait('finished'); self.assertEqual(s['result']['outcome'], 'landed_low_battery')
        for name in ('chase', 'onboard'):
            with urllib.request.urlopen(f'{self.url}/stream/{name}', timeout=20) as f:
                while (line := f.readline().strip()): size = int(line.split(b':')[1]) if line.startswith(b'Content-Length') else None
                picture = np.asarray(Image.open(io.BytesIO(f.read(size))))
            self.assertGreater(picture.std(), 10, f'the {name} picture is blank')


if __name__ == '__main__': unittest.main()
