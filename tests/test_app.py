"""The operator application, over real HTTP, on development missions.

Here the pictures are replaced by blank ones and flights use LiDAR only, so no graphics are
needed. Everything else is the real application. test_graphics.py runs it with real pictures.
"""
import json, tempfile, threading, time, unittest, urllib.error, urllib.request
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
import numpy as np
from drone_nav import operator_app
from drone_nav.flight import Flight
from drone_nav.operator_app import Console, handler


class AppCase(unittest.TestCase):
    """A running application whose flight log goes to a temporary folder, not to the user's own log."""
    def setUp(self):
        folder = tempfile.TemporaryDirectory(); self.addCleanup(folder.cleanup); self.root = Path(folder.name); swap = patch.object(operator_app, 'ROOT', self.root); swap.start(); self.addCleanup(swap.stop)
        self.console = Console(); self.server = ThreadingHTTPServer(('127.0.0.1', 0), handler(self.console)); self.server.daemon_threads = True; threading.Thread(target=self.server.serve_forever, daemon=True).start(); self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.addCleanup(self.server.server_close); self.addCleanup(self.server.shutdown); self.addCleanup(self.console.cancel)

    def call(self, path, body=None, headers={}):
        r = urllib.request.Request(self.url+path, None if body is None else json.dumps(body).encode(), headers)
        try:
            with urllib.request.urlopen(r, timeout=20) as f: return f.status, json.loads(f.read())
        except urllib.error.HTTPError as e: return e.code, json.loads(e.read())

    def wait(self, status, limit=120):
        """Wait for a status. An error state that was not expected fails at once with the application's own explanation."""
        end = time.time()+limit
        while time.time() < end:
            s = self.call('/api/state')[1]
            if s['status'] == status: return s
            if s['status'] == 'error': self.fail(f"the application reported: {s['explanation']}")
            time.sleep(.05)
        self.fail(f'still {s["status"]} after {limit} s')


class BlankChase:
    def __init__(self, flight): pass
    def render(self, flight): return np.zeros((54, 96, 3), np.uint8)
    def close(self): pass


def flight_without_camera(mission, cfg, keep_camera=False, **k): return Flight(mission, replace(cfg, sensors='lidar'), **k)


class App(AppCase):
    def setUp(self):
        for name, stand_in in (('Chase', BlankChase), ('Flight', flight_without_camera)): p = patch.object(operator_app, name, stand_in); p.start(); self.addCleanup(p.stop)
        super().setUp()

    def test_a_low_battery_mission_is_reported_as_not_completed(self):
        self.assertEqual(self.call('/api/missions', {'method': 'A*', 'environment': 'boxhagen', 'seed': 3, 'battery': 'critical', 'rate': 20})[0], 201); s = self.wait('finished'); self.assertEqual(s['result']['outcome'], 'landed_low_battery'); self.assertFalse(s['result']['clean']); self.assertIn('not completed', s['explanation']); self.assertGreater(len(self.call('/api/map')[1]['buildings']), 3)
        self.assertEqual([h['result']['outcome'] for h in self.call('/api/history')[1]], ['landed_low_battery'])

    def test_operator_stop_lands(self):
        self.call('/api/missions', {'method': 'APF', 'environment': 'boxhagen', 'seed': 3, 'rate': 20}); self.wait('flying'); self.call('/api/stop', {}); self.assertEqual(self.wait('finished')['result']['outcome'], 'landed_by_operator')

    def test_stop_is_safe_while_the_flight_is_running(self):
        """Choosing a landing spot takes time. The flight must not start landing before one is chosen."""
        slow = Flight.pick_spot
        with patch.object(Flight, 'pick_spot', lambda f: (time.sleep(.3), slow(f))[1]), patch.object(operator_app.traceback, 'print_exc'):
            self.call('/api/missions', {'method': 'APF', 'environment': 'boxhagen', 'seed': 3, 'rate': 20}); self.wait('flying'); self.call('/api/stop', {}); self.assertEqual(self.wait('finished')['result']['outcome'], 'landed_by_operator')

    def test_bad_requests_are_refused(self):
        self.assertEqual(self.call('/api/missions', {'method': 'magic'})[0], 400); self.assertEqual(self.call('/api/missions', {'environment': 'arena', 'seed': 1})[0], 400); self.assertEqual(self.call('/api/state', headers={'Origin': 'http://example.com'})[0], 403)

    def test_a_simulator_error_is_reported_and_never_logged_as_a_flight(self):
        def broken(flight): raise RuntimeError('no graphics')
        with patch.object(operator_app, 'Chase', broken), patch.object(operator_app.traceback, 'print_exc'):
            self.call('/api/missions', {'method': 'APF', 'environment': 'boxhagen', 'seed': 3})
            with self.assertRaisesRegex(AssertionError, 'No result was recorded.*no graphics'): self.wait('finished', 30)
        self.assertNotIn('result', self.call('/api/state')[1]); self.assertEqual(self.call('/api/history')[1], [])


if __name__ == '__main__': unittest.main()
