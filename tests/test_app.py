"""The operator application, over real HTTP, on a development mission."""
import json, threading, time, unittest, urllib.error, urllib.request
from http.server import ThreadingHTTPServer
from drone_nav.operator_app import Console, handler


class App(unittest.TestCase):
    def setUp(self):
        self.console = Console(); self.server = ThreadingHTTPServer(('127.0.0.1', 0), handler(self.console)); self.server.daemon_threads = True; threading.Thread(target=self.server.serve_forever, daemon=True).start(); self.url = f'http://127.0.0.1:{self.server.server_port}'

    def tearDown(self): self.console.cancel(); self.server.shutdown(); self.server.server_close()

    def call(self, path, body=None, headers={}):
        r = urllib.request.Request(self.url+path, None if body is None else json.dumps(body).encode(), headers)
        try:
            with urllib.request.urlopen(r, timeout=20) as f: return f.status, json.loads(f.read())
        except urllib.error.HTTPError as e: return e.code, json.loads(e.read())

    def wait(self, *status):
        end = time.time()+120
        while time.time() < end:
            s = self.call('/api/state')[1]
            if s['status'] in status: return s
            time.sleep(.2)
        self.fail(f'still {s["status"]}')

    def test_a_low_battery_mission_is_reported_as_not_completed(self):
        self.assertEqual(self.call('/api/missions', {'method': 'A*', 'environment': 'boxhagen', 'seed': 3, 'battery': 'critical', 'rate': 20})[0], 201); s = self.wait('finished', 'error'); self.assertEqual(s['result']['outcome'], 'landed_low_battery'); self.assertFalse(s['result']['clean']); self.assertIn('not completed', s['explanation']); self.assertGreater(len(self.call('/api/map')[1]['buildings']), 3)

    def test_operator_stop_lands(self):
        self.call('/api/missions', {'method': 'APF', 'environment': 'boxhagen', 'seed': 3, 'rate': 20}); self.wait('flying'); self.call('/api/stop', {}); self.assertEqual(self.wait('finished', 'error')['result']['outcome'], 'landed_by_operator')

    def test_bad_requests_are_refused(self):
        self.assertEqual(self.call('/api/missions', {'method': 'magic'})[0], 400); self.assertEqual(self.call('/api/missions', {'environment': 'arena', 'seed': 1})[0], 400); self.assertEqual(self.call('/api/state', headers={'Origin': 'http://example.com'})[0], 403)


if __name__ == '__main__': unittest.main()
