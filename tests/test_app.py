import http.client
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest.mock import patch

import app


class HeadRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def head(self, path):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request("HEAD", path)
        response = conn.getresponse()
        body = response.read()
        headers = dict(response.getheaders())
        conn.close()
        return response.status, headers, body

    def test_allowed_route_returns_index_headers_without_body(self):
        status, headers, body = self.head("/")

        self.assertEqual(status, 200)
        self.assertEqual(body, b"")
        self.assertEqual(int(headers["Content-Length"]), app.WEB_ROOT.joinpath("index.html").stat().st_size)

    def test_repository_files_are_not_exposed_by_head(self):
        for path in ("/app.py", "/.env", "/rl_trainer/config.yaml"):
            with self.subTest(path=path):
                status, _, body = self.head(path)
                self.assertEqual(status, 403)
                self.assertEqual(body, b"")


class ScenarioAccessTests(unittest.TestCase):
    def handler(self, user=None):
        handler = object.__new__(app.Handler)
        handler._current_user = lambda: user
        return handler

    def custom_scenario(self, visibility="private"):
        return {
            "id": "usr_private",
            "owner_id": "owner-1",
            "share_code": "shr_secret",
            "visibility": visibility,
            "name": "Private",
            "description": "",
            "tier": "custom",
            "difficulty": 3,
            "layout": {"cranes": [], "lifts": [], "restrictedZones": []},
            "config": {},
        }

    def test_private_scenario_requires_owner_or_share_code(self):
        custom = self.custom_scenario()
        with patch("crane_db.storage.get_user_scenario", return_value=custom):
            scenario, error = self.handler()._resolve_game_scenario_access("usr_private")

        self.assertIsNone(scenario)
        self.assertEqual(error[1], 403)

    def test_private_scenario_allows_matching_share_code(self):
        custom = self.custom_scenario()
        with patch("crane_db.storage.get_user_scenario", return_value=custom):
            scenario, error = self.handler()._resolve_game_scenario_access(
                "usr_private", "shr_secret",
            )

        self.assertIsNone(error)
        self.assertEqual(scenario["id"], "usr_private")

    def test_private_scenario_allows_owner(self):
        custom = self.custom_scenario()
        with patch("crane_db.storage.get_user_scenario", return_value=custom):
            scenario, error = self.handler({"id": "owner-1"})._resolve_game_scenario_access(
                "usr_private",
            )

        self.assertIsNone(error)
        self.assertEqual(scenario["id"], "usr_private")


if __name__ == "__main__":
    unittest.main()
