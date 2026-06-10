import unittest
from pathlib import Path


WEB_HTML = Path(__file__).resolve().parents[1] / "web" / "index.html"


class SharedScenarioFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = WEB_HTML.read_text(encoding="utf-8")

    def test_shared_scenario_code_is_sent_when_starting_session(self):
        self.assertIn("share_code:shareCode || undefined", self.source)
        self.assertIn("gameStart(scen.id, code)", self.source)

    def test_shared_scenario_code_is_preserved_for_baseline(self):
        self.assertIn("share_code: gameShareCode", self.source)
        self.assertIn(
            "share_code: _gameLastSubmission.share_code || undefined",
            self.source,
        )

    def test_game_canvas_shows_live_hard_interference_details(self):
        self.assertIn("function _hardConflictDetails()", self.source)
        self.assertIn("gameState?.interference_events", self.source)
        self.assertIn("양중시간 겹침", self.source)
        self.assertIn("d ${d.distance.toFixed(1)} < R합", self.source)


if __name__ == "__main__":
    unittest.main()
