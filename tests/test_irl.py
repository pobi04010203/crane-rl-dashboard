import json
import tempfile
import unittest
from pathlib import Path

from game_irl.irl_from_plays import load_human_trajectories


class CustomPlayDirectoryTests(unittest.TestCase):
    def test_load_human_trajectories_uses_requested_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            play_dir = root / "CUSTOM_1" / "general"
            play_dir.mkdir(parents=True)
            play_path = play_dir / "play.json"
            play_path.write_text(json.dumps({
                "meta": {"scenario_id": "CUSTOM_1", "tier": "general"},
                "layout": {"cranes": [{"id": "C1"}], "lifts": [{"id": "L1"}]},
                "outcome": {
                    "events": [{"liftId": "L1", "duration": 1, "move": 0}],
                    "done": 1,
                    "total": 1,
                    "raw": {"idle_steps_total": 0},
                },
            }), encoding="utf-8")

            rows = load_human_trajectories(root, tier="general")

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["scenario_id"], "CUSTOM_1")
        self.assertEqual(rows[0]["path"], str(play_path))


if __name__ == "__main__":
    unittest.main()
