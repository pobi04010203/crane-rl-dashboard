import unittest

from crane_core.env import CraneSchedulingEnv
from game_irl.human_play import PlaySession


class PlaySessionUndoTests(unittest.TestCase):
    def test_undo_does_not_expose_replayed_events_as_new_animation(self):
        session = PlaySession(
            "TUT_00",
            "general",
            "tester",
            user={"id": "test-user", "display_name": "tester"},
        )
        session.submit_step({"C1": "L1"})
        session.submit_step({"C1": "L2"})

        state = session.undo()

        self.assertEqual(state["step"], 1)
        self.assertFalse(state["is_done"])
        self.assertEqual(state["last_step_events"], [])


class ManualSetupValidationTests(unittest.TestCase):
    def test_rejects_straight_path_crossing_restricted_zone(self):
        session = PlaySession(
            "TUT_04",
            "general",
            "tester",
            user={"id": "test-user", "display_name": "tester"},
        )

        with self.assertRaisesRegex(ValueError, "이동 경로가 제한구역을 가로지릅니다"):
            session.submit_step({
                "C1": {"lift_id": "L3", "setup_x": 75, "setup_y": 75},
            })

        state = session.state()
        self.assertEqual(state["step"], 0)
        self.assertFalse(state["is_done"])
        self.assertFalse(any(lift["done"] for lift in state["lifts"]))

    def test_marks_manual_setup_outside_site_as_restricted(self):
        env = CraneSchedulingEnv({
            "num_cranes": 1,
            "num_lifts": 1,
            "site_width": 100,
            "site_height": 100,
            "crane_radius": 18,
            "anchor_jitter": 0,
            "anchor_layout": {
                "cranes": [{"id": "C1", "x": 1, "y": 10}],
                "lifts": [{"id": "L1", "x": 1, "y": 10, "weight": 1}],
                "restrictedZones": [],
            },
        })

        outcome = env.outcome_for_setup(0, 0, -1, 10)

        self.assertTrue(outcome["restricted"])
        self.assertTrue(outcome["outOfBounds"])


class HardInterferenceRuleTests(unittest.TestCase):
    def setUp(self):
        self.env = CraneSchedulingEnv({
            "num_cranes": 1,
            "num_lifts": 1,
            "site_width": 100,
            "site_height": 100,
            "crane_radius": 18,
            "anchor_jitter": 0,
            "anchor_layout": {
                "cranes": [{"id": "C1", "x": 10, "y": 10}],
                "lifts": [{"id": "L1", "x": 10, "y": 10, "weight": 1}],
                "restrictedZones": [],
            },
        })

    @staticmethod
    def _out():
        return {
            "start": 0.0,
            "finish": 10.0,
            "liftStart": 2.0,
            "liftFinish": 8.0,
            "sx": 0.0,
            "sy": 0.0,
            "actual": 5.0,
        }

    @staticmethod
    def _event(center_x, lift_start=4.0, lift_finish=7.0):
        return {
            "start": 0.0,
            "finish": 10.0,
            "liftStart": lift_start,
            "liftFinish": lift_finish,
            "radiusCenterX": center_x,
            "radiusCenterY": 0.0,
            "actualLiftRadius": 4.0,
            "craneRadius": 18.0,
        }

    def test_hard_requires_hoist_time_and_actual_radius_overlap(self):
        hard, _ = self.env.risk_counts(self._out(), [self._event(8.0)])
        self.assertEqual(hard, 1)

        hard, _ = self.env.risk_counts(
            self._out(),
            [self._event(8.0, lift_start=8.0, lift_finish=9.0)],
        )
        self.assertEqual(hard, 0)

    def test_exact_radius_tangency_is_not_hard(self):
        hard, _ = self.env.risk_counts(self._out(), [self._event(9.0)])
        self.assertEqual(hard, 0)


class InterferenceStateTests(unittest.TestCase):
    def test_state_exposes_accepted_event_geometry_for_preview(self):
        session = PlaySession(
            "TUT_00",
            "general",
            "tester",
            user={"id": "test-user", "display_name": "tester"},
        )

        state = session.submit_step({"C1": "L1"})

        self.assertEqual(len(state["interference_events"]), 1)
        event = state["interference_events"][0]
        self.assertEqual(event["crane_id"], "C1")
        self.assertEqual(event["lift_id"], "L1")
        self.assertIn("actual_radius", event)
        self.assertLess(event["lift_start"], event["lift_finish"])


if __name__ == "__main__":
    unittest.main()
