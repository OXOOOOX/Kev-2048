"""Boundary tests for fixed-board costly flip diagnosis."""

import unittest

from kev2048_release.round17_diagnosis import EPOCHS, _choice, _classification, board_diagnosis


ROW = {
    "board": [[64, 2, 4, 8], [2, 4, 8, 16], [4, 8, 16, 2], [8, 16, 2, 0]],
    "max_tile": 64,
    "empty_count": 1,
    "source_arm": "fixture",
    "episode_seed": 1,
    "ply": 44,
    "trace_path": "fixture.jsonl",
    "stage": "early",
    "valid_moves": ["up", "down", "left"],
    "action_values": {"up": 50000., "down": 0., "left": 20000.},
    "best_actions": ["up"],
}


class TestRound17Diagnosis(unittest.TestCase):
    def test_equal_probability_chooses_first_legal_and_zero_margin(self):
        record = {"predicted": "up", "probabilities": [.45, .45, .1], "best_hit": True}
        decision = _choice(ROW, record, 21)
        self.assertEqual((decision["action"], decision["runner_up"], decision["margin"]), ("up", "down", 0.))
        with self.assertRaisesRegex(ValueError, "Archived action"):
            _choice(ROW, dict(record, predicted="down"), 21)

    def test_two_strict_thresholds_are_inclusive(self):
        row = dict(ROW, action_values={"up": 20000., "down": 1627.5, "left": 10813.75})
        record = dict(predicted="left", probabilities=[.1, .2, .7])
        decision = _choice(row, record, 21)
        self.assertEqual((decision["cost"], decision["raw_gap"]), (.5, 9186.25))
        self.assertTrue(decision["strict"])
        small_values = {"up": 10000., "down": 8000., "left": 9000.}
        self.assertFalse(_choice(dict(row, action_values=small_values), record, 21)["strict"])

    def test_cost_and_strict_transitions_and_overlapping_groups(self):
        moves = ["up", "down", "left", "down", "left", "down", "left", "down", "left", "up"]
        records = {epoch: dict(predicted=move, probabilities=[.8 if m == move else .1 for m in ROW["valid_moves"]])
                   for epoch, move in zip(EPOCHS, moves, strict=True)}
        teacher = dict(depth3={}, depth5={}, stable_best_set=True, disjoint_best_sets=False)
        audit = board_diagnosis(ROW, records, teacher, 0, "fixture")
        self.assertEqual((audit["flips"], audit["severe_epochs"], audit["net_cost_change"]), (9, 8, 0.))
        self.assertEqual(audit["classification"],
                         dict(recurrent_harmful=True, persistent_severe=True, both=True, other=False))
        self.assertEqual(_classification(3, 0),
                         dict(recurrent_harmful=False, persistent_severe=False, both=False, other=True))
        self.assertTrue(audit["transitions"][0]["introduced_strict"])
        self.assertTrue(audit["transitions"][0]["lost_teacher_hit"])
        self.assertTrue(audit["transitions"][1]["cost_decreased"])
        self.assertFalse(audit["transitions"][1]["repaired_strict"])
        self.assertTrue(audit["transitions"][-1]["repaired_strict"])
        self.assertTrue(audit["transitions"][-1]["recovered_teacher_hit"])


if __name__ == "__main__":
    unittest.main()
