import unittest

from kev2048_release.round12_corrections import _outcome, _summary


class MatchedCorrectionsTests(unittest.TestCase):
    def test_cost_requires_a_real_miss_and_both_gates_are_inclusive(self):
        row = dict(action_values={"up": 200, "left": 198, "right": 100, "down": 0},
                   best_actions=["up", "left"], stage="middle")
        self.assertEqual(_outcome(row, "left", {"middle": 0})["cost"], 0)
        boundary = _outcome(row, "right", {"middle": 100})
        self.assertEqual((boundary["cost"], boundary["high"], boundary["strict_high"]), (.5, True, True))
        self.assertFalse(_outcome(row, "right", {"middle": 101})["strict_high"])

    def test_cleared_and_introduced_are_paired_on_the_same_board(self):
        row = dict(action_values={"up": 200, "right": 100, "down": 0}, best_actions=["up"], stage="early")
        def record(seed, before, after):
            return dict(episode_seed=seed, baseline=_outcome(row, before, {"early": 150}),
                        candidate=_outcome(row, after, {"early": 150}))
        result = _summary([record(11, "down", "up"), record(11, "down", "right"), record(12, "up", "right")])
        self.assertEqual((result["episodes"], result["rows"]), (2, 3))
        self.assertEqual((result["high_cleared"], result["high_introduced"]), (1, 1))
        self.assertEqual((result["strict_high_cleared"], result["strict_high_introduced"]), (2, 0))
        self.assertEqual((result["baseline"]["hits"], result["candidate"]["hits"]), (1, 1))
