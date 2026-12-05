"""Check forced/near-tied actions and the reach-transition denominator."""

import unittest

from kev2048_release import round11_diagnosis as diagnosis


class Round11DiagnosisTest(unittest.TestCase):
    def test_choice_rates_keep_ties_and_exclude_forced_moves(self):
        forced = diagnosis._judgment(["up"], "up", {"up": 100})
        equal = diagnosis._judgment(["up", "down"], "down", {"up": 100, "down": 100})
        near = diagnosis._judgment(["up", "down", "left"], "down", {"up": 100, "down": 99, "left": 0})
        high = diagnosis._judgment(["up", "down", "left"], "down", {"up": 100, "down": 50, "left": 0})
        counts = diagnosis._tally([forced, equal, near, high])
        self.assertEqual((counts["choice_turns"], counts["forced_turns"], counts["hits"], counts["high_cost"]),
                         (3, 1, 2, 1))
        self.assertEqual((counts["all_equal_choices"], counts["near_tie_choices"]), (1, 1))
        self.assertAlmostEqual(counts["mean_normalized_cost"], 1 / 6)
        self.assertEqual(diagnosis._combined([counts])["pooled_including_forced"],
                         dict(hit_rate=.75, high_cost_rate=.25))

    def test_reach_uses_postmove_tile_and_regret_uses_pre_move_tile(self):
        good = diagnosis._judgment(["up", "down"], "up", {"up": 100, "down": 0})
        high = diagnosis._judgment(["up", "down"], "down", {"up": 100, "down": 0})
        steps = [
            dict(good, turn=1, stage="early", max_tile=64, reached_tile=128),
            dict(high, turn=2, stage="middle", max_tile=128, reached_tile=128),
            dict(good, turn=3, stage="middle", max_tile=128, reached_tile=256),
        ]
        game = diagnosis._game(dict(seed=7, turn=3, score=256, max_tile=256, stop="terminal"), steps)
        self.assertEqual((game["first_128_turn"], game["first_256_turn"], game["turns_128_to_256"]), (1, 3, 2))
        self.assertEqual(game["first_high_at_128"]["turn"], 2)
        self.assertEqual(game["buckets"]["tile128"]["high_cost_rate"], .5)
