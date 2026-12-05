from dataclasses import asdict
from importlib.util import find_spec
import unittest

from kev2048_release import round8_retest


class RetestComparisonTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("torch"), "training extras required")
    def test_changes_only_the_seed_and_rejects_overlapping_epoch_shuffles(self):
        from kev2048_release.head_fit import FitConfig

        original = asdict(FitConfig())
        fresh = round8_retest.second_recipe(original, round8_retest.NEW_SEED)
        self.assertEqual(asdict(fresh), dict(original, seed=round8_retest.NEW_SEED))
        for offset in (-29, -1, 0, 1, 29):
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "disjoint"):
                round8_retest.second_recipe(original, original["seed"] + offset)

    def test_reproduced_256_count_is_separate_from_promotion(self):
        seeds = list(range(100))
        old = [dict(seed=i, max_tile=t, score=100 + i) for i, t in enumerate([256]*5 + [128]*2 + [64]*3)]
        new = [dict(r) for r in old]
        new[0].update(max_tile=64, score=60)
        new[7].update(max_tile=256, score=112)
        outcome = round8_retest.comparison(old, list(reversed(new)), seeds)
        self.assertTrue(outcome["matched_original_256_count"])
        self.assertFalse(outcome["passed_ten_game_gate"])
        self.assertEqual(outcome["paired_tiles"]["256"],
                         dict(original=5, replicate=5, gained=[7], lost=[0], same_successes=[1, 2, 3, 4]))
        self.assertEqual(outcome["paired_scores"], dict(higher=1, lower=1, tied=8, median_difference=0))
        extra = [dict(seed=i, max_tile=256, score=1000) for i in seeds[10:30]]
        with self.assertRaisesRegex(ValueError, "promotion"):
            round8_retest.comparison(old, new + extra, seeds)
