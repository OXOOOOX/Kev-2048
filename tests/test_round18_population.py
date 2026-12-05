"""Classification and episode partition bounds for the max64 inventory."""

import unittest

from kev2048_release.round18_population import SEEDS, classify, episode_capacity


def series(hits, strict):
    return ([dict(hit=True, strict=False)] * hits
            + [dict(hit=False, strict=True)] * strict
            + [dict(hit=False, strict=False)] * (10 - hits - strict))


def two(a, b):
    return {str(seed): rows for seed, rows in zip(SEEDS, (a, b), strict=True)}


class TestRound18Population(unittest.TestCase):
    def test_joint_hard_includes_eight_but_requires_both_seeds(self):
        group, counts = classify(two(series(0, 8), series(1, 9)))
        self.assertEqual(group, "hard")
        self.assertEqual(counts[str(SEEDS[0])]["strict"], 8)
        self.assertEqual(classify(two(series(0, 8), series(0, 7)))[0], "other")

    def test_easy_rules_require_zero_strict_and_complete_trajectories(self):
        self.assertEqual(classify(two(series(8, 0), series(9, 0)))[0], "easy")
        self.assertEqual(classify(two(series(8, 0), series(8, 1)))[0], "other")
        with self.assertRaisesRegex(ValueError, "complete ten-epoch"):
            classify(two(series(8, 0), series(8, 0)[:9]))

    def test_partition_capacity_does_not_split_a_shared_episode(self):
        a, b = {"episode_seed": 1}, {"episode_seed": 2}
        same = episode_capacity([a, a], [a, a])
        self.assertEqual(same["max_equal_hard_easy_per_side"], 0)
        separate = episode_capacity([a, b], [a, b])
        self.assertEqual(separate["shared_group_episodes"], 2)
        self.assertEqual(separate["max_equal_hard_easy_per_side"], 1)
        self.assertIsNone(separate["max_balanced_fit_per_group_by_minimum_validation_per_group"]["4"])


if __name__ == "__main__":
    unittest.main()
