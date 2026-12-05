import unittest

from kev2048_release.round7_growth import B18, SIZES, arm_id, growth_report, ordered_prefix, paired_change


def games(tiles):
    return [dict(seed=i, max_tile=t, score=t * 4) for i, t in enumerate(tiles)]


class ScaleGrowthTests(unittest.TestCase):
    def test_growth_uses_paired_events_and_actual_increment(self):
        a = games([256, 128, 128, 64])
        b = games([128, 256, 256, 64])
        delta = paired_change(a, b, 2000, 256)
        self.assertEqual((delta["change_pp"], delta["change_pp_per_1000"], delta["relative_growth_percent"]),
                         (25, 12.5, 100))
        self.assertEqual((delta["gained_seeds"], delta["lost_seeds"]), ([1, 2], [0]))
        self.assertIsNone(paired_change(a, b, 2000, 512)["relative_growth_percent"])
        with self.assertRaises(ValueError):
            paired_change(a, list(reversed(b)), 2000, 256)

    def test_prefix_integrity_and_adaptive_denominators(self):
        seeds = list(range(100))
        stopped = games([128] * 10)
        thirty = games([256] * 4 + [128] * 26)
        full = games([256] * 6 + [128] * 4 + [256] * 10 + [128] * 10 + [256] * 36 + [128] * 34)
        ref = {key: full for key in ("official", "lr8e-5-kl003", "lr8e-5-kl015")}
        ref[B18] = full[:30]
        report = growth_report(dict(zip(map(arm_id, SIZES), [stopped, thirty, full, thirty, stopped])), ref, seeds)
        self.assertEqual(len(report["stages"]["10"]["adjacent_growth"]), 4)
        self.assertEqual(len(report["stages"]["30"]["adjacent_growth"]), 2)
        self.assertEqual(report["stages"]["100"]["adjacent_growth"], [])
        self.assertNotIn(B18, report["stages"]["100"]["references"])
        self.assertEqual(report["sizes_meeting_100_game_target"], [4000])
        with self.assertRaises(ValueError):
            ordered_prefix([*stopped[:-1], stopped[0]], seeds)
        with self.assertRaises(ValueError):
            growth_report({arm_id(s): full[:10] for s in SIZES}, ref, seeds)


if __name__ == "__main__":
    unittest.main()
