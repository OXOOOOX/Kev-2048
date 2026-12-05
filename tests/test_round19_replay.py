import unittest

from kev2048_release.round19_replay import assess, schedule


class ReplayPilotTests(unittest.TestCase):
    def test_equal_budget_complete_coverage_and_exact_hard_quota(self):
        hard = list(range(0, 309, 3))
        for fraction in (None, .1, .2):
            rows = schedule(4000, hard, fraction, 96730100, 1)
            self.assertEqual(len(rows), 5120)
            self.assertEqual(set(rows), set(range(4000)))
            self.assertEqual(rows, schedule(4000, hard, fraction, 96730100, 1))
            self.assertNotEqual(rows, schedule(4000, hard, fraction, 96730100, 2))
            if fraction is not None:
                self.assertEqual(sum(i in set(hard) for i in rows), round(5120 * fraction))
        with self.assertRaises(ValueError):
            schedule(4000, hard, .5, 1, 1)

    def test_correction_without_retention_or_full_budget_cannot_pass(self):
        def result(cost, strict, hits=2300, epochs=10):
            return dict(completed_epochs=epochs, panel={"64": dict(mean_cost=cost, strict_errors=strict),
                        "128": dict(mean_cost=.23, strict_errors=8)},
                        train={"ordinary": dict(best_hits=hits, mean_normalized_cost=.15)})
        baseline, control = result(.32, 30), result(.31, 29)
        self.assertTrue(assess(result(.30, 28), control, baseline)["worth_confirmation"])
        self.assertFalse(assess(result(.30, 28, hits=2200), control, baseline)["worth_confirmation"])
        self.assertFalse(assess(result(.30, 28, epochs=4), control, baseline)["worth_confirmation"])
        self.assertFalse(assess(result(.31, 30), control, baseline)["worth_confirmation"])


if __name__ == "__main__":
    unittest.main()
