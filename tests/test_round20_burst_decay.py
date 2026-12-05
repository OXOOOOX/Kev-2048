import unittest

from kev2048_release.round19_replay import schedule
from kev2048_release.round20_burst_decay import ARMS, hard_fraction, learning_rate


class BurstDecayTests(unittest.TestCase):
    def test_rate_is_shared_monotone_and_has_locked_endpoints(self):
        rates = [learning_rate(e) for e in range(1, 11)]
        self.assertEqual(rates[:2], [2e-5, 2e-5])
        self.assertEqual(rates[5:], [2e-6] * 5)
        self.assertTrue(all(a >= b > 0 for a, b in zip(rates, rates[1:])))
        self.assertAlmostEqual(rates[2], 1.55e-5)
        with self.assertRaises(ValueError):
            learning_rate(11)

    def test_burst_shares_replay_prefix_and_exact_uniform_tail(self):
        hard = list(range(103))
        for epoch in (1, 2, 3, 6, 10):
            orders = {arm: schedule(4000, hard, hard_fraction(arm, epoch), 96730100, epoch) for arm in ARMS}
            match = "continuous5_decay" if epoch <= 2 else "uniform_decay"
            self.assertEqual(orders["burst5_decay"], orders[match])
            self.assertEqual(set(orders["burst5_decay"]), set(range(4000)))
            self.assertEqual(len(orders["burst5_decay"]), 5120)
            self.assertEqual(sum(i < 103 for i in orders["continuous5_decay"]), 256)


if __name__ == "__main__":
    unittest.main()
