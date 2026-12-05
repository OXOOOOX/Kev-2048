import copy
import unittest

from kev2048_release.round15_review import epoch11_gate, score


class ReviewGateTests(unittest.TestCase):
    def fixture(self):
        panels = {
            "epoch9": {"64": {"strict_errors": 20, "mean_cost": .30},
                       "128": {"strict_errors": 20, "mean_cost": .30}},
            "epoch11": {"64": {"strict_errors": 18, "mean_cost": .29},
                        "128": {"strict_errors": 22, "mean_cost": .31}},
        }
        teacher = {"epoch9": {"all": {"hits": 576}}, "epoch11": {"all": {"hits": 566}}}
        return panels, teacher

    def test_every_guard_required(self):
        panels, teacher = self.fixture()
        self.assertTrue(epoch11_gate(panels, teacher)["advance_to_games"])
        for metric, value in (("strict_errors", 19), ("mean_cost", .30)):
            changed = copy.deepcopy(panels)
            changed["epoch11"]["64"][metric] = value
            self.assertFalse(epoch11_gate(changed, teacher)["advance_to_games"])
        teacher["epoch11"]["all"]["hits"] = 565
        self.assertFalse(epoch11_gate(panels, teacher)["advance_to_games"])

    def test_128_regression_blocks_early_improvement(self):
        panels, teacher = self.fixture()
        panels["epoch11"]["128"]["strict_errors"] = 23
        self.assertFalse(epoch11_gate(panels, teacher)["advance_to_games"])

    def test_costly_error_requires_both_thresholds(self):
        row = dict(board=[[64, 2, 0, 0]] + [[0] * 4] * 3, valid_moves=["left", "right"],
                   best_actions=["left"], action_values={"left": 1000., "right": 0.},
                   stage="early", episode_seed=1, max_tile=64)
        prediction = dict(predicted="right", probabilities=[.2, .8])
        metrics = score([row], [prediction])["64"]
        self.assertEqual(metrics["mean_cost"], 1)
        self.assertEqual(metrics["strict_errors"], 0)
        row["action_values"]["left"] = 10000.
        self.assertEqual(score([row], [prediction])["64"]["strict_errors"], 1)


if __name__ == "__main__":
    unittest.main()
