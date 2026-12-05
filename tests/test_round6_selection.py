from copy import deepcopy
from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class Round6SelectionTest(unittest.TestCase):
    def test_guards_precede_r_and_ties_pick_earlier(self):
        from kev2048_release.round6_selection import EPOCHS, select_epoch

        ref = dict(R=.25, stages=dict(early=dict(mean_cost=.30), middle=dict(mean_cost=.28), late=dict(best_rate=.65)))
        screens = {epoch: deepcopy(ref) for epoch in EPOCHS}
        screens[6].update(R=.18)
        screens[6]["stages"]["middle"]["mean_cost"] = .29
        screens[10]["R"] = screens[18]["R"] = .22
        result = select_epoch(screens, ref)
        self.assertEqual((result["selected_epoch"], result["lowest_R_epoch"], result["eligible"]), (10, 6, True))
        for screen in screens.values():
            screen["stages"]["late"]["best_rate"] = .61
        result = select_epoch(screens, ref)
        self.assertIsNone(result["selected_epoch"])
        self.assertFalse(result["eligible"])
        with self.assertRaises(ValueError):
            select_epoch({6: screens[6]}, ref)

    def test_order_panel_compares_named_probabilities_and_discloses_flips(self):
        from kev2048_release.round6_selection import panel_measurements

        actions = ["up", "down", "left", "right"]
        row = dict(valid_moves=actions, board=[[0]*4]*4, episode_seed=1, ply=16, stage="early",
                   action_values=dict(up=1, down=2, left=0, right=4), best_actions=["right"])
        original = [dict(predicted="right", probabilities=[.1, .15, .25, .5])]
        other = dict(reverse=([dict(row, valid_moves=actions[::-1])],
                              [dict(predicted="right", probabilities=[.5, .25, .15, .1])]),
                     cycle=([dict(row, valid_moves=actions[1:] + actions[:1])],
                            [dict(predicted="down", probabilities=[.5, .25, .15, .1])]))
        summary, detail = panel_measurements([row], original, other)
        self.assertEqual(summary["reverse"]["all"]["mean_total_variation"], 0)
        self.assertEqual(summary["cycle"]["early"]["flips"], 1)
        self.assertEqual(summary["cycle"]["all"]["mean_cost"], .5)
        self.assertEqual(detail[0]["views"]["cycle"]["probabilities"]["down"], .5)
        other["cycle"][0][0]["ply"] += 1
        with self.assertRaises(ValueError):
            panel_measurements([row], original, other)

    def test_only_complete_paired_100_can_replace_and_ties_keep_incumbent(self):
        from kev2048_release.round6_selection import CONTROL, incumbent

        rows = [dict(seed=i, score=100, max_tile=128, turn=20, stop="terminal") for i in range(100)]
        reference = {CONTROL: rows}
        tie = dict(candidate_games=100, stage="full_100", results={"tie": rows[::-1]})
        win = dict(candidate_games=100, stage="full_100", results={"win": [dict(rows[0], max_tile=512), *rows[1:]]})
        partial = dict(candidate_games=30)
        self.assertEqual(incumbent(reference, [("partial", partial), ("tie", tie)])["selected"], CONTROL)
        self.assertEqual(incumbent(reference, [("win", win), ("tie", tie)])["selected"], "win")
        bad = deepcopy(win)
        bad["results"]["win"][-1]["seed"] = 200
        with self.assertRaises(ValueError):
            incumbent(reference, [("win", bad)])


if __name__ == "__main__":
    unittest.main()
