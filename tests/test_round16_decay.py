"""Guarded window selection and paired stability gates."""

from copy import deepcopy
import statistics
import unittest

from kev2048_release.round16_decay import compare, late_stability, stable_selection


def screen(epoch, cost=.3, errors=5, eligible=True):
    return dict(epoch=epoch, eligible=eligible,
                panel={"64": dict(mean_cost=cost, strict_errors=errors),
                       "128": dict(mean_cost=.2, strict_errors=2)},
                teacher_panel={"all": dict(hits=600)})


class Round16DecayTests(unittest.TestCase):
    def test_window_uses_worst_cost_and_exports_actual_center(self):
        screens = [screen(e, .3) for e in range(11, 31)]
        # A lucky low epoch cannot beat a stable window with the same worst cost.
        screens[0]["panel"]["64"]["mean_cost"] = .4
        screens[1]["panel"]["64"]["mean_cost"] = .01
        selected = stable_selection(screens)["selected"]
        self.assertEqual(selected["window_epochs"], [12, 13, 14])
        self.assertEqual(selected["epoch"], 13)
        self.assertIs(selected["center"], screens[2])
        self.assertEqual(selected["selection_key"][0], .3)

    def test_all_three_guards_consecutive_epochs_and_earliest_tie(self):
        screens = [screen(e) for e in range(9, 31)]
        screens[4]["eligible"] = False  # epoch13 invalidates windows ending13,14,15
        result = stable_selection(screens)
        self.assertEqual(result["selected"]["window_epochs"], [14, 15, 16])
        self.assertNotIn(14, [x["window_epochs"][-1] for x in result["eligible_windows"]])
        self.assertIsNone(stable_selection([screen(11), screen(13), screen(14)])["selected"])
        with self.assertRaises(ValueError):
            stable_selection([screen(11), screen(11)])

    def test_late_stability_counts_only_nine_aligned_max64_transitions(self):
        rows = [{"board": [[64, 0], [0, 0]]}, {"board": [[128, 0], [0, 0]]}]
        screens = [screen(e, e / 100, e % 3) for e in range(21, 31)]
        predictions = {str(e): [dict(predicted="up" if e % 2 else "down", probabilities=[.8, .2]),
                                dict(predicted=str(e), probabilities=[.6, .4])] for e in range(21, 31)}
        result = late_stability(screens, predictions, rows)
        self.assertEqual(len(result["adjacent_transitions"]), 9)
        self.assertEqual(result["mean_adjacent_flips"], 1)
        self.assertEqual(result["mean_large_margin_flips"], 1)
        self.assertEqual(result["max64_rows"], 1)
        self.assertEqual(result["cost_population_std"], statistics.pstdev(e / 100 for e in range(21, 31)))
        predictions["24"][0]["probabilities"] = [.505, .495]
        result = late_stability(screens, predictions, rows)
        self.assertAlmostEqual(result["mean_large_margin_flips"], 7 / 9)

    def test_gate_requires_both_stability_and_center_quality(self):
        control = dict(selected=dict(center=screen(18)),
                       late_stability=dict(cost_population_std=.04, mean_adjacent_flips=40.))
        decay = deepcopy(control)
        decay["late_stability"] = dict(cost_population_std=.03, mean_adjacent_flips=30.)
        self.assertTrue(compare(control, decay)["pass_gate"])
        decay["selected"]["center"]["panel"]["64"]["mean_cost"] += .001
        self.assertFalse(compare(control, decay)["pass_gate"])
        decay["selected"] = None
        self.assertFalse(compare(control, decay)["pass_gate"])
