"""Check matched corrections with near ties and changes between two wrong moves."""

import unittest

from kev2048_release.round9_corrections import compare


class CorrectionPairsTest(unittest.TestCase):
    def test_source_strata_and_paired_hit_and_cost_changes(self):
        cases = [
            ("down", "right", "left"),
            ("right", "left", "down"),
            ("down", "down", "right"),
            ("right", "up", "left"),
            ("left", "right", "up"),
            ("up", "up", "down"),
            ("left", "right", "down"),
            ("up", "up", "left"),
        ]
        moves = ["up", "down", "left", "right"]
        best = ["up", "left"]

        def prediction(move):
            return dict(predicted=move, probabilities=[float(option == move) for option in moves],
                        best_hit=move in best, exact_hit=move == "up")

        rows, baselines, candidates = [], [], []
        for index in range(2000):
            source, baseline, candidate = cases[index] if index < len(cases) else ("up", "up", "up")
            tile, stage = (64, "early") if index < 600 else (128, "middle") if index < 1200 else (512, "late")
            rows.append(dict(board=[[0, 0, 0, 0], [0, tile, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                             valid_moves=moves, action_values={"up": 100, "down": 0, "left": 99.5, "right": 50},
                             action="up", best_actions=best, tie_epsilon=1, source_action=source,
                             source_best_hit=source in best, split="dev", stage=stage, episode_seed=index, ply=0,
                             source_policy="official" if index < 400 else "teacher"))
            baselines.append(prediction(baseline))
            candidates.append(prediction(candidate))

        result = compare(rows, baselines, candidates)
        panel = result["official_panel"]
        self.assertEqual(panel["source"]["wrong"], 4)
        for arm in ("baseline", "candidate"):
            self.assertEqual(
                [panel[arm][field] for field in ("hits", "corrected", "introduced_errors", "net_corrections")],
                [396, 2, 2, 0],
            )
        self.assertAlmostEqual(panel["baseline"]["mean_normalized_cost"], 2.5 / 400)
        self.assertAlmostEqual(panel["candidate"]["mean_normalized_cost"], 3.5 / 400)
        wrong, right = (panel["paired"][name] for name in ("source_wrong", "source_correct"))
        self.assertEqual(wrong["indices"], [0, 1, 2, 3])
        self.assertEqual(wrong["hit"], dict(improved=1, worsened=1, unchanged=2, both_hit=1, both_wrong=1))
        self.assertEqual(wrong["cost"], dict(improved=2, worsened=1, unchanged=1))
        self.assertEqual(right["hit"], dict(improved=1, worsened=1, unchanged=394, both_hit=393, both_wrong=1))
        self.assertEqual(right["cost"], dict(improved=1, worsened=2, unchanged=393))
        self.assertEqual(panel["boards"][0]["candidate"], dict(action="left", hit=True, normalized_cost=0.0))
        self.assertAlmostEqual(result["development"]["candidate"]["R"], .50 * 3.5 / 600)

        candidates[0] = dict(candidates[0], valid_moves=list(reversed(moves)))
        with self.assertRaisesRegex(ValueError, "index 0: prediction options"):
            compare(rows, baselines, candidates)
        candidates[0] = dict(prediction("left"), predicted="up")
        with self.assertRaisesRegex(ValueError, "index 0: prediction argmax"):
            compare(rows, baselines, candidates)
