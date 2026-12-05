import unittest

from kev2048_release.gameplay_metrics import aggregate, compare, rank, summarize, wilson95


def episode(seed, score=100, tile=512, turn=10, stop="capped"):
    return {"seed": seed, "score": score, "max_tile": tile, "turn": turn, "stop": stop}


class GameplayMetricsTest(unittest.TestCase):
    def test_wilson_extremes_are_bounded(self):
        self.assertEqual(wilson95(0, 0), {"count": 0, "n": 0, "rate": 0.0, "lower": 0.0, "upper": 0.0})
        self.assertEqual(wilson95(0, 10)["lower"], 0.0)
        self.assertEqual(wilson95(10, 10)["upper"], 1.0)
        self.assertGreater(wilson95(10, 10)["lower"], 0.0)

    def test_aggregate_thresholds_scores_and_stops(self):
        rows = [episode(1, 10, 512), episode(2, 20, 1024), episode(3, 30, 2048, stop="target"),
                episode(4, 40, 4096, stop="target")]
        result = aggregate(rows)
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["tile_counts"], {512: 4, 1024: 3, 2048: 2})
        self.assertEqual(result["stop_counts"], {"capped": 2, "target": 2, "terminal": 0})
        self.assertEqual(result["scores"]["median"], 25)
        self.assertEqual(result["scores"]["p10"], 13)
        self.assertEqual(result["turns"]["mean"], 10)

    def test_validation_rejects_duplicates_incomplete_and_bad_goal_stop(self):
        with self.assertRaises(ValueError): aggregate([episode(1), episode(1)])
        with self.assertRaises(ValueError): aggregate([{"seed": 1, "score": 1}])
        with self.assertRaises(ValueError): aggregate([episode(1, tile=1024, stop="target")])
        with self.assertRaises(ValueError): aggregate([episode(1, tile=2048, stop="terminal")])
        with self.assertRaises(ValueError): aggregate([episode(1, tile=512, stop="unknown")])

    def test_compare_requires_same_seeds_and_is_deterministic(self):
        baseline = [episode(1, 100, 512), episode(2, 200, 2048, stop="target"), episode(3, 300, 512)]
        candidate = [episode(1, 130, 1024), episode(2, 210, 2048, stop="target"), episode(3, 250, 512)]
        result = compare(baseline, candidate, bootstrap_samples=200, seed=5)
        again = compare(baseline, candidate, bootstrap_samples=200, seed=5)
        self.assertEqual(result, again)
        self.assertEqual((result["candidate_only"], result["baseline_only"], result["both"], result["neither"]), (0, 0, 1, 2))
        self.assertEqual(result["score_difference"]["positive"], 2)
        self.assertEqual(result["score_difference"]["negative"], 1)
        with self.assertRaises(ValueError): compare(baseline, candidate[:-1])

    def test_sparse_exact_mcnemar_and_tie_ranking(self):
        baseline = [episode(1, 10, 512), episode(2, 10, 512), episode(3, 10, 512)]
        candidate = [episode(1, 10, 2048, stop="target"), episode(2, 10, 512), episode(3, 10, 512)]
        self.assertAlmostEqual(compare(baseline, candidate, bootstrap_samples=10)["mcnemar_exact_two_sided_p"], 1.0)
        tie_a = [episode(1, 100, 2048, stop="target")]
        tie_b = [episode(1, 100, 2048, stop="target")]
        self.assertEqual(rank({"b": tie_b, "a": tie_a}), ["a", "b"])
        with self.assertRaises(ValueError):
            rank({"official": tie_a, "candidate": tie_a + [episode(2)]})

    def test_summarize_builds_baseline_comparisons(self):
        arms = {"official": [episode(1)], "candidate": [episode(1, tile=1024)]}
        report = summarize(arms, bootstrap_samples=20)
        self.assertEqual(report["baseline"], "official")
        self.assertEqual(report["ranking"], ["candidate", "official"])
        self.assertIn("candidate", report["comparisons"])
        with self.assertRaises(ValueError):
            summarize({"candidate": arms["candidate"]})


if __name__ == "__main__":
    unittest.main()
