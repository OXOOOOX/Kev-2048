"""Verify the strict per-game spacing allocation and matched replacement map."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kev2048_release import round12_data as data


def row(seed, ply, high):
    return dict(episode_seed=seed, ply=ply, stage="early", source_best_hit=False,
                normalized_teacher_regret=.9 if high else .49, teacher_regret=10000)


class Round12DataTests(unittest.TestCase):
    def test_exact_two_bucket_allocation_can_avoid_nearby_competing_moves(self):
        candidates = [row(1, 0, True), row(1, 1, False), row(1, 6, False),
                      row(2, 0, True), row(2, 1, False),
                      row(3, 0, False), row(3, 5, False)]
        selected = data._choose_stage(candidates, 2)
        self.assertEqual(Counter(data._high(item) for item in selected), Counter({True: 2, False: 2}))
        for plies in data._plies(selected).values():
            self.assertTrue(all(b - a >= data.SPACING for a, b in zip(plies, plies[1:])))
        impossible = [row(1, 0, True), row(1, 5, True), row(1, 1, False), row(1, 6, False)]
        self.assertIsNone(data._choose_stage(impossible, 2))

    def test_replacement_matches_max_tile_without_using_late_rows(self):
        baseline = [dict(stage=stage, max_tile=tile)
                    for stage, tile in [("early", 32), ("late", 512), ("early", 64), ("middle", 128),
                                        ("middle", 256), ("early", 64)]]
        additions = [dict(stage="early", max_tile=64), dict(stage="middle", max_tile=128),
                     dict(stage="early", max_tile=16)]
        matched = data._replacement(baseline, additions)
        self.assertEqual(data._replacement(baseline, additions), matched)
        self.assertEqual(len(matched), len(additions))
        self.assertEqual(sum(baseline[item["index"]]["max_tile"] == additions[item["new_index"]]["max_tile"]
                             for item in matched), 2)
        self.assertTrue(all(baseline[item["index"]]["stage"] == additions[item["new_index"]]["stage"] for item in matched))
        self.assertNotIn(1, [item["index"] for item in matched])

    def test_manifest_preserves_the_final_seed_hash_from_collection_plan(self):
        holdout_sha = "1" * 64
        context = dict(final_seed_list_sha256=holdout_sha, teacher_depth=3, teacher_dll_sha256="2" * 64)
        selected = dict(row(data.FIRST_SEED, 0, True), max_tile=64, source_policy=data.POLICY)
        original = [dict(selected, source_policy="teacher")]
        pool = SimpleNamespace(rows=[selected], traces={str(data.FIRST_SEED): {"stop": "terminal"}}, protection={})
        with patch.object(data, "digest", return_value="3" * 64):
            manifest = data._report(Path("fixture"), context, original, [selected], [selected],
                                    [{"index": 0, "new_index": 0}], pool)
        self.assertEqual(manifest["final_test_seed_list_sha256"], holdout_sha)
        self.assertEqual(manifest["final_test_seeds_used"], 0)
