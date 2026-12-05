"""Check the nested sampling quotas and per-game isolation without training."""

from collections import Counter
import unittest

from kev2048_release import round7_data as data


class Round7DataTests(unittest.TestCase):
    def test_each_balanced_block_preserves_stage_source_and_tile_margins(self):
        fine_counts = {
            ("early", 32, "teacher"): 5,
            ("early", 32, "stock"): 11,
            ("early", 64, "teacher"): 7,
            ("early", 64, "stock"): 1,
            ("middle", 128, "teacher"): 6,
            ("middle", 128, "stock"): 2,
            ("middle", 256, "teacher"): 6,
            ("middle", 256, "stock"): 10,
        }
        blocks = data._blocks(fine_counts, 8)
        self.assertEqual(blocks, data._blocks(dict(reversed(list(fine_counts.items()))), 8))
        self.assertEqual({key: sum(block[key] for block in blocks) for key in fine_counts}, fine_counts)
        for block in blocks:
            with self.subTest(block=block):
                stage, source, tile = Counter(), Counter(), Counter()
                for (stage_key, tile_key, source_key), count in block.items():
                    stage[stage_key] += count
                    source[source_key] += count
                    tile[tile_key] += count
                self.assertEqual(stage, {"early": 3, "middle": 3})
                self.assertEqual(source, {"teacher": 3, "stock": 3})
                self.assertEqual(tile, {32: 2, 64: 1, 128: 1, 256: 2})

    def test_independent_choice_spreads_seeds_and_enforces_cross_tile_spacing(self):
        def row(tile, seed, ply, raw):
            return dict(max_tile=tile, episode_seed=seed, ply=ply, teacher_regret=raw, normalized_teacher_regret=.9)

        high = [
            row(64, 1, 8, 100),  # Conflicts with the scarce later category.
            row(64, 1, 5, 80),
            row(64, 1, 0, 90),
            row(64, 3, 6, 20),
            row(128, 1, 10, 110),
            row(128, 1, 20, 100),
            row(128, 2, 20, 70),
        ]
        self.assertEqual(data._select_independent(high, 2), [2, 3, 4, 6])
        with self.assertRaisesRegex(ValueError, "fixed spaced correction quota"):
            data._select_independent(high, 4)

    def test_invalid_output_ancestor_is_rejected_before_writing(self):
        with self.assertRaisesRegex(ValueError, "separate from every source"):
            data._paths("runs", "runs/preparation", "runs/preparation/dataset", "runs/correction/training-data")
