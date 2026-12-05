"""Unit tests for P2 ExIt / DAgger-R3 driver (CPU-only, fast)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from kev2048_release.game import d4, flatten, legal
from kev2048_release.head_capacity.dagger_bl import FRESH_DEV50_SEEDS, TEACHER_DIR
from kev2048_release.head_capacity.exit_dagger_r3 import (
    EXIT_R3_DEV_SEEDS,
    EXIT_R3_TRAIN_SEEDS,
    build_arg_parser,
    extract_unique_boards_from_traces,
    label_candidates_multidepth,
    select_stage_balanced_candidates,
    verify_p2_seed_isolation,
)
from kev2048_release.head_capacity.online_rl_grpo import RL_TRAIN_SEEDS, RL_VAL_SEEDS


class TestExitDaggerR3(unittest.TestCase):
    def test_p2_seed_isolation_and_rejection(self) -> None:
        iso = verify_p2_seed_isolation(EXIT_R3_TRAIN_SEEDS, EXIT_R3_DEV_SEEDS, RL_VAL_SEEDS)
        self.assertEqual(iso["final_test_seeds_used"], 0)
        self.assertEqual(iso["overlap_with_final_test"], 0)
        self.assertEqual(iso["overlap_with_prior_cohorts"], 0)

        with self.assertRaises(RuntimeError):
            verify_p2_seed_isolation([2611230200], EXIT_R3_DEV_SEEDS, RL_VAL_SEEDS)
        with self.assertRaises(RuntimeError):
            verify_p2_seed_isolation([FRESH_DEV50_SEEDS[0]], EXIT_R3_DEV_SEEDS, RL_VAL_SEEDS)
        with self.assertRaises(RuntimeError):
            verify_p2_seed_isolation([RL_TRAIN_SEEDS[0]], EXIT_R3_DEV_SEEDS, RL_VAL_SEEDS)

    def test_extract_unique_boards_filters_d4_forbidden(self) -> None:
        b1 = [[0, 0, 2, 0], [0, 4, 8, 0], [16, 32, 64, 0], [128, 64, 32, 16]]
        # Horizontally flipped version of b1 — identical D4 equivalence class!
        b1_flip = [list(reversed(row)) for row in b1]
        b2 = [[0, 0, 0, 2], [0, 2, 4, 8], [16, 32, 64, 128], [512, 256, 128, 64]]

        with tempfile.TemporaryDirectory() as td:
            gdir = Path(td)
            tpath = gdir / "trace1.jsonl"
            with tpath.open("w", encoding="utf-8") as f:
                for turn, board in enumerate((b1, b1_flip, b2), start=1):
                    f.write(json.dumps({"turn": turn, "before": board, "action": "down"}) + "\n")
            eps = [{"seed": 123, "trace_rel": "trace1.jsonl"}]

            # Forbid b1's D4 class -> both b1 and b1_flip must be excluded, only b2 retained!
            forbidden = {d4(flatten(b1))}
            cands = extract_unique_boards_from_traces(eps, gdir, forbidden_d4=forbidden)
            self.assertEqual(len(cands), 1)
            self.assertEqual(cands[0]["max_tile"], 512)
            self.assertEqual(cands[0]["stage"], "late")

    def test_stage_balanced_selection_and_multidepth_labeling(self) -> None:
        b_late = [[0, 0, 2, 0], [0, 4, 8, 0], [16, 32, 64, 128], [512, 256, 128, 64]]
        b_early = [[0, 0, 0, 0], [0, 0, 2, 0], [0, 4, 8, 0], [32, 16, 8, 4]]
        cands = [
            {
                "board": b_late,
                "valid_moves": list(legal(flatten(b_late))),
                "stage": "late",
                "max_tile": 512,
                "empty_cells": 4,
                "source_seed": 1,
                "source_turn": 100,
            },
            {
                "board": b_early,
                "valid_moves": list(legal(flatten(b_early))),
                "stage": "early",
                "max_tile": 32,
                "empty_cells": 9,
                "source_seed": 1,
                "source_turn": 20,
            },
        ]
        sel = select_stage_balanced_candidates(cands, {"early": 1, "middle": 0, "late": 1}, seed=7)
        self.assertEqual(len(sel), 2)

        if (TEACHER_DIR / "teacher.dll").is_file():
            labeled = label_candidates_multidepth(sel, teacher_dir=TEACHER_DIR, late_depth=4)
            depths = {row["stage"]: row["teacher_depth"] for row in labeled}
            self.assertEqual(depths["early"], 3)
            self.assertEqual(depths["late"], 4)
            for row in labeled:
                self.assertIn(row["action"], row["valid_moves"])
                self.assertTrue(len(row["best_actions"]) >= 1)

    def test_parser_defaults(self) -> None:
        args = build_arg_parser().parse_args(["--out", "runs/p2-tmp"])
        self.assertEqual(args.late_depth, 4)
        self.assertAlmostEqual(args.aux_weight, 0.12)
        self.assertAlmostEqual(args.kl_anchor_weight, 0.35)


if __name__ == "__main__":
    unittest.main()
