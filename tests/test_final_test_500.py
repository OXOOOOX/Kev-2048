"""Unit tests for Route B sealed 500-seed final test driver."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

from kev2048_release.head_capacity.canonical_d4 import predict_canonical_bl_batch
from kev2048_release.head_capacity.explore_8h_p3 import FINAL_TEST_IDENTITY
from kev2048_release.head_capacity.final_test_500 import (
    NON_FINAL_SHORT_TRIAL_SEEDS,
    build_arg_parser,
    compute_paired_final_stats,
    load_and_verify_final_test_seeds,
    verify_arm_checkpoints,
)


class TestFinalTest500(unittest.TestCase):
    def test_load_and_verify_sealed_seeds_and_short_trial_disjoint(self) -> None:
        seeds, actual_id = load_and_verify_final_test_seeds()
        self.assertEqual(len(seeds), 500)
        self.assertEqual(len(set(seeds)), 500)
        self.assertEqual(actual_id, FINAL_TEST_IDENTITY)
        self.assertEqual(set(NON_FINAL_SHORT_TRIAL_SEEDS) & set(seeds), set())

    def test_verify_arm_checkpoints_hashes(self) -> None:
        manifest = verify_arm_checkpoints()
        self.assertFalse(manifest["S0"]["canonical_bl"])
        self.assertTrue(manifest["DAgger_BL_R2_Full24_1ep"]["canonical_bl"])
        self.assertEqual(len(manifest["S0"]["head_sha256"]), 64)
        self.assertEqual(len(manifest["DAgger_BL_R2_Full24_1ep"]["head_sha256"]), 64)
        self.assertEqual(len(manifest["DAgger_BL_R2_Full24_1ep"]["adapter_sha256"]), 64)

    def test_compute_paired_final_stats(self) -> None:
        cand = [
            {"seed": 1, "score": 4000, "max_tile": 512, "steps": 300, "stop_reason": "natural_terminal", "exception": None},
            {"seed": 2, "score": 3000, "max_tile": 256, "steps": 250, "stop_reason": "natural_terminal", "exception": None},
            {"seed": 3, "score": 2000, "max_tile": 128, "steps": 180, "stop_reason": "natural_terminal", "exception": None},
            {"seed": 4, "score": 1500, "max_tile": 128, "steps": 150, "stop_reason": "natural_terminal", "exception": None},
        ]
        ref = [
            {"seed": 1, "score": 2000, "max_tile": 128, "steps": 180, "stop_reason": "natural_terminal", "exception": None},
            {"seed": 2, "score": 1800, "max_tile": 128, "steps": 170, "stop_reason": "natural_terminal", "exception": None},
            {"seed": 3, "score": 1000, "max_tile": 64, "steps": 110, "stop_reason": "natural_terminal", "exception": None},
            {"seed": 4, "score": 1700, "max_tile": 128, "steps": 160, "stop_reason": "natural_terminal", "exception": None},
        ]
        res = compute_paired_final_stats(cand, ref, "cand_vs_ref", n_resamples=1000)
        self.assertEqual(res["paired_wins"], 3)
        self.assertEqual(res["paired_losses"], 1)
        self.assertAlmostEqual(res["win_rate"], 0.75)
        b = res["paired_bootstrap_score_diff"]
        self.assertAlmostEqual(b["mean_diff"], 1000.0)
        self.assertLessEqual(b["ci99_low"], b["ci95_low"])
        self.assertGreaterEqual(b["ci99_high"], b["ci95_high"])
        self.assertGreater(b["paired_cohens_d"], 0.0)
        self.assertEqual(res["milestone_contingency"]["256"]["cand_only"], 2)
        self.assertEqual(res["milestone_contingency"]["128"]["both"], 3)

    def test_no_forbidden_imports_and_cli(self) -> None:
        src = Path("src/kev2048_release/head_capacity/final_test_500.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn("preparation", node.module)
                self.assertNotIn("experiment", node.module)
        args = build_arg_parser().parse_args(["--mode", "short-trial", "--run-root", "runs/tmp-final500"])
        self.assertEqual(args.mode, "short-trial")

    def test_predict_canonical_bl_batch_exact_tie_and_mismatch_guard(self) -> None:
        # Board with max tile at TR -> non-identity D4 transform; exact tie between two max probabilities.
        board = [[0, 0, 2, 16], [0, 0, 0, 4], [0, 0, 0, 2], [0, 0, 0, 0]]
        valid = ["up", "down", "left", "right"]

        class _TieModel:
            def predict_rows(self, rows, batch_size=30):
                vm = list(rows[0]["valid_moves"])
                # Create an exact tie across down & left so canon_valid order differs from orig_valid order under rotation
                probs = [0.1 if d in ("up", "right") else 0.4 for d in vm]
                pred = vm[max(range(len(probs)), key=probs.__getitem__)]
                return [{"valid_moves": vm, "probabilities": probs, "predicted": pred}]

        out = predict_canonical_bl_batch(_TieModel(), [board], [valid], batch_size=1)
        self.assertEqual(len(out), 1)
        probs_out = out[0]["probabilities"]
        self.assertEqual(out[0]["predicted"], valid[max(range(len(probs_out)), key=probs_out.__getitem__)])

        class _BadModel:
            def predict_rows(self, rows, batch_size=30):
                vm = list(rows[0]["valid_moves"])
                probs = [0.7, 0.1, 0.1, 0.1]
                return [{"valid_moves": vm, "probabilities": probs, "predicted": vm[-1]}]

        with self.assertRaises(RuntimeError):
            predict_canonical_bl_batch(_BadModel(), [board], [valid], batch_size=1)


if __name__ == "__main__":
    unittest.main()
