"""Unit tests for C1 zero-training anti-diagonal mirror TTA-2 ablation."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

from kev2048_release.head_capacity.canonical_d4 import (
    DIRECTIONS,
    inverse_action,
    predict_canonical_bl_batch,
    transform_action,
    transform_board,
)
from kev2048_release.head_capacity.dagger_bl import FRESH_DEV50_SEEDS
from kev2048_release.head_capacity.tta2_ablation import (
    MIRROR_TID,
    _select_best_tta2_variant,
    blend_canon_and_mirror_probs,
    build_arg_parser,
    predict_canonical_bl_tta2_batch,
    should_trigger_tta2,
    verify_tta2_seed_isolation,
)


class _FakeReloaded:
    """Deterministic fake model scoring boards by preferred canonBL directions."""

    def __init__(self, weights: dict[str, float]):
        self.weights = weights
        self.calls: list[int] = []

    def predict_rows(self, rows: list[dict], batch_size: int = 16) -> list[dict]:
        self.calls.append(len(rows))
        out = []
        for r in rows:
            vm = list(r["valid_moves"])
            # Distinguish boards by top-left vs bottom-row density slightly
            b = r["board"]
            bias = 0.05 if b[3][1] >= b[2][0] else -0.05
            raw = []
            for d in vm:
                score = self.weights.get(d, 0.1) + (bias if d == "down" else 0.0)
                raw.append(max(1e-4, score))
            s = sum(raw)
            probs = [x / s for x in raw]
            pred = vm[max(range(len(probs)), key=probs.__getitem__)]
            out.append({"valid_moves": vm, "probabilities": probs, "predicted": pred})
        return out


class TestTta2Ablation(unittest.TestCase):
    def test_mirror_tid7_involution_and_action_map(self) -> None:
        b = [
            [2, 4, 8, 16],
            [0, 32, 64, 4],
            [128, 16, 8, 2],
            [512, 256, 32, 4],
        ]
        mb = transform_board(b, MIRROR_TID)
        self.assertEqual(transform_board(mb, MIRROR_TID), b)
        self.assertEqual(mb[3][0], b[3][0])
        self.assertEqual(mb[3][1], b[2][0])
        self.assertEqual(mb[2][0], b[3][1])
        for d in DIRECTIONS:
            self.assertEqual(inverse_action(d, MIRROR_TID), transform_action(d, MIRROR_TID))

    def test_gates_and_blending(self) -> None:
        tie_board = [[0, 0, 0, 0], [0, 0, 0, 0], [128, 0, 0, 0], [512, 128, 0, 0]]
        boundary_board = [[0, 0, 0, 0], [0, 0, 0, 0], [128, 0, 0, 0], [512, 256, 0, 0]]
        strong_row_board = [[0, 0, 0, 0], [0, 0, 0, 0], [64, 0, 0, 0], [512, 256, 0, 0]]

        self.assertFalse(should_trigger_tta2(tie_board, "never"))
        self.assertTrue(should_trigger_tta2(strong_row_board, "always"))
        self.assertTrue(should_trigger_tta2(tie_board, "tie"))
        self.assertFalse(should_trigger_tta2(boundary_board, "tie"))
        self.assertTrue(should_trigger_tta2(boundary_board, "boundary"))
        self.assertFalse(should_trigger_tta2(strong_row_board, "boundary"))

        # down <-> left, up <-> right under tid=7
        blended, chosen = blend_canon_and_mirror_probs(
            ["up", "down", "left", "right"],
            [0.1, 0.5, 0.3, 0.1],
            ["up", "down", "left", "right"],
            [0.2, 0.4, 0.2, 0.2],
            w_mirror=0.5,
        )
        # up<-right(0.2)=0.15, down<-left(0.2)=0.35, left<-down(0.4)=0.35, right<-up(0.2)=0.15
        self.assertAlmostEqual(sum(blended), 1.0, places=7)
        self.assertAlmostEqual(blended[0], 0.15, places=6)
        self.assertAlmostEqual(blended[1], 0.35, places=6)
        self.assertAlmostEqual(blended[2], 0.35, places=6)
        self.assertAlmostEqual(blended[3], 0.15, places=6)
        self.assertEqual(chosen, "down")

    def test_batch_tta2_zero_weight_parity_and_boundary_calls(self) -> None:
        b1 = [[0, 0, 0, 2], [0, 0, 0, 4], [128, 8, 2, 0], [512, 256, 32, 4]]
        b2 = [[0, 0, 0, 2], [0, 0, 0, 4], [64, 8, 2, 0], [512, 256, 32, 4]]
        boards = [b1, b2]
        valids = [["up", "down", "left", "right"], ["up", "down", "left", "right"]]

        m_ref = _FakeReloaded({"up": 0.1, "down": 0.5, "left": 0.3, "right": 0.1})
        ref = predict_canonical_bl_batch(m_ref, boards, valids, batch_size=2)
        m_zero = _FakeReloaded({"up": 0.1, "down": 0.5, "left": 0.3, "right": 0.1})
        out0 = predict_canonical_bl_tta2_batch(m_zero, boards, valids, w_mirror=0.0, gate="never", batch_size=2)
        self.assertEqual(m_zero.calls, [2])
        for rp, tp in zip(ref, out0, strict=True):
            self.assertEqual(rp["predicted"], tp["predicted"])
            self.assertFalse(tp["tta2_triggered"])
            self.assertEqual(rp["probabilities"], tp["probabilities"])

        # Symmetric-diagonal opening board with tid != 0 where down and left tie identically under w_mirror=0.5
        sym_top_right = [[0, 0, 2, 2], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        m_tie = _FakeReloaded({"up": 0.1, "down": 0.4, "left": 0.4, "right": 0.1})
        out_tie = predict_canonical_bl_tta2_batch(
            m_tie, [sym_top_right], [["up", "down", "left", "right"]], w_mirror=0.5, gate="always", batch_size=1
        )
        self.assertEqual(len(out_tie), 1)
        self.assertEqual(out_tie[0]["predicted"], "up")  # tied moves sorted in orig_valid order -> deterministic max

        m_bound = _FakeReloaded({"up": 0.1, "down": 0.5, "left": 0.3, "right": 0.1})
        outb = predict_canonical_bl_tta2_batch(m_bound, boards, valids, w_mirror=0.5, gate="boundary", batch_size=2)
        # First board triggers (256 <= 2*128), second board does not (256 > 2*64)
        self.assertEqual(m_bound.calls, [2, 1])
        self.assertTrue(outb[0]["tta2_triggered"])
        self.assertFalse(outb[1]["tta2_triggered"])

    def test_seed_isolation_and_no_forbidden_imports(self) -> None:
        iso = verify_tta2_seed_isolation(FRESH_DEV50_SEEDS)
        self.assertEqual(iso["final_test_seeds_used"], 0)
        self.assertEqual(iso["overlap_with_final_test"], 0)
        src = Path("src/kev2048_release/head_capacity/tta2_ablation.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn("preparation", node.module)
                self.assertNotIn("experiment", node.module)
        args = build_arg_parser().parse_args(["--mode", "short-trial", "--run-root", "runs/tmp-tta2"])
        self.assertEqual(args.mode, "short-trial")

        mock_rep = {
            "R2_tta2_avg": {"dev_full_512": {"mean_cost": 0.145, "best_hits": 300}, "onpolicy_dev_256": {"mean_cost": 0.115}},
            "R2_tta2_w75": {"dev_full_512": {"mean_cost": 0.141, "best_hits": 312}, "onpolicy_dev_256": {"mean_cost": 0.109}},
            "R2_tta2_boundary": {"dev_full_512": {"mean_cost": 0.142, "best_hits": 310}, "onpolicy_dev_256": {"mean_cost": 0.110}},
            "R2_tta2_tie": {"dev_full_512": {"mean_cost": 0.130, "best_hits": 320, "flip_rate_vs_single": 0.01}, "onpolicy_dev_256": {"mean_cost": 0.100}},
        }
        self.assertEqual(_select_best_tta2_variant(mock_rep), "R2_tta2_w75")


if __name__ == "__main__":
    unittest.main()
