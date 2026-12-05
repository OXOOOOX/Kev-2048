"""Unit tests for Plan A+B D4 BL canonicalization, batched canonical wrapper, labels, & seed isolation."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import random
import re
import unittest

from kev2048_release.data import read
from kev2048_release.game import legal, nested, slide
from kev2048_release.head_capacity.canonical_d4 import (
    DIRECTIONS,
    INVERSE_TID,
    canonicalize_board_bl,
    canonicalize_row_bl,
    inverse_action,
    predict_canonical_bl_batch,
    transform_action,
    transform_board,
)
from kev2048_release.head_capacity.explore_8h import safe_trial_label
from kev2048_release.head_capacity.explore_ab import CONFIRM_SEEDS, PLAN_B_ARM_SPECS


class _DummyReloaded:
    """Deterministic mock of ReloadedArmModel outputting fixed scores per canonical direction."""

    def __init__(self, canon_scores: dict[str, float]):
        self.canon_scores = canon_scores
        self.calls: list[list[dict]] = []

    def predict_rows(self, rows: list[dict], batch_size: int = 8) -> list[dict]:
        self.calls.append(rows)
        out = []
        for r in rows:
            moves = r["valid_moves"]
            vals = [self.canon_scores[m] for m in moves]
            mx = max(vals)
            exps = [pow(2.718281828459045, v - mx) for v in vals]
            s = sum(exps)
            probs = [e / s for e in exps]
            pred = moves[max(range(len(probs)), key=probs.__getitem__)]
            out.append({"predicted": pred, "probabilities": probs, "logits": vals})
        return out


class TestExploreAB(unittest.TestCase):
    def test_d4_group_bijections_and_inverses(self):
        board = [[4 * r + c for c in range(4)] for r in range(4)]
        seen = set()
        for tid in range(8):
            tb = transform_board(board, tid)
            seen.add(tuple(tuple(row) for row in tb))
            self.assertEqual(transform_board(tb, INVERSE_TID[tid]), board)
            for d in DIRECTIONS:
                fwd = transform_action(d, tid)
                self.assertIn(fwd, DIRECTIONS)
                self.assertEqual(inverse_action(fwd, tid), d)
        self.assertEqual(len(seen), 8)

    def test_exact_2048_slide_and_legal_equivariance(self):
        rng = random.Random(20261125)
        vals = [0, 0, 2, 4, 8, 16, 32, 64, 128, 256]
        for _ in range(50):
            board = [[rng.choice(vals) for _ in range(4)] for _ in range(4)]
            flat = tuple(v for line in board for v in line)
            orig_legal = set(legal(flat))
            if not orig_legal:
                continue
            for tid in range(8):
                tb = transform_board(board, tid)
                t_flat = tuple(v for line in tb for v in line)
                t_legal = list(legal(t_flat))
                mapped_legal = [d for d in DIRECTIONS if inverse_action(d, tid) in orig_legal]
                self.assertEqual(t_legal, mapped_legal)
                for m in orig_legal:
                    s_orig, g_orig = slide(flat, m)
                    s_trans, g_trans = slide(t_flat, transform_action(m, tid))
                    self.assertEqual(g_trans, g_orig)
                    self.assertEqual(nested(s_trans), transform_board(nested(s_orig), tid))

    def test_canonicalize_board_bl_invariants_and_idempotence(self):
        # Corner max tile -> (3, 0), adjacent heavier along bottom row (3, 1) >= (2, 0)
        b_tr = [[2, 4, 32, 256], [0, 0, 8, 16], [0, 0, 2, 4], [0, 0, 0, 2]]
        cb, tid = canonicalize_board_bl(b_tr)
        self.assertEqual(cb[3][0], 256)
        self.assertGreaterEqual(cb[3][1], cb[2][0])
        self.assertEqual(canonicalize_board_bl(cb), (cb, 0))
        self.assertEqual(transform_board(b_tr, tid), cb)

        # Edge max tile -> (3, 1)
        b_edge = [[0, 64, 2, 0], [0, 4, 0, 0], [0, 0, 2, 0], [0, 0, 0, 0]]
        cb_edge, _ = canonicalize_board_bl(b_edge)
        self.assertEqual(cb_edge[3][1], 64)
        self.assertEqual(canonicalize_board_bl(cb_edge), (cb_edge, 0))

        # Interior max tile -> (2, 1)
        b_int = [[0, 0, 0, 0], [0, 4, 32, 0], [0, 2, 0, 0], [0, 0, 0, 0]]
        cb_int, _ = canonicalize_board_bl(b_int)
        self.assertEqual(cb_int[2][1], 32)
        self.assertEqual(canonicalize_board_bl(cb_int), (cb_int, 0))

        # Random boards with duplicates & ties
        rng = random.Random(96730100)
        for _ in range(100):
            rb = [[rng.choice([0, 2, 4, 8, 16, 32]) for _ in range(4)] for _ in range(4)]
            cb_r, _ = canonicalize_board_bl(rb)
            self.assertEqual(canonicalize_board_bl(cb_r), (cb_r, 0))

    def test_canonicalize_real_dev512_rows_preserves_teacher_semantics(self):
        dev_rows = read(Path("runs/head-capacity-20261124-1812/data/dev-full-512.jsonl"))[:64]
        for r in dev_rows:
            cr = canonicalize_row_bl(r)
            self.assertEqual(sorted(cr["action_values"].values()), sorted(r["action_values"].values()))
            self.assertEqual(len(cr["best_actions"]), len(r["best_actions"]))
            self.assertIn(cr["action"], cr["best_actions"])
            self.assertEqual(cr["stage"], r["stage"])
            self.assertEqual(cr["max_tile"], r["max_tile"])
            tid = cr["d4_transform_id"]
            for m in r["valid_moves"]:
                self.assertEqual(cr["action_values"][transform_action(m, tid)], r["action_values"][m])

    def test_predict_canonical_bl_batch_inverse_permutation(self):
        # Board with max tile in top-right (0,3) and all 4 moves legal
        b_tr = [[4, 4, 16, 128], [2, 2, 8, 32], [0, 0, 2, 4], [2, 0, 0, 2]]
        valid = list(legal(tuple(v for line in b_tr for v in line)))
        self.assertEqual(len(valid), 4)
        dummy = _DummyReloaded({"left": 3.0, "down": 1.0, "right": -2.0, "up": -3.0})
        res = predict_canonical_bl_batch(dummy, [b_tr], [valid], batch_size=2)[0]
        tid = res["d4_transform_id"]
        self.assertEqual(transform_action(res["predicted"], tid), "left")
        self.assertAlmostEqual(sum(res["probabilities"]), 1.0, places=6)
        self.assertEqual(res["predicted"], valid[max(range(len(valid)), key=res["probabilities"].__getitem__)])

    def test_no_direct_preparation_or_experiment_imports_and_safe_labels(self):
        for path_str in (
            "src/kev2048_release/head_capacity/canonical_d4.py",
            "src/kev2048_release/head_capacity/explore_ab.py",
        ):
            tree = ast.parse(Path(path_str).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertNotIn("preparation", mod)
                    self.assertNotIn("experiment", mod)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("preparation", alias.name)
                        self.assertNotIn("experiment", alias.name)

        safe_re = re.compile(r"^[\w -]{1,80}$")
        for sp in PLAN_B_ARM_SPECS:
            self.assertRegex(sp["trial_id"], safe_re)
            self.assertRegex(safe_trial_label(sp["arm"], sp["trial_id"], 96730100), safe_re)
            self.assertRegex(f"planB_{sp['trial_id']}", safe_re)

        plan = json.loads(Path("runs/preparation-20261123/plan.json").read_text(encoding="utf-8"))
        final_test_seeds = set(plan["seeds"]["final_test"])
        self.assertEqual(len(final_test_seeds), 500)
        self.assertEqual(set(CONFIRM_SEEDS) & final_test_seeds, set())


if __name__ == "__main__":
    unittest.main()
