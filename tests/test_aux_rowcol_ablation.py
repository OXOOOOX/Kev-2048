"""Unit tests for Option 3 (Aux World-Model Head) vs Option 4 (RowColPause) ablation."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import unittest

import torch

from kev import model as kev_model
from kev2048_release.head_capacity.aux_rowcol_ablation import (
    AuxWorldModelHead,
    build_arg_parser,
    compute_aux_loss,
    compute_aux_slide_targets,
    encode_rowcol_pause,
    verify_ablation_seed_isolation,
)
from kev2048_release.head_capacity.dagger_bl import FRESH_DEV50_SEEDS


class _FakeTok:
    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return 9000 + kev_model.SPECIAL.index(tok_str)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + (ord(c) % 80) for c in text[:40]]


class _FakeModel:
    def encode(self, tok, rec: dict) -> dict:
        s_toks = tok.encode(rec["state"])
        s_ids = [tok.convert_tokens_to_ids(kev_model.SPECIAL[0])] + s_toks
        ids = list(s_ids)
        seg = [0] * len(s_ids)
        pos = list(range(len(s_ids)))
        opt = [kev_model.OPT_NONE] * len(s_ids)
        q = rec["questions"][0]
        q_id, o_id, c_id, d_id = (tok.convert_tokens_to_ids(t) for t in kev_model.SPECIAL[1:])
        ids.append(q_id)
        seg.append(1)
        pos.append(len(pos))
        opt.append(kev_model.OPT_NONE)
        opt_idx = []
        for idx, o in enumerate(q["options"]):
            sp = [o_id] + tok.encode(o)[:4] + [c_id]
            base = len(ids)
            ids.extend(sp)
            seg.extend([1] * len(sp))
            pos.extend(list(range(len(pos), len(pos) + len(sp))))
            opt.extend([idx] * len(sp))
            opt_idx.append(base + len(sp) - 1)
        ids.append(d_id)
        seg.append(1)
        pos.append(len(pos))
        opt.append(kev_model.OPT_DECIDE)
        return {
            "ids": ids,
            "seg": seg,
            "pos": pos,
            "opt": opt,
            "decide_idx": [len(ids) - 1],
            "opt_idx": [opt_idx],
            "state_tokens": len(s_ids),
            "state_truncated": False,
        }


class TestAuxRowColAblation(unittest.TestCase):
    def test_compute_aux_slide_targets_exact_physics(self) -> None:
        row = {
            "board": [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [64, 0, 0, 0],
                [64, 32, 0, 0],
            ],
            "valid_moves": ["up", "down", "left", "right"],
            "action_values": {"up": 100.0, "down": 180.0, "left": 200.0, "right": 150.0},
        }
        tgts = compute_aux_slide_targets(row)
        self.assertEqual(len(tgts), 4)
        # Moving up lifts 128 away from (3,0), breaking corner_kept=0; down merges 64+64 at (3,0), corner_kept=1
        self.assertEqual(tgts[0][4], 0.0)  # up loses corner
        self.assertEqual(tgts[1][4], 1.0)  # down keeps corner
        self.assertEqual(tgts[2][4], 1.0)  # left keeps corner
        self.assertEqual(tgts[2][3], 0.0)  # left is best -> cost=0
        self.assertEqual(tgts[0][3], 1.0)  # up is worst -> cost=1
        # down merges two 64s in col 0 into 128 -> delta_empty = +1, gain = 128
        self.assertAlmostEqual(tgts[1][1], 1.0 / 8.0, places=6)
        self.assertAlmostEqual(tgts[1][2], math.log1p(128) / 10.0, places=6)

    def test_aux_world_model_head_and_loss_grads(self) -> None:
        head = AuxWorldModelHead(hidden_dim=16, mlp_dim=32)
        h_d = torch.randn(16, requires_grad=True)
        h_o = torch.randn(3, 16, requires_grad=True)
        preds = head(h_d, h_o)
        self.assertEqual(preds.shape, (3, 5))
        tgt = torch.tensor([[0.5, 0.1, 0.2, 0.0, 1.0], [0.4, 0.0, 0.0, 0.3, 1.0], [0.4, 0.0, 0.0, 1.0, 0.0]])
        loss, metrics = compute_aux_loss(preds, tgt)
        loss.backward()
        self.assertIsNotNone(h_d.grad)
        self.assertIsNotNone(h_o.grad)
        self.assertGreater(float(h_d.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(h_o.grad.abs().sum().item()), 0.0)
        self.assertTrue(0.0 <= metrics["corner_acc"] <= 1.0)

    def test_encode_rowcol_pause_and_rows_of(self) -> None:
        row = {
            "board": [[2, 0, 0, 0], [16, 2, 0, 0], [32, 4, 4, 2], [64, 32, 16, 16]],
            "valid_moves": ["up", "left", "right"],
        }
        tok = _FakeTok()
        m = _FakeModel()
        enc0 = encode_rowcol_pause(tok, m, row, n_pause=0)
        enc4 = encode_rowcol_pause(tok, m, row, n_pause=4)
        self.assertEqual(len(enc4["ids"]), len(enc0["ids"]) + 4)
        self.assertEqual(enc4["decide_idx"], [len(enc4["ids"]) - 1])
        self.assertEqual(enc4["opt_idx"], enc0["opt_idx"])
        d_id = tok.convert_tokens_to_ids(kev_model.SPECIAL[4])
        self.assertEqual(enc4["ids"][-5:], [d_id] * 5)
        st_ids, st_pos, rows = kev_model.rows_of(enc4)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["decide"], len(rows[0]["ids"]) - 1)
        self.assertTrue(len(st_ids) == len(st_pos))

    def test_seed_isolation_and_no_forbidden_imports(self) -> None:
        iso = verify_ablation_seed_isolation(FRESH_DEV50_SEEDS)
        self.assertEqual(iso["final_test_seeds_used"], 0)
        self.assertEqual(iso["overlap_with_final_test"], 0)
        src = Path("src/kev2048_release/head_capacity/aux_rowcol_ablation.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn("preparation", node.module)
                self.assertNotIn("experiment", node.module)
        args = build_arg_parser().parse_args(["--mode", "short-trial", "--run-root", "runs/tmp-auxrc"])
        self.assertEqual(args.mode, "short-trial")


if __name__ == "__main__":
    unittest.main()
