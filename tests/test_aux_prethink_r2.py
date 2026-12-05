"""Unit tests for R2-warm-started PureAux vs RowColPreThinkAux ablation."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import unittest

import torch

from kev import model as kev_model
from kev2048_release.head_capacity.aux_prethink_r2 import (
    BLIND_DEV50_SEEDS,
    EXPECTED_THINK_TOKEN_ID,
    THINK_TOKEN,
    AuxWorldModelHead,
    build_arg_parser,
    compute_aux_loss,
    compute_aux_slide_targets,
    encode_rowcol_prethink,
    verify_blind_dev_seed_isolation,
)
from kev2048_release.head_capacity.dagger_bl import FRESH_DEV50_SEEDS


class _FakeTok:
    def convert_tokens_to_ids(self, tok_str: str) -> int:
        if tok_str == THINK_TOKEN:
            return EXPECTED_THINK_TOKEN_ID
        return 9000 + kev_model.SPECIAL.index(tok_str)

    def convert_ids_to_tokens(self, idx: int) -> str:
        if idx == EXPECTED_THINK_TOKEN_ID:
            return THINK_TOKEN
        return kev_model.SPECIAL[idx - 9000]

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
            "option_isolation": False,
            "decide_idx": [len(ids) - 1],
            "opt_idx": [opt_idx],
            "state_tokens": len(s_ids),
            "state_truncated": False,
        }


class TestAuxPreThinkR2(unittest.TestCase):
    def test_blind_dev_seed_isolation(self) -> None:
        iso = verify_blind_dev_seed_isolation(BLIND_DEV50_SEEDS)
        self.assertEqual(iso["final_test_seeds_used"], 0)
        self.assertEqual(iso["overlap_with_final_test"], 0)
        self.assertEqual(iso["overlap_with_plan_and_prior_cohorts"], 0)
        self.assertEqual(iso["eval_seed_count"], 50)

        with self.assertRaises(RuntimeError):
            verify_blind_dev_seed_isolation(BLIND_DEV50_SEEDS[:49] + [2611230200])
        with self.assertRaises(RuntimeError):
            verify_blind_dev_seed_isolation(BLIND_DEV50_SEEDS[:49] + [FRESH_DEV50_SEEDS[0]])

    def test_prethink_causal_layout_and_attention_mask(self) -> None:
        row = {
            "board": [[2, 0, 0, 0], [16, 2, 0, 0], [32, 4, 4, 2], [64, 32, 16, 16]],
            "valid_moves": ["up", "left", "right"],
        }
        tok = _FakeTok()
        m = _FakeModel()
        enc0 = encode_rowcol_prethink(tok, m, row, n_think=0)
        enc4 = encode_rowcol_prethink(tok, m, row, n_think=4)

        self.assertEqual(len(enc4["ids"]), len(enc0["ids"]) + 4)
        self.assertEqual(len(enc4["think_idx"]), 4)
        self.assertEqual(enc4["pos"], list(range(len(enc4["ids"]))))
        t0, t3 = enc4["think_idx"][0], enc4["think_idx"][-1]
        self.assertEqual(enc4["ids"][t0 : t3 + 1], [EXPECTED_THINK_TOKEN_ID] * 4)
        self.assertEqual(enc4["opt"][t0 : t3 + 1], [kev_model.OPT_NONE] * 4)
        self.assertLess(max(enc4["think_idx"]), min(enc4["opt_idx"][0]))
        self.assertEqual(enc4["decide_idx"], [len(enc4["ids"]) - 1])
        self.assertEqual(enc4["opt_idx"], [[x + 4 for x in enc0["opt_idx"][0]]])

        # Verify causal mask connectivity: every <opt> and <decide> sees all <think>, while <think> never sees <opt>
        mask = kev_model.branch_mask(enc4["seg"], device=torch.device("cpu"))[0, 0]
        for o_i in enc4["opt_idx"][0] + enc4["decide_idx"]:
            for th_i in enc4["think_idx"]:
                self.assertEqual(float(mask[o_i, th_i].item()), 0.0)
        for th_i in enc4["think_idx"]:
            for o_i in enc4["opt_idx"][0]:
                self.assertLess(float(mask[th_i, o_i].item()), -1e8)
            for s_i in range(enc4["state_tokens"]):
                self.assertEqual(float(mask[th_i, s_i].item()), 0.0)

        st_ids, st_pos, rows = kev_model.rows_of(enc4)
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(st_ids), len(st_pos))
        self.assertEqual(rows[0]["decide"], len(rows[0]["ids"]) - 1)

    def test_aux_hopts_only_grad_without_decide(self) -> None:
        head = AuxWorldModelHead(hidden_dim=16, mlp_dim=32)
        h_d = torch.randn(16, requires_grad=True)
        h_o = torch.randn(3, 16, requires_grad=True)
        preds = head(h_d.detach(), h_o)
        row = {
            "board": [[0, 0, 0, 0], [0, 0, 0, 0], [64, 0, 0, 0], [64, 32, 0, 0]],
            "valid_moves": ["up", "down", "left"],
            "action_values": {"up": 100.0, "down": 180.0, "left": 200.0},
        }
        tgt = torch.tensor(compute_aux_slide_targets(row), dtype=torch.float32)
        loss, metrics = compute_aux_loss(preds, tgt)
        loss.backward()
        self.assertIsNone(h_d.grad)
        self.assertIsNotNone(h_o.grad)
        self.assertGreater(float(h_o.grad.abs().sum().item()), 0.0)
        self.assertAlmostEqual(tgt[1][2].item(), math.log1p(128) / 10.0, places=6)
        self.assertTrue(0.0 <= metrics["corner_acc"] <= 1.0)

    def test_no_forbidden_imports_and_cli_parse(self) -> None:
        src = Path("src/kev2048_release/head_capacity/aux_prethink_r2.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn("preparation", node.module)
                self.assertNotIn("experiment", node.module)
        args = build_arg_parser().parse_args(["--mode", "short-trial", "--run-root", "runs/tmp-prethink"])
        self.assertEqual(args.mode, "short-trial")


if __name__ == "__main__":
    unittest.main()
