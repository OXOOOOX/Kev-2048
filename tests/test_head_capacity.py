"""Targeted unit tests for head-capacity models, LR schedule, metrics, decisions, and RNG isolation."""

from __future__ import annotations

import math
import unittest

import torch

from kev2048_release.head_capacity.decisions import (
    check_fast_dev_growth,
    check_scale_growth,
    decide_after_epoch5,
    decide_after_epoch10,
    decide_full_dev_game_screen,
    lr_multiplier,
    select_best_candidate,
)
from kev2048_release.head_capacity.metrics import evaluate_predictions
from kev2048_release.head_capacity.models import EXPECTED_PARAMS, EnhancedPointerHead


class TestHeadCapacityPrimitives(unittest.TestCase):
    def test_h1_param_count_zero_init_and_rng_isolation(self):
        from kev.model import PointerHead

        base = PointerHead(1024, 256)
        torch.manual_seed(12345)
        ref_rand_before = torch.rand(4)
        torch.manual_seed(12345)
        h1 = EnhancedPointerHead(base, init_seed=96730100 + 10000)
        ref_rand_after = torch.rand(4)
        self.assertTrue(torch.equal(ref_rand_before, ref_rand_after))

        total = sum(p.numel() for p in h1.parameters())
        self.assertEqual(total, EXPECTED_PARAMS["H1"])

        # Step 0 must equal base PointerHead exactly (zero-initialized out_proj)
        h_pad = torch.randn(2, 16, 1024)
        lengths = torch.tensor([12, 16], dtype=torch.long)
        dec_idx = [11, 15]
        opt_idx = [[5, 8, 10], [4, 7, 11, 14]]
        final_z, base_z, res_z = h1.forward_components(h_pad, lengths, dec_idx, opt_idx)
        for fz, bz, rz in zip(final_z, base_z, res_z):
            self.assertTrue(torch.allclose(rz, torch.zeros_like(rz), atol=0.0))
            self.assertTrue(torch.allclose(fz, bz, atol=0.0))

        # Verify padding invariance: changing padded tokens must not alter real outputs
        h_pad2 = h_pad.clone()
        h_pad2[0, 12:, :] = 999.0
        # Even after non-zero out_proj weights!
        with torch.no_grad():
            h1.out_proj.weight.fill_(0.05)
            h1.out_proj.bias.fill_(0.01)
        f1 = h1(h_pad, lengths, dec_idx, opt_idx)
        f2 = h1(h_pad2, lengths, dec_idx, opt_idx)
        self.assertTrue(torch.allclose(f1[0], f2[0], atol=1e-5))

    def test_lr_schedule(self):
        self.assertEqual(lr_multiplier(1), 1.0)
        self.assertEqual(lr_multiplier(1250), 1.0)
        self.assertAlmostEqual(lr_multiplier(5000), 0.5, places=6)
        self.assertEqual(lr_multiplier(200000), 0.1)

    def test_metrics_late_severe_null_and_best_set_cost_zero(self):
        rows = [
            {
                "row_id": "r0", "stage": "early", "max_tile": 64, "empty_count": 2,
                "board": [[0]*4]*4, "episode_id": "ep/1", "valid_moves": ["up", "down"],
                "best_actions": ["up"], "action_values": {"up": 20000.0, "down": 5000.0},
            },
            {
                "row_id": "r1", "stage": "late", "max_tile": 512, "empty_count": 3,
                "board": [[0]*4]*4, "episode_id": "ep/2", "valid_moves": ["left", "right"],
                "best_actions": ["left"], "action_values": {"left": 200000.0, "right": 100000.0},
            },
        ]
        preds = [
            {"predicted_action": "down", "probabilities": [0.2, 0.8]},
            {"predicted_action": "right", "probabilities": [0.1, 0.9]},
        ]
        m = evaluate_predictions(rows, preds)
        # Early row is severe (cost=1.0 >= 0.5, gap=15000 >= 9186.25); late row is NOT severe-eligible!
        self.assertEqual(m["all"]["severe_count"], 1)
        self.assertEqual(m["all"]["severe_eligible_count"], 1)
        self.assertEqual(m["by_stage"]["late"]["severe_eligible_count"], 0)
        self.assertEqual(m["by_stage"]["middle"]["n_rows"], 0)
        self.assertIsNone(m["by_stage"]["middle"]["mean_cost"])

    def test_decision_rules(self):
        def mk(cid, step, cost, sev, ce=0.8, probe_ce=0.9):
            return {
                "checkpoint_id": cid, "optimizer_step": step,
                "fast_dev": {"all": {"mean_cost": cost, "severe_count": sev, "teacher_ce_mean": ce}},
                "train_probe": {"all": {"teacher_ce_mean": probe_ce}},
            }
        s0 = mk("epoch-000", 0, 0.150, 20, probe_ce=1.00)
        b1 = [mk("epoch-001", 250, 0.148, 20), mk("epoch-005", 1250, 0.149, 20, probe_ce=0.95)]
        d5 = decide_after_epoch5(b1, s0, b1[-1])
        self.assertEqual(d5["action"], "extend_to_epoch_10")
        self.assertEqual(d5["reason"], "训练在学，观察泛化")

        b2 = [mk("epoch-008", 2000, 0.140, 20)]
        d10 = decide_after_epoch10(b2, select_best_candidate(b1))
        self.assertEqual(d10["action"], "extend_to_epoch_20")


if __name__ == "__main__":
    unittest.main()
