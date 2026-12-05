"""Unit tests for V3 RL driver (Direction 1 + Direction 2: high-ratio late forks + snake reward + asymmetric blunder guardrail)."""

from __future__ import annotations

import unittest

import torch

from kev2048_release.head_capacity.rl_v3_fork_guardrail import (
    DEFAULT_TRAIN_SEED_OFFSET,
    build_arg_parser,
    compute_asymmetric_blunder_vector,
    compute_fork_v3_loss,
    compute_ppo_v3_loss,
    compute_step_reward_v3,
    compute_terminal_return_v3,
    select_late_focused_fork_candidates,
)


class TestRLV3ForkGuardrail(unittest.TestCase):
    def test_asymmetric_blunder_zero_on_safe_moves_and_positive_on_blunders(self) -> None:
        # Teacher values: best=100, safe2=80 (cost=0.20 <= 0.30!), blunder=0 (cost=1.00)
        vals = {"down": 100.0, "left": 80.0, "right": 60.0, "up": 0.0}
        moves = ["up", "down", "left", "right"]
        costs, blunders = compute_asymmetric_blunder_vector(vals, moves, cost_threshold=0.30)
        # down (cost=0.0) & left (cost=0.20) MUST have exact 0.0 blunder!
        self.assertEqual(blunders[1], 0.0)
        self.assertEqual(blunders[2], 0.0)
        # right (cost=0.40) -> (0.40-0.30)/0.70 > 0; up (cost=1.0) -> 1.0
        self.assertGreater(blunders[3], 0.0)
        self.assertAlmostEqual(blunders[0], 1.0, places=6)
        self.assertAlmostEqual(costs[2], 0.20, places=6)

    def test_snake_chain_step_reward_penalizes_voluntary_up_and_rewards_2nd_adj(self) -> None:
        # Before: BL has 256, (3,1)=128, (3,2)=64, (3,3)=32
        before = (0, 0, 0, 0, 0, 0, 0, 0, 2, 4, 8, 16, 256, 128, 64, 32)
        # Good slide preserving BL=256 and 2nd=128 at (3,1)
        after_good = (0, 0, 0, 0, 0, 0, 0, 0, 2, 4, 8, 16, 256, 128, 64, 32)
        # Bad voluntary up breaking BL corner (256 moved to (0,0))
        after_bad_up = (256, 128, 64, 32, 2, 4, 8, 16, 0, 0, 0, 0, 0, 0, 0, 0)
        r_good = compute_step_reward_v3(before, "down", ["up", "down", "left"], after_good, 0)
        r_bad_up = compute_step_reward_v3(before, "up", ["up", "down", "left"], after_bad_up, 0)
        self.assertGreater(r_good, r_bad_up + 0.10)
        # Forced up (only legal move) should NOT trigger voluntary_up penalty
        r_forced_up = compute_step_reward_v3(before, "up", ["up"], after_bad_up, 0)
        self.assertAlmostEqual(r_forced_up - r_bad_up, 0.08, places=6)
        self.assertGreater(compute_terminal_return_v3(12000, 1024), compute_terminal_return_v3(6000, 512))

    def test_v3_losses_step0_parity_and_blunder_gradient(self) -> None:
        ref = torch.tensor([1.0, 0.5, -0.2, -0.8], dtype=torch.float32)
        b_vec = torch.tensor([0.0, 0.0, 0.2, 1.0], dtype=torch.float32)

        # Full transition loss
        z1 = ref.clone().requires_grad_(True)
        old_lp = float(torch.log_softmax(ref / 0.50, dim=-1)[0].item())
        l1, m1 = compute_ppo_v3_loss(
            z1, old_lp, ref, 0, advantage=0.0, blunder_vec=b_vec,
            sampling_temp=0.50, clip_eps=0.15, beta_kl=0.05, beta_ent=0.0, beta_blunder=0.20,
        )
        self.assertAlmostEqual(m1["ratio"], 1.0, places=6)
        self.assertAlmostEqual(m1["kl"], 0.0, places=6)
        l1.backward()
        # With adv=0 and kl=0, gradient comes purely from blunder_mass -> pushes DOWN logit[3] (blunder=1.0)!
        assert z1.grad is not None
        self.assertGreater(float(z1.grad[3].item()), 0.0)  # positive grad means gradient descent lowers logit[3]
        self.assertLess(float(z1.grad[0].item()), 0.0)     # safe move logit[0] gets lifted

        # Fork all-action loss
        z2 = ref.clone().requires_grad_(True)
        adv_v = torch.tensor([0.6, 0.2, -0.2, -1.0], dtype=torch.float32)
        l2, m2 = compute_fork_v3_loss(
            z2, ref, ref, adv_v, b_vec,
            clip_eps=0.15, beta_kl=0.05, beta_ent=0.004, beta_blunder=0.15,
        )
        self.assertAlmostEqual(m2["ratio"], 1.0, places=6)
        self.assertAlmostEqual(m2["kl"], 0.0, places=6)
        l2.backward()
        assert z2.grad is not None
        self.assertGreater(float(z2.grad.abs().sum().item()), 0.0)

    def test_late_focused_fork_selection_prioritizes_high_tiles(self) -> None:
        trs = []
        for i in range(40):
            if i < 20:
                b = [[0, 2 * ((i // 4) % 4), 2, 2 * (i % 4)], [0, 4, 8, 16], [32, 64, 128, 256], [512, 256, 128, 64]]
                mx, emp = 512, 3
            elif i < 30:
                b = [[0, 0, 0, 2], [0, 2, 4, i % 8], [8, 16, 32, 64], [128, 64, 32, 16]]
                mx, emp = 128, 5
            else:
                b = [[0, 0, 0, 0], [0, 0, 2, i % 8], [4, 8, 16, 32], [64, 32, 16, 8]]
                mx, emp = 64, 6
            trs.append({"board": b, "valid_moves": ["down", "left", "right"], "max_tile": mx, "empty_cells": emp})
        chosen = select_late_focused_fork_candidates(trs, [], n_forks=10, seed=7)
        hi_count = sum(1 for c in chosen if c["max_tile"] >= 256)
        self.assertGreaterEqual(hi_count, 5)
        args = build_arg_parser().parse_args(["--out", "runs/v3-tmp"])
        self.assertEqual(args.train_seed_offset, DEFAULT_TRAIN_SEED_OFFSET)
        self.assertEqual(args.fork_states, 128)
        self.assertEqual(args.fork_repeat, 8)


if __name__ == "__main__":
    unittest.main()
