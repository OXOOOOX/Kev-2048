"""Unit tests for P1 upgraded RL driver (rl_grpo_v2)."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

from safetensors.torch import save_file as safetensors_save_file
import torch

from kev2048_release.head_capacity.rl_grpo_v2 import (
    DEFAULT_TRAIN_SEED_OFFSET,
    build_arg_parser,
    build_swa_checkpoint,
    compute_cross_fitted_gae_advantages,
    compute_fork_all_action_ppo_loss,
    compute_ppo_v2_loss,
    compute_step_reward_v2,
    compute_terminal_return_v2,
    select_fork_candidates,
    select_stratified_high_tile_transitions,
)


class TestRLGRPOV2(unittest.TestCase):
    def test_temperature_corrected_ppo_grad_invariance_at_step0(self) -> None:
        """Verify step-0 ratio=1, kl=0, and logit gradient scale is invariant to sampling_temp."""
        ref = torch.tensor([1.0, 0.2, -0.5], dtype=torch.float32)

        def grad_at_temp(temp: float) -> tuple[torch.Tensor, dict[str, float]]:
            z = ref.clone().requires_grad_(True)
            old_logp_t = float(torch.log_softmax(ref / temp, dim=-1)[0].item())
            loss, m = compute_ppo_v2_loss(
                z,
                old_logp_t,
                ref,
                0,
                advantage=1.25,
                sampling_temp=temp,
                clip_eps=0.15,
                beta_kl=0.045,
                beta_ent=0.0,
            )
            loss.backward()
            assert z.grad is not None
            return z.grad.detach().clone(), m

        g_hi, m_hi = grad_at_temp(0.80)
        g_lo, m_lo = grad_at_temp(0.40)
        self.assertAlmostEqual(m_hi["ratio"], 1.0, places=6)
        self.assertAlmostEqual(m_lo["ratio"], 1.0, places=6)
        self.assertAlmostEqual(m_hi["kl"], 0.0, places=6)
        self.assertAlmostEqual(m_lo["kl"], 0.0, places=6)
        # Without temperature correction, g_lo would be ~2x larger than g_hi!
        # With correction, norms stay in the same unit scale (differing only via p_T sharpness).
        self.assertLess(float(g_lo.norm().item()), float(g_hi.norm().item()) * 1.15)
        self.assertGreater(float(g_lo.norm().item()), 0.05)

    def test_fork_all_action_ppo_exact_expected_gradient(self) -> None:
        """Verify Rao-Blackwellized all-action PPO has step-0 ratio=1, kl=0, and exact analytical PG."""
        ref = torch.tensor([0.8, 0.3, -0.2, -0.7], dtype=torch.float32)
        z = ref.clone().requires_grad_(True)
        p_old = torch.softmax(ref, dim=-1)
        adv = torch.tensor([1.2, -0.5, 0.4, -1.1], dtype=torch.float32)
        # Center adv under p_old
        adv = adv - torch.sum(p_old * adv)

        loss, m = compute_fork_all_action_ppo_loss(
            z,
            ref,
            ref,
            adv,
            clip_eps=0.15,
            beta_kl=0.045,
            beta_ent=0.0,
            fork_loss_weight=1.0,
        )
        self.assertAlmostEqual(m["ratio"], 1.0, places=6)
        self.assertAlmostEqual(m["kl"], 0.0, places=6)
        self.assertEqual(m["clipped"], 0.0)
        loss.backward()
        assert z.grad is not None
        # Exact analytical gradient of -sum_a p(a)*adv(a) at z=ref is -p_old * (adv - E[adv]) = -p_old * adv
        expected_grad = -(p_old * adv)
        self.assertTrue(torch.allclose(z.grad, expected_grad, atol=1e-5))

    def test_cross_fitted_gae_advantages_runs_cleanly(self) -> None:
        torch.manual_seed(42)
        episodes = [
            {"episode_id": f"e{i}", "seed": 100 + i, "terminal_return": 4.0 + i * 1.5}
            for i in range(6)
        ]
        transitions = []
        h_list = []
        for i, ep in enumerate(episodes):
            for t in range(8):
                transitions.append(
                    {
                        "episode_id": ep["episode_id"],
                        "turn": t,
                        "step_reward": 0.5 + 0.1 * i,
                    }
                )
                h_list.append(torch.randn(32) + 0.5 * i)
        h_all = torch.stack(h_list, dim=0)
        stats, critic, ym, ys = compute_cross_fitted_gae_advantages(
            episodes,
            transitions,
            h_all,
            gamma=0.99,
            gae_lambda=0.95,
            device="cpu",
        )
        self.assertEqual(stats["n_episodes"], 6)
        self.assertEqual(stats["n_transitions"], 48)
        self.assertTrue(math.isfinite(stats["critic_oof_r2"]))
        for tr in transitions:
            self.assertTrue(-3.0 <= tr["advantage"] <= 3.0)
            self.assertTrue(math.isfinite(tr["advantage"]))
        self.assertIsNotNone(critic)
        self.assertGreater(ys, 0.0)

    def test_stratified_high_tile_selection_and_fork_candidates(self) -> None:
        trs = []
        for i in range(60):
            if i < 10:
                mx, emp = 512, 3
                b = [[0, 0, 2, i % 4], [0, 4, 8, 16], [32, 64, 128, 256], [512, 256, 128, 64]]
            elif i < 25:
                mx, emp = 128, 5
                b = [[0, 0, 0, 2], [0, 2, 4, i % 8], [8, 16, 32, 64], [128, 64, 32, 16]]
            else:
                mx, emp = 32, 10
                b = [[0, 0, 0, 0], [0, 0, 0, 2], [0, 2, 4, i % 8], [32, 16, 8, 4]]
            trs.append(
                {
                    "board": b,
                    "valid_moves": ["down", "left", "right"],
                    "max_tile": mx,
                    "empty_cells": emp,
                    "stage": "late" if mx >= 256 else ("middle" if mx >= 64 else "early"),
                }
            )
        sel, counts = select_stratified_high_tile_transitions(trs, max_transitions=20, seed=123)
        self.assertEqual(len(sel), 20)
        # 45% of 20 = 9 hi_ge256 preserved out of 10!
        self.assertEqual(counts["hi_ge256"], 9)

        forks = select_fork_candidates(trs, n_forks=8, seed=123)
        self.assertGreaterEqual(len(forks), 4)
        # All selected fork boards must be unique
        flats = [tuple(v for row in f["board"] for v in row) for f in forks]
        self.assertEqual(len(flats), len(set(flats)))

    def test_swa_checkpoint_exact_average(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c1 = root / "c1"
            c2 = root / "c2"
            out = root / "swa"
            c1.mkdir()
            c2.mkdir()
            torch.save({"w": torch.tensor([1.0, 3.0])}, c1 / "head.pt")
            torch.save({"w": torch.tensor([5.0, 7.0])}, c2 / "head.pt")
            safetensors_save_file({"a": torch.tensor([2.0, 4.0])}, str(c1 / "adapter_model.safetensors"))
            safetensors_save_file({"a": torch.tensor([6.0, 8.0])}, str(c2 / "adapter_model.safetensors"))

            info = build_swa_checkpoint([c1, c2], out, template_dir=c1)
            avg_h = torch.load(out / "head.pt", map_location="cpu", weights_only=False)
            self.assertTrue(torch.allclose(avg_h["w"], torch.tensor([3.0, 5.0])))
            self.assertIn("head.pt", info["files"])
            self.assertIn("adapter_model.safetensors", info["files"])

    def test_reward_v2_and_parser_defaults(self) -> None:
        r_corner = compute_step_reward_v2((0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64, 32, 16, 8), 32)
        r_nocorner = compute_step_reward_v2((0, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 8, 32, 16, 0), 32)
        self.assertGreater(r_corner, r_nocorner)
        self.assertGreater(compute_terminal_return_v2(8000, 1024), compute_terminal_return_v2(5000, 512))
        args = build_arg_parser().parse_args(["--out", "runs/tmp"])
        self.assertEqual(args.train_seed_offset, DEFAULT_TRAIN_SEED_OFFSET)
        self.assertEqual(args.fork_states, 32)


if __name__ == "__main__":
    unittest.main()
