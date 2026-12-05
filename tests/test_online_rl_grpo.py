"""Unit tests for pure blind-play Online GRPO-PPO RL driver."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import random
import unittest

import torch

from kev2048_release.data import digest, write
from kev2048_release.game import Game, legal
from kev2048_release.head_capacity.aux_prethink_r2 import BLIND_DEV50_SEEDS
from kev2048_release.head_capacity.canonical_d4 import DIRECTIONS, canonicalize_board_bl, inverse_action
from kev2048_release.head_capacity.dagger_bl import FRESH_DEV50_SEEDS
from kev2048_release.head_capacity.online_rl_grpo import (
    RL_BLIND_DEV50_SEEDS,
    RL_TRAIN_SEEDS,
    RL_VAL_SEEDS,
    _encode_rl_row,
    _write_report,
    assert_all_dropout_zero,
    build_arg_parser,
    compute_grpo_rtg_advantages,
    compute_ppo_kl_loss,
    compute_step_reward,
    compute_terminal_return,
    rollout_step_canonical_deterministic,
    verify_resume_identity,
    verify_rl_seed_isolation,
)


class TestOnlineRLGRPO(unittest.TestCase):
    def test_rl_seed_isolation_and_rejection(self) -> None:
        iso = verify_rl_seed_isolation(RL_TRAIN_SEEDS[:128], RL_VAL_SEEDS, RL_BLIND_DEV50_SEEDS)
        self.assertEqual(iso["final_test_seeds_used"], 0)
        self.assertEqual(iso["overlap_with_final_test"], 0)
        self.assertEqual(iso["overlap_with_plan_and_prior_cohorts"], 0)

        with self.assertRaises(RuntimeError):
            verify_rl_seed_isolation([2611230200], RL_VAL_SEEDS, RL_BLIND_DEV50_SEEDS)
        with self.assertRaises(RuntimeError):
            verify_rl_seed_isolation([BLIND_DEV50_SEEDS[0]], RL_VAL_SEEDS, RL_BLIND_DEV50_SEEDS)
        with self.assertRaises(RuntimeError):
            verify_rl_seed_isolation([FRESH_DEV50_SEEDS[0]], RL_VAL_SEEDS, RL_BLIND_DEV50_SEEDS)
        with self.assertRaises(RuntimeError):
            verify_rl_seed_isolation([RL_VAL_SEEDS[0]], RL_VAL_SEEDS, RL_BLIND_DEV50_SEEDS)

    def test_grpo_rtg_advantages_contrast_and_zero_variance_guard(self) -> None:
        # Zero-variance seed group should yield clean 0.0 without NaN/Inf.
        eps_same = [
            {"episode_id": "e1", "seed": 100, "terminal_return": 5.0},
            {"episode_id": "e2", "seed": 100, "terminal_return": 5.0},
        ]
        trs_same = [
            {"episode_id": "e1", "seed": 100, "turn": 0, "stage": "early", "step_reward": 1.0},
            {"episode_id": "e2", "seed": 100, "turn": 0, "stage": "early", "step_reward": 1.0},
        ]
        st_same = compute_grpo_rtg_advantages(eps_same, trs_same)
        self.assertEqual(st_same["adv_min"], 0.0)
        self.assertEqual(st_same["adv_max"], 0.0)

        # Asymmetric group: high-scoring episode gets strictly positive advantage; low gets negative.
        eps = [
            {"episode_id": "win", "seed": 200, "terminal_return": 10.0},
            {"episode_id": "lose", "seed": 200, "terminal_return": 4.0},
        ]
        trs = [
            {"episode_id": "win", "seed": 200, "turn": 0, "stage": "early", "step_reward": 2.0},
            {"episode_id": "win", "seed": 200, "turn": 1, "stage": "late", "step_reward": 3.0},
            {"episode_id": "lose", "seed": 200, "turn": 0, "stage": "early", "step_reward": 0.5},
        ]
        compute_grpo_rtg_advantages(eps, trs)
        self.assertGreater(trs[0]["advantage"], 0.0)
        self.assertLess(trs[2]["advantage"], 0.0)
        # Single-episode late stage does not divide by zero and still retains positive episode contrast.
        self.assertGreater(trs[1]["advantage"], 0.0)
        for tr in trs:
            self.assertTrue(-3.0 <= tr["advantage"] <= 3.0)
            self.assertTrue(math.isfinite(tr["advantage"]))

    def test_ppo_kl_loss_step0_exactness_and_clipping(self) -> None:
        ref = torch.tensor([1.2, -0.4, 0.3], dtype=torch.float32)
        logits = ref.clone().requires_grad_(True)
        probs_t = torch.log_softmax(ref / 0.70, dim=-1)
        old_logp_t = float(probs_t[0].item())

        loss, m = compute_ppo_kl_loss(
            logits,
            old_logp_t,
            ref,
            0,
            advantage=1.5,
            sampling_temp=0.70,
            clip_eps=0.15,
            beta_kl=0.04,
            beta_ent=0.005,
        )
        self.assertAlmostEqual(m["ratio"], 1.0, places=6)
        self.assertAlmostEqual(m["kl"], 0.0, places=6)
        self.assertEqual(m["clipped"], 0.0)
        self.assertGreater(m["entropy"], 0.0)
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertGreater(float(logits.grad.abs().sum().item()), 0.0)

        # Extreme positive logit shift triggers clip boundary at ratio > 1 + clip_eps.
        shifted = torch.tensor([3.0, -0.4, 0.3], dtype=torch.float32, requires_grad=True)
        _, m_clip = compute_ppo_kl_loss(
            shifted,
            old_logp_t,
            ref,
            0,
            advantage=1.5,
            sampling_temp=0.70,
            clip_eps=0.15,
            beta_kl=0.04,
            beta_ent=0.005,
        )
        self.assertGreater(m_clip["ratio"], 1.15)
        self.assertEqual(m_clip["clipped"], 1.0)
        self.assertGreater(m_clip["kl"], 0.0)

    def test_deterministic_canon_rollout_and_dropout_guard(self) -> None:
        g1 = Game.seeded(RL_TRAIN_SEEDS[0])
        g2 = Game.seeded(RL_TRAIN_SEEDS[0])
        rng1 = random.Random(12345)
        rng2 = random.Random(12345)

        for _ in range(5):
            from kev2048_release.game import nested

            cb, tid = canonicalize_board_bl(nested(g1.state))
            orig_set = set(legal(g1.state))
            cv = [d for d in DIRECTIONS if inverse_action(d, tid) in orig_set]
            fake_logits = [0.4 - 0.1 * i for i in range(len(cv))]
            r1 = rollout_step_canonical_deterministic(g1, fake_logits, cv, tid, rng1, sampling_temp=0.70)
            r2 = rollout_step_canonical_deterministic(g2, fake_logits, cv, tid, rng2, sampling_temp=0.70)
            self.assertEqual(r1["orig_action"], r2["orig_action"])
            self.assertEqual(g1.state, g2.state)

        mod_bad = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.05))
        with self.assertRaises(RuntimeError):
            assert_all_dropout_zero(mod_bad)
        mod_ok = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.0))
        self.assertEqual(assert_all_dropout_zero(mod_ok), 1)

    def test_report_formatting_handles_none_corner_and_blind50(self) -> None:
        import tempfile

        base_vs = {
            "n_games": 30,
            "mean_score": 3100.0,
            "median_score": 2900.0,
            "std_score": 1800.0,
            "under_128_count": 4,
            "tile_reach": {"128": 26, "256": 20, "512": 6, "1024": 1, "2048": 0},
            "behavior": {"corner_rate_tile_ge_32": None},
            "raw_terminal_corner_rate": 0.9,
        }
        ep = {
            "iter": 1,
            "checkpoint_id": "iter-001",
            "rollout_stats": {"mean_score": 2800.0},
            "ppo_stats": {"mean_kl": 0.02, "mean_entropy": 0.9, "clip_frac": 0.05},
            "val_stats": {**base_vs, "behavior": {"corner_rate_tile_ge_32": 0.95}},
        }
        blind = {
            "stats": {"DAgger_BL_R2": base_vs, "iter-001": ep["val_stats"]},
            "paired": {
                "paired_wins": 30,
                "paired_losses": 20,
                "paired_ties": 0,
                "win_rate": 0.6,
                "paired_bootstrap_score_diff": {
                    "mean_diff": 120.5,
                    "ci95_low": -50.0,
                    "ci95_high": 290.0,
                    "bootstrap_p_two_sided": 0.16,
                },
            },
            "teacher_traces": {
                "DAgger_BL_R2": {"all": {"mean_cost": 0.14, "cost_ge_025_rate": 0.18}},
                "iter-001": {"all": {"mean_cost": 0.12, "cost_ge_025_rate": 0.15}},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_report(run_root=root, epochs_log=[ep], best_iter=ep, blind_summary=blind, short_trial=False)
            txt = (root / "REPORT.md").read_text(encoding="utf-8")
            self.assertIn("+120.50", txt)
            self.assertIn("95.00%", txt)

    def test_verify_resume_identity_valid_and_rejects_mismatch(self) -> None:
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt1 = root / "checkpoints" / "iter-001"
            ckpt1.mkdir(parents=True)
            (ckpt1 / "head.pt").write_bytes(b"head-v1")
            (ckpt1 / "adapter_model.safetensors").write_bytes(b"adapter-v1")

            base_cfg = {
                "protocol_id": "rl-grpo-blind-v1",
                "short_trial": False,
                "init_ckpt": "dummy",
                "init_hashes": {"head.pt": "abc", "adapter_model.safetensors": "def"},
                "dtype": "float32",
                "tf32": False,
                "autocast": False,
                "deterministic_algorithms": True,
                "lora_dropout_forced": 0.0,
                "iters": 1,
                "seeds_per_iter": 16,
                "group_size": 4,
                "sampling_temp": 0.7,
                "gamma": 0.98,
                "max_train_transitions": 6144,
                "batch_size": 16,
                "head_lr": 5e-6,
                "adapter_lr": 1.5e-6,
                "clip_eps": 0.15,
                "beta_kl": 0.04,
                "beta_ent": 0.005,
                "kl_stop": 0.12,
                "final_test_seeds_used": 0,
            }
            write(root / "resolved-config.json", base_cfg)
            existing = {
                1: {
                    "iter": 1,
                    "checkpoint_id": "iter-001",
                    "checkpoint_dir": str(ckpt1),
                    "ppo_stats": {
                        "checkpoint_hashes": {
                            "head.pt": digest(ckpt1 / "head.pt"),
                            "adapter_model.safetensors": digest(ckpt1 / "adapter_model.safetensors"),
                        }
                    },
                }
            }

            res = verify_resume_identity(root, {**base_cfg, "iters": 2}, existing)
            self.assertTrue(res["resumed"])
            self.assertEqual(res["verified_checkpoints"], ["iter-001"])
            dec = json.loads((root / "decisions.jsonl").read_text(encoding="utf-8").strip())
            self.assertEqual(dec["event"], "resume_verified")

            with self.assertRaises(RuntimeError):
                verify_resume_identity(root, {**base_cfg, "iters": 2, "beta_kl": 0.08}, existing)
            with self.assertRaises(RuntimeError):
                verify_resume_identity(root, {**base_cfg, "iters": 0}, existing)

            (ckpt1 / "head.pt").write_bytes(b"tampered")
            with self.assertRaises(RuntimeError):
                verify_resume_identity(root, {**base_cfg, "iters": 2}, existing)

            with self.assertRaises(RuntimeError):
                (ckpt1 / "head.pt").write_bytes(b"head-v1")
                verify_resume_identity(root, {**base_cfg, "iters": 2, "prompt_mode": "rowcol_pause4"}, existing)
            with self.assertRaises(RuntimeError):
                verify_resume_identity(root, {**base_cfg, "iters": 2, "reward_mode": "high_tile"}, existing)

    def test_rowcol_pause_encoding_and_dynamic_ref_report(self) -> None:
        import tempfile
        from kev import model as kev_model
        from tests.test_aux_prethink_r2 import _FakeModel, _FakeTok

        tok = _FakeTok()
        mdl = _FakeModel()
        row = {"board": [[2, 0, 0, 0], [4, 2, 0, 0], [8, 4, 0, 0], [16, 8, 4, 2]], "valid_moves": ["up", "down", "left"]}
        enc_nat = _encode_rl_row(tok, mdl, row, prompt_mode="native", n_pause=4)
        enc_rc = _encode_rl_row(tok, mdl, row, prompt_mode="rowcol_pause4", n_pause=4)
        d_id = tok.convert_tokens_to_ids(kev_model.SPECIAL[4])
        self.assertEqual(enc_nat["ids"].count(d_id), 1)
        self.assertEqual(enc_rc["ids"][-5:], [d_id] * 5)
        self.assertEqual(enc_rc["decide_idx"], [len(enc_rc["ids"]) - 1])

        base_vs = {
            "n_games": 30,
            "mean_score": 3200.0,
            "median_score": 3000.0,
            "std_score": 1800.0,
            "under_128_count": 3,
            "tile_reach": {"128": 27, "256": 21, "512": 7, "1024": 0, "2048": 0},
            "behavior": {"corner_rate_tile_ge_32": 0.96},
        }
        ep = {
            "iter": 1,
            "checkpoint_id": "iter-001",
            "rollout_stats": {"mean_score": 2500.0},
            "ppo_stats": {"mean_kl": 0.01, "mean_entropy": 0.95, "clip_frac": 0.08},
            "val_stats": base_vs,
        }
        blind = {
            "ref_arm_label": "RowColPause_init",
            "stats": {"RowColPause_init": base_vs, "iter-001": base_vs},
            "paired": {
                "paired_wins": 26,
                "paired_losses": 24,
                "paired_ties": 0,
                "win_rate": 0.52,
                "paired_bootstrap_score_diff": {
                    "mean_diff": 310.0,
                    "ci95_low": -100.0,
                    "ci95_high": 720.0,
                    "bootstrap_p_two_sided": 0.14,
                },
            },
            "teacher_traces": {
                "RowColPause_init": {"all": {"mean_cost": 0.14, "cost_ge_025_rate": 0.17}},
                "iter-001": {"all": {"mean_cost": 0.11, "cost_ge_025_rate": 0.13}},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_report(
                run_root=root,
                epochs_log=[ep],
                best_iter=ep,
                blind_summary=blind,
                short_trial=False,
                prompt_mode="rowcol_pause4",
                n_pause=4,
            )
            txt = (root / "REPORT.md").read_text(encoding="utf-8")
            self.assertIn("RowColPause_init", txt)
            self.assertIn("rowcol_pause4", txt)
            self.assertIn("+310.00", txt)

    def test_high_tile_reward_mode_and_seed_offset(self) -> None:
        # Step reward: high_tile has zero corner shaping difference between corner and center max-tile boards
        corner_board = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 0)
        center_board = (0, 0, 0, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        self.assertGreater(
            compute_step_reward(corner_board, 8, reward_mode="standard"),
            compute_step_reward(center_board, 8, reward_mode="standard"),
        )
        self.assertAlmostEqual(
            compute_step_reward(corner_board, 8, reward_mode="high_tile"),
            compute_step_reward(center_board, 8, reward_mode="high_tile"),
            places=12,
        )

        # Terminal return jump from 512 -> 1024 should be strictly larger under high_tile than standard
        jump_std = compute_terminal_return(10000, 1024, reward_mode="standard") - compute_terminal_return(
            6000, 512, reward_mode="standard"
        )
        jump_ht = compute_terminal_return(10000, 1024, reward_mode="high_tile") - compute_terminal_return(
            6000, 512, reward_mode="high_tile"
        )
        self.assertGreater(jump_ht, jump_std)

        args = build_arg_parser().parse_args(
            [
                "--out",
                "runs/tmp-ht",
                "--reward-mode",
                "high_tile",
                "--train-seed-offset",
                "200",
                "--ref-arm-label",
                "RL_GRPO_iter4",
            ]
        )
        self.assertEqual(args.reward_mode, "high_tile")
        self.assertEqual(args.train_seed_offset, 200)
        self.assertEqual(args.ref_arm_label, "RL_GRPO_iter4")

    def test_no_forbidden_imports_and_cli_parse(self) -> None:
        src = Path("src/kev2048_release/head_capacity/online_rl_grpo.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn("preparation", node.module)
                self.assertNotIn("experiment", node.module)
        args = build_arg_parser().parse_args(
            ["--out", "runs/rl-tmp", "--prompt-mode", "rowcol_pause4", "--n-pause", "4", "--trial-label", "RL_RC", "--short-trial"]
        )
        self.assertTrue(args.short_trial)
        self.assertEqual(args.prompt_mode, "rowcol_pause4")
        self.assertEqual(args.n_pause, 4)
        self.assertEqual(args.trial_label, "RL_RC")


if __name__ == "__main__":
    unittest.main()
