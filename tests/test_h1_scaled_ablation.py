"""Unit tests for Scaled H1 amplitude unblocking, separate clipping, warmup head freeze, & metadata."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import unittest

import torch

from kev2048_release.head_capacity.explore_8h import safe_trial_label
from kev2048_release.head_capacity.explore_8h_p3 import CONFIRM_SEEDS
from kev2048_release.head_capacity.h1_scaled_ablation import (
    SCALED_H1_ARMS,
    build_scaled_h1_optimizer_groups,
    compute_rms_stats,
)
from kev2048_release.head_capacity.models import EXPECTED_PARAMS, EnhancedPointerHead


class TestScaledH1Ablation(unittest.TestCase):
    def test_residual_scale_zero_init_and_exact_linear_scaling(self):
        from kev.model import PointerHead

        base = PointerHead(1024, 256)
        h1_a1 = EnhancedPointerHead(base, init_seed=96740100, residual_scale=1.0)
        h1_a10 = EnhancedPointerHead(base, init_seed=96740100, residual_scale=10.0)
        h1_a20 = EnhancedPointerHead(base, init_seed=96740100, residual_scale=20.0)
        self.assertEqual(sum(p.numel() for p in h1_a10.parameters()), EXPECTED_PARAMS["H1"])

        h_pad = torch.randn(2, 12, 1024)
        lengths = torch.tensor([10, 12], dtype=torch.long)
        dec_idx = [9, 11]
        opt_idx = [[3, 5, 8], [2, 4, 7, 10]]

        # Step 0 must be strictly identical regardless of residual_scale
        f1, b1, r1 = h1_a1.forward_components(h_pad, lengths, dec_idx, opt_idx)
        f10, b10, r10 = h1_a10.forward_components(h_pad, lengths, dec_idx, opt_idx)
        for u, v in zip(f1, f10):
            self.assertTrue(torch.equal(u, v))
        self.assertEqual(compute_rms_stats(b10, r10)["h1_residual_logit_rms"], 0.0)

        # With identical non-zero out_proj weights, residual output scales by exact residual_scale
        with torch.no_grad():
            for mod in (h1_a1, h1_a10, h1_a20):
                mod.out_proj.weight.fill_(0.03)
                mod.out_proj.bias.fill_(-0.01)
        f1_nz, b1_nz, r1_nz = h1_a1.forward_components(h_pad, lengths, dec_idx, opt_idx)
        f10_nz, b10_nz, r10_nz = h1_a10.forward_components(h_pad, lengths, dec_idx, opt_idx)
        f20_nz, b20_nz, r20_nz = h1_a20.forward_components(h_pad, lengths, dec_idx, opt_idx)
        for a, b, c, r_raw, r_10, r_20 in zip(f1_nz, f10_nz, f20_nz, r1_nz, r10_nz, r20_nz):
            self.assertTrue(torch.allclose(r_10, r_raw * 10.0, atol=1e-5))
            self.assertTrue(torch.allclose(r_20, r_raw * 20.0, atol=1e-5))
            self.assertTrue(torch.allclose(b - a, r_raw * 9.0, atol=1e-5))
            self.assertTrue(torch.allclose(c - a, r_raw * 19.0, atol=1e-5))

    def test_optimizer_weight_decay_separation_frontend_grad_and_head_freeze(self):
        from kev.model import PointerHead

        base = PointerHead(1024, 256)
        h1 = EnhancedPointerHead(base, init_seed=96740100, residual_scale=10.0)
        groups_info = build_scaled_h1_optimizer_groups(h1, head_lr=2e-5, new_branch_lr=3e-4)
        opt = groups_info["optimizer"]

        # Verify weight_decay=0.0 only on out_proj group, 0.02 on head and branch_decay
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.02)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.02)
        self.assertEqual(opt.param_groups[2]["weight_decay"], 0.0)

        h_pad = torch.randn(2, 10, 1024)
        lengths = torch.tensor([10, 10], dtype=torch.long)
        dec_idx = [9, 9]
        opt_idx = [[4, 6, 8], [3, 5, 7]]

        # Step 1 updates out_proj off zero; frontend weights unchanged before step 2 if out_proj was 0
        # Freeze head (simulate epoch-1 warmup) and run 2 steps -> head must remain bit-identical, frontend must move!
        head_before = [p.detach().clone() for p in groups_info["head_params"]]
        for p in groups_info["head_params"]:
            p.requires_grad_(False)
        opt.param_groups[0]["lr"] = 0.0
        opt.param_groups[0]["weight_decay"] = 0.0

        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            fz, _, _ = h1.forward_components(h_pad, lengths, dec_idx, opt_idx)
            loss = sum(z.softmax(-1)[0] for z in fz)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(groups_info["branch_params"], 1.0)
            opt.step()

        # At step 2 backward, frontend gradients must be strictly non-zero and head completely unchanged
        frontend_grads = [p.grad.abs().sum().item() for p in groups_info["branch_frontend_params"] if p.grad is not None]
        self.assertGreater(sum(frontend_grads), 0.0)
        for p0, p1 in zip(head_before, groups_info["head_params"]):
            self.assertTrue(torch.equal(p0, p1))

    def test_clean_imports_safe_labels_and_seed_isolation(self):
        src = Path("src/kev2048_release/head_capacity/h1_scaled_ablation.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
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
        for cfg in SCALED_H1_ARMS:
            self.assertRegex(cfg["trial_id"], safe_re)
            self.assertRegex(safe_trial_label("H1", cfg["trial_id"], 96730100), safe_re)
            self.assertRegex(f"scaledH1_{cfg['trial_id']}", safe_re)

        plan = json.loads(Path("runs/preparation-20261123/plan.json").read_text(encoding="utf-8"))
        self.assertEqual(len(set(CONFIRM_SEEDS) & set(plan["seeds"]["final_test"])), 0)


if __name__ == "__main__":
    unittest.main()
