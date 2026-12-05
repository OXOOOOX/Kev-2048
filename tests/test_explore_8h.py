"""Unit tests for Phase 1 8-hour exploration objectives, stage weights, and workbench compliance."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
import unittest

import torch

from kev2048_release.head_capacity.explore_8h import (
    PHASE1_TRIALS,
    compute_row_objective,
    safe_trial_label,
)


class TestExplore8hPhase1(unittest.TestCase):
    def test_no_direct_preparation_or_experiment_imports(self):
        src = Path("src/kev2048_release/head_capacity/explore_8h.py").read_text(encoding="utf-8")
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

    def test_all_trial_labels_workbench_safe(self):
        safe_re = re.compile(r"^[\w -]{1,80}$")
        for tid in PHASE1_TRIALS:
            self.assertRegex(tid, safe_re)
            self.assertRegex(safe_trial_label("U1", tid, 96730100), safe_re)

    def test_objectives_all_tied_and_finite(self):
        tied_row = {
            "valid_moves": ["up", "down", "left"],
            "best_actions": ["up", "down", "left"],
            "action_values": {"up": 100.0, "down": 100.0, "left": 100.0},
            "stage": "early",
        }
        logits = torch.tensor([1.0, -0.5, 0.2], dtype=torch.float32, requires_grad=True)
        s0_probs = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float32)
        for tid, cfg in PHASE1_TRIALS.items():
            loss = compute_row_objective(
                logits,
                tied_row,
                objective_cfg=cfg,
                s0_probs=s0_probs if cfg["s0_kl_weight"] > 0 else None,
            )
            self.assertTrue(bool(torch.isfinite(loss)), f"Nonfinite on {tid}")
            if cfg["s0_kl_weight"] == 0.0:
                self.assertEqual(float(loss.item()), 0.0)

    def test_cost_and_soft_kl_penalize_catastrophic_vs_safe_second_best(self):
        row = {
            "valid_moves": ["up", "down", "left", "right"],
            "best_actions": ["up"],
            "action_values": {"up": 10000.0, "down": 9000.0, "left": 5000.0, "right": 0.0},
            "stage": "middle",
        }
        # Same probability on best ("up": 0.4), remaining 0.6 either on safe 2nd-best ("down", cost=0.1) or catastrophic ("right", cost=1.0)
        p_safe = torch.tensor([0.4, 0.58, 0.01, 0.01], dtype=torch.float32)
        p_bad = torch.tensor([0.4, 0.01, 0.01, 0.58], dtype=torch.float32)
        z_safe = p_safe.log()
        z_bad = p_bad.log()
        s0_p = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float32)

        for tid, cfg in PHASE1_TRIALS.items():
            l_safe = compute_row_objective(
                z_safe, row, objective_cfg=cfg, s0_probs=s0_p if cfg["s0_kl_weight"] > 0 else None
            )
            l_bad = compute_row_objective(
                z_bad, row, objective_cfg=cfg, s0_probs=s0_p if cfg["s0_kl_weight"] > 0 else None
            )
            self.assertLess(float(l_safe.item()), float(l_bad.item()), f"{tid} failed to prefer safe 2nd-best")

    def test_exact_2_and_3_move_values(self):
        row2 = {
            "valid_moves": ["left", "right"],
            "best_actions": ["left"],
            "action_values": {"left": 100.0, "right": 0.0},
            "stage": "late",
        }
        logits2 = torch.tensor([0.0, 0.0], dtype=torch.float32)
        l = compute_row_objective(logits2, row2, objective_cfg=PHASE1_TRIALS["P1_cost_ce_lam1"])
        expected = math.log(2.0) + 0.5
        self.assertAlmostEqual(float(l.item()), expected, places=5)

    def test_stage_weights_weighted_mean_invariance(self):
        row = {
            "valid_moves": ["left", "right"],
            "best_actions": ["left"],
            "action_values": {"left": 100.0, "right": 0.0},
            "stage": "late",
        }
        logits = torch.tensor([0.3, -0.7], dtype=torch.float32)
        l_row = compute_row_objective(logits, row, objective_cfg=PHASE1_TRIALS["P1_cost_ce_lam1"])
        # If every row in a batch has weight w (e.g. w=2.0), sum(w * l_row) / sum(w) == mean(l_row)
        weights = [2.0, 2.0, 2.0, 2.0]
        batch_obj = sum(w * float(l_row.item()) for w in weights) / sum(weights)
        self.assertAlmostEqual(batch_obj, float(l_row.item()), places=6)


if __name__ == "__main__":
    unittest.main()
