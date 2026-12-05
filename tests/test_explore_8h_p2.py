"""Unit tests for Phase 2 8-hour exploration: quadratic cost objective, Flex specs, and tamper rejection."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import tempfile
import unittest

import torch

from kev2048_release.data import digest
from kev2048_release.head_capacity.explore_8h import safe_trial_label
from kev2048_release.head_capacity.decisions import lr_multiplier
from kev2048_release.head_capacity.explore_8h_p2 import (
    FLEX_ARM_SPECS,
    PHASE2A_TRIALS,
    PHASE2B_ARCH_SPECS,
    SHORT_TRIAL_SPEC,
    compute_row_objective_p2,
    load_flex_checkpoint,
    lr_multiplier_p2,
    select_phase2_finalists,
)


class TestExplore8hPhase2(unittest.TestCase):
    def test_no_direct_preparation_or_experiment_imports(self):
        src = Path("src/kev2048_release/head_capacity/explore_8h_p2.py").read_text(encoding="utf-8")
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

    def test_trial_and_stage_labels_workbench_safe(self):
        safe_re = re.compile(r"^[\w -]{1,80}$")
        for tid, cfg in PHASE2A_TRIALS.items():
            self.assertRegex(tid, safe_re)
            self.assertRegex(safe_trial_label(cfg["arm"], tid, 96730100), safe_re)
        for spec in [*PHASE2B_ARCH_SPECS, SHORT_TRIAL_SPEC]:
            self.assertRegex(spec["trial_id"], safe_re)
            self.assertRegex(safe_trial_label(spec["arm"], spec["trial_id"], 96730100), safe_re)
            self.assertIn(spec["arm"], FLEX_ARM_SPECS)

    def test_quad_cost_penalizes_catastrophic_nonlinearly_and_is_finite_on_ties(self):
        row = {
            "valid_moves": ["up", "down", "left"],
            "best_actions": ["up"],
            "action_values": {"up": 100.0, "down": 80.0, "left": 0.0},
            "stage": "late",
        }
        # costs: [0.0, 0.2, 1.0]. Putting 0.25 mass on "left" (cost=1.0 -> c^2=1.0) vs 0.25 mass on "down" (c=0.2 -> c^2=0.04)
        p_mid = torch.tensor([0.75, 0.25, 0.0], dtype=torch.float32).clamp_min(1e-6)
        p_cat = torch.tensor([0.75, 0.0, 0.25], dtype=torch.float32).clamp_min(1e-6)
        cfg_lin = {"ce_weight": 0.0, "cost_weight": 1.0, "quad_cost_weight": 0.0, "soft_kl_weight": 0.0, "s0_kl_weight": 0.0}
        cfg_quad = {"ce_weight": 0.0, "cost_weight": 0.0, "quad_cost_weight": 1.0, "soft_kl_weight": 0.0, "s0_kl_weight": 0.0}

        lin_ratio = float(compute_row_objective_p2(p_cat.log(), row, objective_cfg=cfg_lin)) / float(
            compute_row_objective_p2(p_mid.log(), row, objective_cfg=cfg_lin)
        )
        quad_ratio = float(compute_row_objective_p2(p_cat.log(), row, objective_cfg=cfg_quad)) / float(
            compute_row_objective_p2(p_mid.log(), row, objective_cfg=cfg_quad)
        )
        # c=1.0 vs c=0.2 -> linear ratio ~5x, quadratic ratio ~25x!
        self.assertAlmostEqual(lin_ratio, 5.0, delta=0.05)
        self.assertAlmostEqual(quad_ratio, 25.0, delta=0.2)

        tied_row = {
            "valid_moves": ["up", "down"],
            "best_actions": ["up", "down"],
            "action_values": {"up": 50.0, "down": 50.0},
            "stage": "early",
        }
        s0_p = torch.tensor([0.6, 0.4], dtype=torch.float32)
        loss_tied = compute_row_objective_p2(
            torch.tensor([0.1, -0.2], dtype=torch.float32),
            tied_row,
            objective_cfg=PHASE2A_TRIALS["P2A_U1_quad_anchor04"],
            s0_probs=s0_p,
        )
        self.assertTrue(bool(torch.isfinite(loss_tied)))

    def test_select_phase2_finalists_diversity(self):
        mock = [
            {"trial_id": "A_U1_1", "arm": "U1", "fixed_endpoint_dev_full_512": {"all": {"mean_cost": 0.1300, "severe_count": 12}, "diagnostics": {"catastrophic_cost_ge_08_count": 30}}},
            {"trial_id": "B_U1_2", "arm": "U1", "fixed_endpoint_dev_full_512": {"all": {"mean_cost": 0.1320, "severe_count": 14}, "diagnostics": {"catastrophic_cost_ge_08_count": 32}}},
            {"trial_id": "C_LoRA", "arm": "Last4_LoRA", "fixed_endpoint_dev_full_512": {"all": {"mean_cost": 0.1340, "severe_count": 14}, "diagnostics": {"catastrophic_cost_ge_08_count": 33}}},
            {"trial_id": "D_H1", "arm": "H1", "fixed_endpoint_dev_full_512": {"all": {"mean_cost": 0.1345, "severe_count": 15}, "diagnostics": {"catastrophic_cost_ge_08_count": 34}}},
        ]
        chosen = select_phase2_finalists(mock, max_finalists=3)
        self.assertEqual([x["trial_id"] for x in chosen], ["A_U1_1", "C_LoRA", "D_H1"])

    def test_cosine_tail_lr_schedule(self):
        T = 7500
        hold = int(round(0.60 * T))
        for t in (1, 1250, 2500, hold):
            self.assertAlmostEqual(
                lr_multiplier_p2(t, T, "cosine_tail"), lr_multiplier(t), places=12
            )
            self.assertAlmostEqual(
                lr_multiplier_p2(t, T, "inv_sqrt"), lr_multiplier(t), places=12
            )
        prev = lr_multiplier_p2(hold, T, "cosine_tail")
        for t in range(hold + 100, T + 1, 100):
            cur = lr_multiplier_p2(t, T, "cosine_tail")
            self.assertLess(cur, prev)
            prev = cur
        self.assertAlmostEqual(
            lr_multiplier_p2(T, T, "cosine_tail"),
            0.05 * lr_multiplier(hold),
            places=12,
        )

    def test_flex_checkpoint_hash_tamper_rejected(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import kev.checkpoint as kev_ckpt

        with tempfile.TemporaryDirectory() as tmpdir:
            ck = Path(tmpdir)
            delta = ck / "flex_deltas.safetensors"
            delta.write_bytes(b"corrupted")
            (ck / "meta.json").write_text(
                json.dumps(
                    {
                        "schema": "kev.checkpoint/1",
                        "base": "Qwen/Qwen3.5-0.8B-Base",
                        "extra": {
                            "head_capacity": {
                                "arm": "L23_LoRA",
                                "loader_version": 2,
                                "flex_delta_file": "flex_deltas.safetensors",
                                "flex_delta_sha256": "0" * 64,
                                "flex_delta_keys": [],
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            dummy_model = SimpleNamespace(
                eval=lambda: dummy_model,
                requires_grad_=lambda _: dummy_model,
                lm=SimpleNamespace(gradient_checkpointing_disable=lambda: None),
            )
            dummy_ck = SimpleNamespace(
                meta=SimpleNamespace(
                    base="",
                    base_revision=None,
                    extra={
                        "head_capacity": {
                            "arm": "L23_LoRA",
                            "loader_version": 2,
                            "flex_delta_file": "flex_deltas.safetensors",
                            "flex_delta_sha256": "0" * 64,
                            "flex_delta_keys": [],
                        }
                    },
                ),
                load=lambda device, opts: (None, dummy_model),
            )
            with patch.object(kev_ckpt, "Checkpoint", return_value=dummy_ck), patch(
                "kev2048_release.head_capacity.explore_8h_p2.fit.no_dropout"
            ):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    load_flex_checkpoint(Path("assets/qwen-base"), ck, device="cpu")


if __name__ == "__main__":
    unittest.main()
