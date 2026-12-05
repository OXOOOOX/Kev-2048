"""Unit tests for Full24_LoRA layer bands, LR schedule, SAFE_LABELs, clean imports, & seed isolation."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import unittest

from kev2048_release.head_capacity.explore_8h import safe_trial_label
from kev2048_release.head_capacity.explore_8h_p2 import lr_multiplier_p2
from kev2048_release.head_capacity.explore_8h_p3 import CONFIRM_SEEDS
from kev2048_release.head_capacity.full24_lora import (
    ADAPTER_LR,
    ARM_NAME,
    HEAD_LR,
    LR_SCHEDULE,
    TARGET_EPOCHS,
    TRIAL_ID,
    build_arg_parser,
    classify_lora_band,
    lr_multiplier_full24,
)


class TestFull24LoRA(unittest.TestCase):
    def test_layer_band_classification_covers_0_to_23(self):
        for i in range(12):
            self.assertEqual(classify_lora_band(f"lm.base_model.model.layers.{i}.mlp.up_proj.lora_A.default.weight"), "layers_0_11")
        for i in range(12, 20):
            self.assertEqual(classify_lora_band(f"lm.base_model.model.layers.{i}.self_attn.q_proj.lora_B.default.weight"), "layers_12_19")
        for i in range(20, 24):
            self.assertEqual(classify_lora_band(f"lm.base_model.model.layers.{i}.linear_attn.in_proj_qkv.lora_A.default.weight"), "layers_20_23")
        with self.assertRaises(ValueError):
            classify_lora_band("lm.base_model.model.layers.24.mlp.down_proj.lora_A.default.weight")

    def test_cosine_tail_2ep_schedule_and_labels(self):
        total_steps = TARGET_EPOCHS * 1250
        self.assertEqual(total_steps, 2500)
        m1 = lr_multiplier_p2(1, total_steps, LR_SCHEDULE)
        m_mid = lr_multiplier_p2(1500, total_steps, LR_SCHEDULE)
        m_end = lr_multiplier_p2(2500, total_steps, LR_SCHEDULE)
        self.assertEqual(m1, 1.0)
        self.assertAlmostEqual(m_mid, (1250 / 1500) ** 0.5, places=6)
        self.assertAlmostEqual(m_end, m_mid * 0.05, places=6)

        safe_re = re.compile(r"^[\w -]{1,80}$")
        self.assertRegex(TRIAL_ID, safe_re)
        self.assertRegex(safe_trial_label(ARM_NAME, TRIAL_ID, 96730100), safe_re)
        self.assertRegex(f"full24_{TRIAL_ID}", safe_re)

    def test_clean_imports_and_seed_isolation(self):
        src = Path("src/kev2048_release/head_capacity/full24_lora.py").read_text(encoding="utf-8")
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

        plan = json.loads(Path("runs/preparation-20261123/plan.json").read_text(encoding="utf-8"))
        self.assertEqual(len(set(CONFIRM_SEEDS) & set(plan["seeds"]["final_test"])), 0)

    def test_warmup_cosine_schedule_and_delegation(self):
        total_steps = 1250
        self.assertAlmostEqual(lr_multiplier_full24(1, total_steps, "warmup_cosine"), 0.1 + 0.9 / 50.0, places=6)
        self.assertAlmostEqual(lr_multiplier_full24(25, total_steps, "warmup_cosine"), 0.1 + 0.9 * (25.0 / 50.0), places=6)
        self.assertAlmostEqual(lr_multiplier_full24(50, total_steps, "warmup_cosine"), 1.0, places=6)
        self.assertAlmostEqual(lr_multiplier_full24(650, total_steps, "warmup_cosine"), 0.525, places=6)
        self.assertAlmostEqual(lr_multiplier_full24(1250, total_steps, "warmup_cosine"), 0.05, places=6)
        self.assertEqual(
            lr_multiplier_full24(1500, 2500, "cosine_tail"),
            lr_multiplier_p2(1500, 2500, "cosine_tail"),
        )

    def test_arg_parser_defaults_and_continuation_overrides(self):
        parser = build_arg_parser()
        d_args = parser.parse_args(["--run-root", "runs/test-default"])
        self.assertEqual(d_args.trial_id, TRIAL_ID)
        self.assertEqual(d_args.epochs, TARGET_EPOCHS)
        self.assertEqual(d_args.start_epoch_index, 1)
        self.assertEqual(d_args.head_lr, HEAD_LR)
        self.assertEqual(d_args.adapter_lr, ADAPTER_LR)
        self.assertEqual(d_args.lr_schedule, LR_SCHEDULE)
        self.assertEqual(d_args.mid_eval_step, 0)
        self.assertIsNone(d_args.init_ckpt)
        self.assertIsNone(d_args.compare_prev_run)

        c_args = parser.parse_args(
            [
                "--run-root",
                "runs/full24-lora-ep3-canonbl-20261125",
                "--init-ckpt",
                "runs/full24-lora-canonbl-20261125/trials/Full24_LoRA_bal_2ep/checkpoints/epoch-002",
                "--trial-id",
                "Full24_LoRA_bal_ep3",
                "--epochs",
                "1",
                "--start-epoch-index",
                "3",
                "--head-lr",
                "1e-5",
                "--adapter-lr",
                "2.5e-6",
                "--lr-schedule",
                "warmup_cosine",
                "--mid-eval-step",
                "625",
            ]
        )
        self.assertEqual(c_args.trial_id, "Full24_LoRA_bal_ep3")
        self.assertEqual(c_args.epochs, 1)
        self.assertEqual(c_args.start_epoch_index, 3)
        self.assertAlmostEqual(c_args.head_lr, 1e-5)
        self.assertAlmostEqual(c_args.adapter_lr, 2.5e-6)
        self.assertEqual(c_args.lr_schedule, "warmup_cosine")
        self.assertEqual(c_args.mid_eval_step, 625)
        self.assertEqual(
            c_args.init_ckpt,
            Path("runs/full24-lora-canonbl-20261125/trials/Full24_LoRA_bal_2ep/checkpoints/epoch-002"),
        )
        safe_re = re.compile(r"^[\w -]{1,80}$")
        self.assertRegex(c_args.trial_id, safe_re)
        self.assertRegex(safe_trial_label(ARM_NAME, c_args.trial_id, 96730100), safe_re)
        self.assertRegex(f"full24_{c_args.trial_id}", safe_re)


if __name__ == "__main__":
    unittest.main()
