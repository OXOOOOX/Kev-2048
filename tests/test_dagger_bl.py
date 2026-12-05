"""Unit tests for DAgger-BL-R1 seed isolation, stratified curation, clean imports, and workbench labels."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import unittest

from kev2048_release.head_capacity.dagger_bl import (
    ARM_NAME,
    DAGGER_DEV_SEEDS,
    DAGGER_R2_DEV_SEEDS,
    DAGGER_R2_STAGE_QUOTAS,
    DAGGER_R2_TRAIN_SEEDS,
    DAGGER_STAGE_QUOTAS,
    DAGGER_TRAIN_SEED,
    DAGGER_TRAIN_SEEDS,
    FRESH_DEV50_SEEDS,
    REPLAY_R2_STAGE_QUOTAS,
    TRIAL_ID,
    _board_sha256,
    _d4_sha256,
    build_arg_parser,
    curate_dagger_split,
    get_round_preset,
    verify_dagger_seed_isolation,
)
from kev2048_release.head_capacity.explore_8h import safe_trial_label
from kev2048_release.head_capacity.explore_8h_p3 import CONFIRM_SEEDS


class TestDAggerBL(unittest.TestCase):
    def test_seed_isolation_and_clean_imports(self):
        src = Path("src/kev2048_release/head_capacity/dagger_bl.py").read_text(encoding="utf-8")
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

        self.assertEqual(len(DAGGER_TRAIN_SEEDS), 90)
        self.assertEqual(len(DAGGER_DEV_SEEDS), 10)
        plan = json.loads(Path("runs/preparation-20261123/plan.json").read_text(encoding="utf-8"))
        self.assertEqual(len(set(DAGGER_TRAIN_SEEDS + DAGGER_DEV_SEEDS) & set(plan["seeds"]["final_test"])), 0)
        self.assertEqual(len(set(DAGGER_TRAIN_SEEDS + DAGGER_DEV_SEEDS) & set(CONFIRM_SEEDS)), 0)

        fake_ctx = {
            "train_rows": [{"episode_seed": 2611230700}],
            "dev_full_rows": [{"episode_seed": 2611234700}],
            "dev_hist_rows": [{"episode_seed": 2611234701}],
        }
        iso = verify_dagger_seed_isolation(
            parent_root=Path("runs/head-capacity-20261124-1812"),
            ab_ctx=fake_ctx,
            train_seeds=DAGGER_TRAIN_SEEDS,
            dev_seeds=DAGGER_DEV_SEEDS,
        )
        self.assertTrue(iso["passed"])
        self.assertEqual(iso["final_test_seeds_used"], 0)
        self.assertTrue(all(v == 0 for v in iso["overlaps"].values()))

        with self.assertRaises(RuntimeError):
            verify_dagger_seed_isolation(
                parent_root=Path("runs/head-capacity-20261124-1812"),
                ab_ctx=fake_ctx,
                train_seeds=DAGGER_TRAIN_SEEDS + [plan["seeds"]["final_test"][0]],
                dev_seeds=DAGGER_DEV_SEEDS,
            )

    def test_curate_dagger_split_quotas_miss_priority_and_labels(self):
        rows = []
        idx = 0
        for st, count in (("early", 50), ("middle", 40), ("late", 20)):
            for i in range(count):
                miss = i < int(count * 0.7)
                reg = 0.5 if (miss and i % 2 == 0) else (0.1 if miss else 0.0)
                rows.append(
                    {
                        "row_id": f"r:{idx}",
                        "stage": st,
                        "d4_sha256": f"h:{idx:04d}",
                        "source_best_hit": not miss,
                        "normalized_teacher_regret": reg,
                    }
                )
                idx += 1

        cur = curate_dagger_split(
            rows,
            target_total=50,
            stage_quotas={"early": 25, "middle": 15, "late": 10},
            miss_frac=0.60,
            seed=96730200,
        )
        self.assertEqual(len(cur), 50)
        self.assertEqual(len({r["d4_sha256"] for r in cur}), 50)
        self.assertEqual(sum(1 for r in cur if r["stage"] == "early"), 25)
        self.assertEqual(sum(1 for r in cur if r["stage"] == "middle"), 15)
        self.assertEqual(sum(1 for r in cur if r["stage"] == "late"), 10)
        # 60% of 50 = 30 misses (each stage has >60% severe misses, so all 30 selected misses have regret >= 0.25)
        self.assertEqual(sum(1 for r in cur if not r["source_best_hit"]), 30)
        self.assertEqual(sum(1 for r in cur if float(r["normalized_teacher_regret"]) >= 0.25), 30)

        # Shortfall redistribution when late has only 5 available rows instead of 10
        rows_short = [r for r in rows if r["stage"] != "late"] + [r for r in rows if r["stage"] == "late"][:5]
        cur2 = curate_dagger_split(
            rows_short,
            target_total=50,
            stage_quotas={"early": 25, "middle": 15, "late": 10},
            miss_frac=0.60,
            seed=96730200,
        )
        self.assertEqual(len(cur2), 50)
        self.assertEqual(sum(1 for r in cur2 if r["stage"] == "late"), 5)

        self.assertEqual(sum(DAGGER_STAGE_QUOTAS.values()), 8000)
        b_rot = [[0, 0, 0, 2], [0, 0, 0, 0], [0, 0, 0, 0], [4, 0, 0, 0]]
        b_ref = [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 4]]
        self.assertEqual(_d4_sha256(b_rot), _d4_sha256(b_ref))
        self.assertNotEqual(_board_sha256(b_rot), _board_sha256(b_ref))

        safe_re = re.compile(r"^[\w -]{1,80}$")
        self.assertRegex(TRIAL_ID, safe_re)
        self.assertRegex(safe_trial_label(ARM_NAME, TRIAL_ID, DAGGER_TRAIN_SEED), safe_re)
        self.assertRegex(f"dagger_{TRIAL_ID}", safe_re)

        args = build_arg_parser().parse_args(["--run-root", "runs/test-dagger"])
        self.assertEqual(args.round, "r1")
        self.assertIsNone(args.trial_id)
        self.assertEqual(args.mode, "all")

    def test_r2_preset_unbiased_curation_and_50seed_isolation(self):
        r2 = get_round_preset("r2")
        self.assertIsNone(r2["miss_frac"])
        self.assertEqual(sum(DAGGER_R2_STAGE_QUOTAS.values()), 10000)
        self.assertEqual(sum(REPLAY_R2_STAGE_QUOTAS.values()), 10000)
        self.assertEqual(DAGGER_R2_STAGE_QUOTAS["late"], 3000)
        self.assertEqual(REPLAY_R2_STAGE_QUOTAS["late"], 3000)
        self.assertEqual(len(DAGGER_R2_TRAIN_SEEDS), 120)
        self.assertEqual(len(DAGGER_R2_DEV_SEEDS), 10)
        self.assertEqual(len(FRESH_DEV50_SEEDS), 50)

        fake_ctx = {
            "train_rows": [{"episode_seed": 2611230700}],
            "dev_full_rows": [{"episode_seed": 2611234700}],
            "dev_hist_rows": [{"episode_seed": 2611234701}],
        }
        iso = verify_dagger_seed_isolation(
            parent_root=Path("runs/head-capacity-20261124-1812"),
            ab_ctx=fake_ctx,
            train_seeds=DAGGER_R2_TRAIN_SEEDS,
            dev_seeds=DAGGER_R2_DEV_SEEDS,
            extra_forbidden_seeds={
                "r1_rollout": DAGGER_TRAIN_SEEDS + DAGGER_DEV_SEEDS,
                "fresh_dev50": FRESH_DEV50_SEEDS,
            },
        )
        self.assertTrue(iso["passed"])
        self.assertEqual(iso["final_test_seeds_used"], 0)
        self.assertTrue(all(v == 0 for v in iso["overlaps"].values()))

        # Unbiased (miss_frac=None) curation preserves quotas & uniqueness without skewing miss fraction
        rows = []
        idx = 0
        for st, cnt in (("early", 40), ("middle", 60), ("late", 50)):
            for i in range(cnt):
                rows.append(
                    {
                        "row_id": f"r2:{idx}",
                        "stage": st,
                        "d4_sha256": f"r2h:{idx:04d}",
                        "source_best_hit": (i % 2 == 0),
                        "normalized_teacher_regret": 0.0 if (i % 2 == 0) else 0.4,
                    }
                )
                idx += 1
        cur = curate_dagger_split(
            rows,
            target_total=60,
            stage_quotas={"early": 15, "middle": 27, "late": 18},
            miss_frac=None,
            seed=r2["sample_seed"],
        )
        self.assertEqual(len(cur), 60)
        self.assertEqual(len({r["d4_sha256"] for r in cur}), 60)
        self.assertEqual(sum(1 for r in cur if r["stage"] == "early"), 15)
        self.assertEqual(sum(1 for r in cur if r["stage"] == "middle"), 27)
        self.assertEqual(sum(1 for r in cur if r["stage"] == "late"), 18)

        safe_re = re.compile(r"^[\w -]{1,80}$")
        self.assertRegex(r2["trial_id"], safe_re)
        self.assertRegex(safe_trial_label(ARM_NAME, r2["trial_id"], r2["train_seed"]), safe_re)
        self.assertRegex(f"confirm50_{r2['trial_id']}", safe_re)

        args = build_arg_parser().parse_args(["--round", "r2", "--run-root", "runs/dagger-bl-r2-20261126"])
        self.assertEqual(args.round, "r2")
        self.assertEqual(args.mode, "all")


if __name__ == "__main__":
    unittest.main()
