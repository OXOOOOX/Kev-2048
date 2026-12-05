"""Unit tests for 150-seed cross-cohort RL replication driver."""

from __future__ import annotations

import ast
from pathlib import Path
import tempfile
import unittest

from kev2048_release.head_capacity.aux_prethink_r2 import BLIND_DEV50_SEEDS
from kev2048_release.head_capacity.dagger_bl import FRESH_DEV50_SEEDS
from kev2048_release.head_capacity.online_rl_grpo import RL_BLIND_DEV50_SEEDS, RL_TRAIN_SEEDS
from kev2048_release.head_capacity.rl_replication_150 import (
    HIST_BLIND50_GAMES,
    HIST_FRESH50_GAMES,
    HIST_RL_BLIND50_GAMES,
    aggregate_teacher_stage_metrics,
    build_arg_parser,
    load_verified_historical_episodes,
    verify_150_seed_isolation,
)


class TestRLReplication150(unittest.TestCase):
    def test_150_seed_isolation_and_rejection(self) -> None:
        cohorts = {
            "fresh50": FRESH_DEV50_SEEDS,
            "blind50": BLIND_DEV50_SEEDS,
            "rl_blind50": RL_BLIND_DEV50_SEEDS,
        }
        iso = verify_150_seed_isolation(cohorts)
        self.assertEqual(iso["total_unique_seeds"], 150)
        self.assertEqual(iso["overlap_with_final_test"], 0)
        self.assertEqual(iso["overlap_with_rl_train"], 0)
        self.assertEqual(iso["final_test_seeds_used"], 0)

        with self.assertRaises(RuntimeError):
            verify_150_seed_isolation({**cohorts, "fresh50": FRESH_DEV50_SEEDS[:49] + [2611230200]})
        with self.assertRaises(RuntimeError):
            verify_150_seed_isolation({**cohorts, "fresh50": FRESH_DEV50_SEEDS[:49] + [RL_TRAIN_SEEDS[0]]})
        with self.assertRaises(RuntimeError):
            verify_150_seed_isolation({**cohorts, "fresh50": FRESH_DEV50_SEEDS[:49] + [BLIND_DEV50_SEEDS[0]]})

    def test_historical_episodes_verification_and_corruption_guard(self) -> None:
        if all(
            (d / "episodes.jsonl").is_file()
            for d in (HIST_FRESH50_GAMES, HIST_BLIND50_GAMES, HIST_RL_BLIND50_GAMES)
        ):
            r2_f = load_verified_historical_episodes(HIST_FRESH50_GAMES, "DAgger_BL_R2_Full24_1ep", FRESH_DEV50_SEEDS)
            r2_b = load_verified_historical_episodes(HIST_BLIND50_GAMES, "DAgger_BL_R2_Full24_1ep", BLIND_DEV50_SEEDS)
            r2_r = load_verified_historical_episodes(HIST_RL_BLIND50_GAMES, "DAgger_BL_R2", RL_BLIND_DEV50_SEEDS)
            rl_r = load_verified_historical_episodes(HIST_RL_BLIND50_GAMES, "iter-004", RL_BLIND_DEV50_SEEDS)
            self.assertEqual(len(r2_f), 50)
            self.assertEqual(len(r2_b), 50)
            self.assertEqual(len(r2_r), 50)
            self.assertEqual(len(rl_r), 50)

        # Reject corrupted trace SHA-256
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp)
            (gdir / "moves").mkdir()
            tp = gdir / "moves" / "bad.jsonl"
            tp.write_text('{"step":1}\n', encoding="utf-8")
            (gdir / "episodes.jsonl").write_text(
                '{"arm_label":"DAgger_BL_R2","seed":1,"canonical_bl":true,'
                '"merged_fp32_inference":true,"exception":null,'
                '"trace_rel":"moves/bad.jsonl","trace_sha256":"0000"}\n',
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                load_verified_historical_episodes(gdir, "DAgger_BL_R2", [1])

    def test_aggregate_teacher_stage_metrics_weighted_exact(self) -> None:
        r1 = {
            "all": {"n_steps": 100, "misses": 40, "mean_cost": 0.10, "cost_ge_025_count": 10},
            "early": {"n_steps": 30, "misses": 15, "mean_cost": 0.20, "cost_ge_025_count": 5},
            "middle": {"n_steps": 50, "misses": 20, "mean_cost": 0.06, "cost_ge_025_count": 4},
            "late": {"n_steps": 20, "misses": 5, "mean_cost": 0.05, "cost_ge_025_count": 1},
        }
        r2 = {
            "all": {"n_steps": 300, "misses": 120, "mean_cost": 0.20, "cost_ge_025_count": 70},
            "early": {"n_steps": 90, "misses": 45, "mean_cost": 0.20, "cost_ge_025_count": 25},
            "middle": {"n_steps": 150, "misses": 60, "mean_cost": 0.22, "cost_ge_025_count": 36},
            "late": {"n_steps": 60, "misses": 15, "mean_cost": 0.15, "cost_ge_025_count": 9},
        }
        agg = aggregate_teacher_stage_metrics([r1, r2])
        self.assertEqual(agg["all"]["n_steps"], 400)
        self.assertEqual(agg["all"]["misses"], 160)
        self.assertEqual(agg["all"]["cost_ge_025_count"], 80)
        self.assertAlmostEqual(agg["all"]["mean_cost"], (10.0 + 60.0) / 400.0, places=9)

    def test_no_forbidden_imports_and_cli(self) -> None:
        src = Path("src/kev2048_release/head_capacity/rl_replication_150.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn("preparation", node.module)
                self.assertNotIn("experiment", node.module)
        args = build_arg_parser().parse_args(["--out", "runs/tmp-rep", "--short-trial"])
        self.assertTrue(args.short_trial)


if __name__ == "__main__":
    unittest.main()
