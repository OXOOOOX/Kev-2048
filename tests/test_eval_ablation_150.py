"""Unit tests for unified FP32 150-seed multi-arm blind evaluation driver."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from kev2048_release.head_capacity import eval_ablation_150
from kev2048_release.head_capacity.reporting import _strict_parse_jsonl


class TestEvalAblation150(unittest.TestCase):
    def test_parse_arm_spec_and_cli_defaults(self) -> None:
        lbl, path = eval_ablation_150.parse_arm_spec("ArmA_FP32=runs/foo/iter-002")
        self.assertEqual(lbl, "ArmA_FP32")
        self.assertEqual(path, Path("runs/foo/iter-002"))

        for bad in ("missing_equals", "=runs/foo", "ArmA=", "  =  "):
            with self.assertRaises(ValueError):
                eval_ablation_150.parse_arm_spec(bad)

        args = eval_ablation_150.build_arg_parser().parse_args(
            ["--out", "runs/tmp-eval", "--arm", "A=runs/a", "--arm", "B=runs/b"]
        )
        self.assertEqual(args.device, "cuda")
        self.assertTrue(args.teacher_dir.endswith("teacher-build-v2"))
        self.assertEqual(len(args.arm), 2)
        self.assertFalse(args.short_trial)

    def test_seed_isolation_and_simulate_error_progress(self) -> None:
        iso = eval_ablation_150.verify_150_seed_isolation(
            {
                "fresh50": eval_ablation_150.FRESH_DEV50_SEEDS,
                "blind50": eval_ablation_150.BLIND_DEV50_SEEDS,
                "rl_blind50": eval_ablation_150.RL_BLIND_DEV50_SEEDS,
            }
        )
        self.assertEqual(iso["total_unique_seeds"], 150)
        self.assertEqual(iso["final_test_seeds_used"], 0)
        self.assertEqual(iso["overlap_with_final_test"], 0)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "err-eval"
            args = eval_ablation_150.build_arg_parser().parse_args(
                [
                    "--out",
                    str(out),
                    "--arm",
                    "A=runs/a",
                    "--arm",
                    "B=runs/b",
                    "--simulate-error",
                ]
            )
            with self.assertRaises(RuntimeError):
                eval_ablation_150.run_eval_ablation_150(args)
            events = _strict_parse_jsonl(out / "progress.jsonl")
            self.assertEqual(events[0]["status"], "loading")
            self.assertEqual(events[-1]["status"], "error")
            self.assertEqual(events[-1]["phase"], "error")


if __name__ == "__main__":
    unittest.main()
