"""CPU contracts for the Round 12 on-policy head fit."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as error:  # keep the no-ML discovery suite usable
    raise unittest.SkipTest("round12-fit tests require torch") from error

from kev2048_release import round12_fit


def _row(index, stage="late", source="teacher"):
    moves = ["up", "down"]
    return dict(board=[[index]], valid_moves=moves, action_values={"up": 2.0, "down": 1.0},
                action="up", best_actions=["up"], tie_epsilon=0.0, split="train", stage=stage,
                source_policy=source, episode_id=f"e{index}", episode_seed=index, ply=index)


class Round12FitTests(unittest.TestCase):
    def test_replacement_plan_requires_exact_same_indices_and_stage_quota(self):
        old = [_row(index, "early" if index < 500 else "middle" if index < 1000 else "late")
               for index in range(4000)]
        new = list(old)
        for index in range(1000):
            new[index] = _row(index + 10000, old[index]["stage"], "current-kev")
        plan = round12_fit._replacement_plan(old, new)
        self.assertEqual(len(plan["same_indices"]), 3000)
        self.assertEqual(plan["stage_counts"], {"early": 500, "middle": 500, "late": 0})
        new[1000] = _row(99999, "late", "current-kev")
        with self.assertRaises(round12_fit.Round12Error):
            round12_fit._replacement_plan(old, new)

    def test_train_shards_reuse_three_quarters_and_encode_only_replacements(self):
        rows = [_row(index, "early" if index < 1200 else "middle" if index < 2400 else "late",
                    "current-kev" if index < 1000 else "teacher") for index in range(4000)]
        baseline = [(torch.full((2,), float(index)), torch.full((2, 2), float(index)))
                    for index in range(4000)]
        plan = {"same_indices": list(range(1000, 4000)),
                "changed_indices": list(range(1000)),
                "same_indices_sha256": "same", "changed_indices_sha256": "changed"}
        with tempfile.TemporaryDirectory() as temporary:
            calls = []

            def encode(_tokenizer, _model, row):
                calls.append(row["board"][0][0])
                value = float(row["board"][0][0])
                return torch.full((2,), value), torch.full((2, 2), value)

            with patch.object(round12_fit.round10_fit, "_encode_single", side_effect=encode):
                first, info = round12_fit._encode_train_features(
                    Path(temporary), "id", rows, baseline, plan, "base-manifest", {"device": "cpu"},
                    object(), object(), float("inf"))
            self.assertEqual(len(calls), 1000)
            self.assertTrue(torch.equal(first[1500][0], baseline[1500][0]))
            self.assertTrue(torch.equal(first[1500][1], baseline[1500][1]))
            calls.clear()
            with patch.object(round12_fit.round10_fit, "_encode_single", side_effect=encode):
                second, warm = round12_fit._encode_train_features(
                    Path(temporary), "id", rows, baseline, plan, "base-manifest", {"device": "cpu"},
                    object(), object(), float("inf"))
            self.assertEqual(calls, [])
            self.assertEqual(info, warm)
            self.assertTrue(all(path["file_sha256"] for path in info["shards"]))
            self.assertTrue(all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
                                for a, b in zip(first, second, strict=True)))

    def test_candidate_for_has_onpolicy_identity(self):
        report = {"status": "completed", "arm": round12_fit.ARM, "best_epoch": 3,
                  "checkpoint_files": {"head.pt": "x"},
                  "artifacts": {"dev-predictions.json": "y"}, "screen": {"R": 0.1}}
        with tempfile.TemporaryDirectory() as temporary:
            result_path = Path(temporary) / "training" / "result.json"
            result_path.parent.mkdir()
            result_path.write_text("{}", encoding="utf-8")
            candidate = round12_fit.candidate_for(temporary, report)
        self.assertEqual(candidate["id"], "onpolicy-4000-kl0")
        self.assertEqual(candidate["training_kind"], "head")
        self.assertEqual(candidate["train_rows"], 4000)

    def test_panel_records_name_the_two_real_arms(self):
        rows = [_row(1, "early"), _row(2, "middle"), _row(3, "late")]
        def prediction(move):
            return dict(predicted=move, best_hit=move == "up", exact_hit=move == "up",
                        probabilities=[1.0, 0.0])
        records = round12_fit._panel_records(rows, [prediction("up") for _ in rows],
                                             [prediction("down") for _ in rows])
        self.assertEqual(records[0]["baseline_arm"], "teacher-4000-kl0")
        self.assertEqual(records[0]["onpolicy_arm"], round12_fit.ARM)
        self.assertIn("onpolicy", records[0])
        self.assertNotIn("pure_teacher", records[0])

    def test_real_round10_archive_panel_preflight_if_present(self):
        root = Path("runs/round10-teacher-4k-20261123").resolve()
        if not (root / "resolved-config.json").is_file():
            self.skipTest("sealed Round 10 archive is not present")
        lock = json.loads((root / "resolved-config.json").read_text(encoding="utf-8"))
        resolved = dict(identity="round12-preflight", arm=round12_fit.ARM, config=lock["config"],
                        baseline_run=str(root), training_recipe=lock["training_recipe"],
                        initial_head_sha256=lock["initial_head_sha256"], frozen_files=lock["frozen_files"],
                        dev_file_sha256=lock["dev_file_sha256"],
                        panel_file_sha256=lock["data_files"]["panel.jsonl"],
                        train_rows=4000, dev_rows=2000, panel_rows=1000)
        bundle = round12_fit._baseline_bundle(resolved, lock["config"], "cpu", splits=("panel",))
        self.assertEqual(len(bundle["features"]["panel"]), 1000)
        self.assertEqual(bundle["manifest"]["hidden_size"], 1024)


if __name__ == "__main__":
    unittest.main()
