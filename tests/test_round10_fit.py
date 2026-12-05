"""CPU-only contracts for the Round 10 teacher comparison."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as error:  # keep the no-ML discovery suite usable
    raise unittest.SkipTest("round10-fit tests require torch") from error

from kev2048_release import round10_fit


def _row(index, stage, *, action="up"):
    moves = ["up", "down", "left"]
    values = {"up": 3.0, "down": 2.0, "left": 1.0}
    return dict(board=[[index]], episode_id=f"e{index}", ply=index, stage=stage,
                valid_moves=moves, best_actions=["up"], action=action,
                action_values=values, source_policy="teacher")


def _prediction(move):
    moves = ["up", "down", "left"]
    probability = [0.8, 0.1, 0.1] if move == "up" else [0.1, 0.8, 0.1]
    return dict(predicted=move, best_hit=move == "up", exact_hit=move == "up",
                probabilities=probability)


class Round10FitTests(unittest.TestCase):
    def test_exact_reuse_includes_legal_order_and_action(self):
        source = [_row(1, "early"), _row(2, "middle")]
        source_features = [(torch.ones(2), torch.ones(3, 2)),
                           (torch.full((2,), 2.), torch.full((3, 2), 2.))]
        same = copy.deepcopy(source[0])
        reordered = copy.deepcopy(source[0])
        reordered["valid_moves"] = ["down", "up", "left"]
        changed_action = copy.deepcopy(source[0])
        changed_action["action"] = "down"
        result = round10_fit._source_mapping([same, reordered, changed_action], source, source_features)
        self.assertIs(result[0], source_features[0])
        self.assertIsNone(result[1])
        self.assertIsNone(result[2])

    def test_panel_summary_uses_screen_R_and_stage_metrics(self):
        rows = [_row(i, stage) for i, stage in enumerate(("early", "middle", "late"))]
        predictions = [_prediction("up"), _prediction("down"), _prediction("up")]
        result = round10_fit._panel_summary(rows, predictions)
        self.assertEqual(result["best_hits"], 2)
        self.assertAlmostEqual(result["best_rate"], 2 / 3)
        self.assertIn("early", result["stages"])
        self.assertAlmostEqual(result["R"], .35 * .5)

    def test_manifest_stability_ignores_cache_status_only(self):
        old = {"splits": {"train": {"shards": [{"status": "miss", "key": "k"}]}},
               "identity": "id"}
        new = {"splits": {"train": {"shards": [{"status": "hit", "key": "k"}]}},
               "identity": "id"}
        self.assertEqual(round10_fit._stable_manifest(old), round10_fit._stable_manifest(new))

    def test_completed_panel_is_hash_checked_and_read_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data").mkdir()
            (root / "features").mkdir()
            (root / "panel").mkdir()
            panel = root / "data" / "panel.jsonl"
            panel.write_text("{}\n", encoding="utf-8")
            manifest = root / "features" / "manifest.json"
            manifest.write_text("{}\n", encoding="utf-8")
            predictions = root / "panel" / "predictions.json"
            predictions.write_text("[]\n", encoding="utf-8")
            resolved = {"identity": "round10-id", "config": {}}
            report = dict(status="completed", identity="round10-id",
                          predictions=str(predictions), predictions_sha256=round10_fit.digest(predictions),
                          feature_manifest=str(manifest), feature_manifest_sha256=round10_fit.digest(manifest),
                          panel_data_sha256=round10_fit.digest(panel),
                          artifacts={"predictions.json": round10_fit.digest(predictions)})
            (root / "panel" / "result.json").write_text(json.dumps(report), encoding="utf-8")
            with patch.object(round10_fit, "read", side_effect=AssertionError("must not reread panel")), \
                 patch.object(round10_fit, "write", side_effect=AssertionError("must not rewrite panel")):
                self.assertEqual(round10_fit.evaluate_panel(root, resolved), report)

    def test_feature_manifest_survives_cold_then_warm_shards(self):
        source_rows = [_row(10, "early"), _row(11, "middle")]
        dev_rows = [_row(20, "early"), _row(21, "late")]
        panel_rows = [_row(10, "early"), _row(21, "late")]
        features = [(torch.full((2,), float(index)), torch.full((3, 2), float(index)))
                    for index in range(4)]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            out = root / "out"
            (out / "data").mkdir(parents=True)
            data_root = root / "dataset"
            data_root.mkdir()
            (data_root / "dev.jsonl").write_text("\n".join(json.dumps(row) for row in dev_rows) + "\n",
                                                  encoding="utf-8")
            (out / "data" / "train.jsonl").write_text(
                "\n".join(json.dumps(row) for row in source_rows) + "\n", encoding="utf-8")
            (out / "data" / "panel.jsonl").write_text(
                "\n".join(json.dumps(row) for row in panel_rows) + "\n", encoding="utf-8")
            resolved = {"identity": "id", "source_run": str(root / "source")}
            config = {"device": "cpu", "data": str(data_root)}
            (root / "source" / "data").mkdir(parents=True)
            (root / "source" / "data" / "train-4000.jsonl").write_text(
                "\n".join(json.dumps(row) for row in source_rows) + "\n", encoding="utf-8")
            with patch.object(round10_fit, "SHARD_ROWS", 1), \
                 patch.object(round10_fit.round8_inputs, "load_features",
                              return_value=(source_rows, dev_rows, features[:2], features[2:])):
                first = round10_fit._load_training_features(
                    out, resolved, config, source_rows, dev_rows, panel_rows,
                    round10_fit._NoEvents(), float("inf"))
                second = round10_fit._load_training_features(
                    out, resolved, config, source_rows, dev_rows, panel_rows,
                    round10_fit._NoEvents(), float("inf"))
            self.assertEqual(first[3], second[3])
            self.assertTrue(all(shard["file_sha256"] for shard in first[3]["splits"]["panel"]["shards"]))


if __name__ == "__main__":
    unittest.main()
