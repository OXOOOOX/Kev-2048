"""Experiment boundary tests: identity, subset mapping, cache reuse and persistence."""
from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kev2048_release import experiment


class ExperimentTest(unittest.TestCase):
    def test_config_rejects_unsafe_trials_and_bad_limits(self):
        config_path = Path(__file__).resolve().parents[1] / "configs/round1-head-2000.json"
        original = json.loads(config_path.read_text())
        self.assertEqual(len(experiment.load_config(config_path)["trials"]), 4)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            for key, value in (("batch_size", 0), ("relative_min_delta", 1), ("grad_clip", float("nan"))):
                config = deepcopy(original)
                config[key] = value
                path.write_text(json.dumps(config))
                with self.assertRaises(ValueError):
                    experiment.load_config(path)
            config = deepcopy(original)
            config["trials"][0]["id"] = "../escape"
            path.write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                experiment.load_config(path)

    def test_subset_mapping_requires_exact_unique_rows(self):
        master = [dict(episode_id="game", ply=i, label=i % 2) for i in range(4)]
        self.assertEqual(experiment.subset_indices(master, [master[3], master[0]]), [3, 0])
        for subset in ([master[0], master[0]], [dict(master[0], label=9)], [dict(master[0], ply=10)]):
            with self.assertRaises(ValueError):
                experiment.subset_indices(master, subset)

    def test_reload_parity_rejects_probability_and_action_changes(self):
        expected = [dict(predicted="up", probabilities=[.6, .4])]
        self.assertEqual(experiment.assert_prediction_parity(expected, expected)["rows"], 1)
        for actual in ([dict(predicted="down", probabilities=[.6, .4])],
                       [dict(predicted="up", probabilities=[.5, .5])],
                       [dict(predicted="up", probabilities=[.6, float("nan")])], []):
            with self.assertRaises(ValueError):
                experiment.assert_prediction_parity(expected, actual)

    @unittest.skipUnless(find_spec("torch"), "optional torch dependency required")
    def test_state_round_trip_and_corruption(self):
        import torch
        with tempfile.TemporaryDirectory() as folder:
            trial = Path(folder)
            state = dict(next_epoch=3, tensor=torch.arange(3), optimizer_state={0: {"step": torch.tensor(2.)}})
            experiment.save_fit_state(trial, state, "identity")
            restored = experiment.load_fit_state(trial, "identity")
            self.assertTrue(torch.equal(restored["tensor"], state["tensor"]))
            experiment.save_fit_state(trial, dict(state, next_epoch=4), "identity")
            self.assertEqual(experiment.load_fit_state(trial, "identity")["next_epoch"], 4)
            self.assertEqual(len(list((trial / "states").glob("*.pt"))), 2)
            with self.assertRaises(ValueError):
                experiment.load_fit_state(trial, "different")
            pointer = json.loads((trial / "state.json").read_text())
            (trial / pointer["file"]).write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                experiment.load_fit_state(trial, "identity")

    @unittest.skipUnless(find_spec("torch") and find_spec("kev"), "optional native dependencies required")
    def test_sharded_cache_reuses_features_and_checks_native_parity(self):
        import torch
        from kev2048_release import native, feature_cache
        rows = [dict(episode_id="game", ply=i, valid_moves=["up", "down"]) for i in range(5)]
        pairs = [(torch.full((4,), float(i)), torch.ones(2, 4) * i) for i in range(5)]
        model = SimpleNamespace(lm=SimpleNamespace(config=SimpleNamespace(hidden_size=4)))
        events = SimpleNamespace(emit=lambda *a, **kw: None)
        with tempfile.TemporaryDirectory() as folder:
            config = dict(data=folder, base=folder, checkpoint=folder, feature_cache=folder, device="cpu")
            resolved = dict(data_files={"train.jsonl": "train", "dev.jsonl": "dev"})
            with patch.object(native, "_encoding_identity", return_value={}), \
                 patch.object(experiment.inspect, "getsource", return_value="test extraction source"), \
                 patch.object(feature_cache, "cache_key", return_value="a" * 64), \
                 patch.object(feature_cache, "frozen_inputs", return_value={}), \
                 patch.object(experiment, "official_features", return_value=pairs) as encode, \
                 patch.object(native, "parity", return_value={"rows": 5}) as parity:
                args = (config, resolved, {}, None, model, None, dict(train=rows, dev=rows), "train", events, time.time()+60)
                first, cold = experiment.features_for_split(*args)
                second, warm = experiment.features_for_split(*args)
                self.assertEqual(encode.call_count, 1)
                self.assertEqual(parity.call_count, 2)
                self.assertEqual(cold["chunks"][0]["status"], "miss")
                self.assertEqual(warm["chunks"][0]["status"], "hit")
                self.assertTrue(torch.equal(first[-1][1], second[-1][1]))

    @unittest.skipUnless(find_spec("torch") and find_spec("kev"), "optional native dependencies required")
    def test_official_feature_capture_uses_serving_and_cleans_up_hook(self):
        import torch
        from kev2048_release import native
        class Pointer(torch.nn.Module):
            def forward(self, q, k):
                return k @ q
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = Pointer()
            def probs(self, record):
                return [self.head(record["query"], record["options"]).softmax(-1)]
        model = Model().eval()
        rows = [dict(valid_moves=["up", "down"], query=torch.arange(4.), options=torch.ones(2, 4))]
        with patch.object(native, "record", side_effect=lambda tok, model, row: row):
            features = experiment.official_features(None, model, rows)
            self.assertTrue(torch.equal(features[0][0], rows[0]["query"]))
            self.assertNotEqual(features[0][0].data_ptr(), rows[0]["query"].data_ptr())
            self.assertEqual(len(model.head._forward_pre_hooks), 0)
            with patch.object(model, "probs", side_effect=RuntimeError("interrupted")):
                with self.assertRaises(RuntimeError):
                    experiment.official_features(None, model, rows)
            self.assertEqual(len(model.head._forward_pre_hooks), 0)


if __name__ == "__main__":
    unittest.main()
