import copy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

try:
    import torch
    from torch import nn
except ModuleNotFoundError as error:  # keep the no-ML discovery suite usable
    raise unittest.SkipTest("round7-fit tests require torch") from error

from kev2048_release import round7_fit
from kev2048_release.experiment import ExperimentBudgetStop


class MockPointer(nn.Module):
    def __init__(self, d=4, p=3):
        super().__init__()
        self.q = nn.Linear(d, p)
        self.k = nn.Linear(d, p)
        self.scale = p ** -.5
        self.temperature = 1.0

    def forward(self, query, options):
        return (self.k(options) @ self.q(query)) * self.scale

    def many(self, queries, options, owner):
        return (self.k(options) * self.q(queries)[owner]).sum(-1) * self.scale


def rows_and_features(count, *, prefix="train"):
    generator = torch.Generator().manual_seed(7781 + count)
    rows, features = [], []
    for index in range(count):
        legal = ["up", "down", "left", "right"][:2 + index % 3]
        values = {move: float(len(legal) - position) for position, move in enumerate(legal)}
        rows.append(dict(episode_id=f"{prefix}-{index}", ply=index, board=[[index]],
                         valid_moves=legal, best_actions=legal[:1], action=legal[0],
                         action_values=values, stage=("early", "middle", "late")[index % 3],
                         source_policy="teacher", crowded=bool(index % 2),
                         max_tile=64 if index % 2 else 128))
        query = torch.randn(4, generator=generator)
        options = torch.randn(len(legal), 4, generator=generator)
        features.append((query, options))
    return rows, features


class Round7FitTests(unittest.TestCase):
    def test_prepare_features_reuses_master_and_encodes_fresh_union_once(self):
        master, master_features = rows_and_features(8)
        dev, dev_features = rows_and_features(4, prefix="dev")
        union = list(master[:7]) + [dict(master[7], episode_id="fresh", source_policy="current-kev", split="train")]
        union_features = master_features[:7] + [master_features[7]]
        head = MockPointer()
        fake_checks = {"train": {"rows": 8, "master_key": "master-key", "shards": {}},
                       "dev": {"rows": 4, "master_key": "master-key", "shards": {}}}
        fake_meta = SimpleNamespace()
        fresh = [union_features[-1]]
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            config = {"device": "cpu", "checkpoint": str(out / "checkpoint"), "base": str(out / "base")}
            resolved = {"identity": "run7", "files": {"checkpoint/head.pt": "head-sha"}}
            cache = {"train": {}, "dev": {}}
            with patch.object(round7_fit, "MASTER_ROWS", 8), \
                 patch.object(round7_fit, "DEV_ROWS", 4), \
                 patch.object(round7_fit, "UNION_ROWS", 8), \
                 patch.object(round7_fit.improve, "cached_inputs",
                              return_value=({"train": master_features, "dev": dev_features},
                                            fake_checks, head, fake_meta)), \
                 patch.object(round7_fit.correction_fit, "_new_features",
                              return_value=(fresh, {"key": "fresh-key", "rows": 1,
                                                    "file_sha256": "fresh-sha"})) as encode:
                prepared = round7_fit.prepare_features(config, out, master, dev, union,
                                                       None, None, resolved=resolved,
                                                       snapshot={}, cache=cache)
            encode.assert_called_once()
            self.assertEqual(len(prepared["train_features"]), 8)
            self.assertEqual(prepared["metadata"]["new_union_cache"]["key"], "fresh-key")
            self.assertTrue(Path(prepared["feature_lock"]).is_file())
            with self.assertRaises(round7_fit.Round7Error):
                round7_fit.prepare_features(config, out, master, dev,
                                            union[:-1] + [dict(union[-1], ply=99)], None, None,
                                            resolved=resolved, snapshot={}, cache=cache)

    def test_arm_fit_recipe_buckets_recovery_and_reload_evidence(self):
        train, train_features = rows_and_features(4)
        dev, dev_features = rows_and_features(6, prefix="dev")
        initial = MockPointer()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "feature-manifest.json"
            manifest.write_text("{}", encoding="utf-8")
            prepared = dict(train_features=train_features, dev_features=dev_features,
                            head=copy.deepcopy(initial), checkpoint_meta=SimpleNamespace(),
                            feature_manifest=str(manifest))
            config = {"checkpoint": str(root / "official"), "base": str(root / "base"),
                      "device": "cpu"}
            resolved = {"identity": "run7"}
            checkpoint_holder = {}

            def fake_save(folder, _config, _meta, state, _identity, _epoch):
                checkpoint = Path(folder) / "checkpoint"
                checkpoint.mkdir(exist_ok=True)
                torch.save(state, checkpoint / "head.pt")
                for name in round7_fit.FILES:
                    (checkpoint / name).write_bytes(b"fixture")
                checkpoint_holder["state"] = state
                meta.head = {name: value.detach().cpu().clone() for name, value in state.items()}
                meta.extra["kev2048_experiment"]["best_epoch"] = _epoch
                return checkpoint

            def fake_model(_base, _checkpoint, _device):
                reloaded = MockPointer()
                reloaded.load_state_dict(checkpoint_holder["state"])
                return object(), SimpleNamespace(head=reloaded), None

            meta = SimpleNamespace(extra={"kev2048_experiment": {"identity": resolved["identity"],
                                                                    "best_epoch": 0}})
            with patch.object(round7_fit, "ARM_SIZES", (4,)), \
                 patch.object(round7_fit, "DEV_ROWS", 6), \
                 patch.object(round7_fit.experiment, "save_best_checkpoint", side_effect=fake_save), \
                 patch("kev.checkpoint.read_meta", return_value=meta), \
                 patch("kev2048_release.native.local_model", side_effect=fake_model), \
                 patch("kev2048_release.native.parity", return_value={"rows": 6,
                                                                        "max_abs_probability_error": 0.0}):
                report = round7_fit.fit_arm(root / "scale-4", config, resolved, prepared,
                                            train, dev, None, None)
            self.assertEqual(report["arm"], "scale-4")
            self.assertEqual(report["hyperparameters"]["max_epochs"], 30)
            self.assertEqual(report["hyperparameters"]["patience"], 3)
            self.assertEqual(report["hyperparameters"]["improvement_threshold"], .005)
            self.assertEqual(report["total_update_steps"], report["completed_epochs"] * 1)
            self.assertEqual(set(report["dev_buckets"]), {"64", "128"})
            self.assertEqual(report["reload_official_native"]["rows"], 6)
            self.assertTrue((root / "scale-4" / "result.json").is_file())
            with patch.object(round7_fit, "ARM_SIZES", (4,)), patch.object(round7_fit, "DEV_ROWS", 6):
                resumed = round7_fit.fit_arm(root / "scale-4", config, resolved, prepared,
                                             train, dev, None, None)
            self.assertEqual(resumed["best_epoch"], report["best_epoch"])

    def test_budget_stop_is_project_exception_and_state_is_recoverable(self):
        train, train_features = rows_and_features(4)
        dev, dev_features = rows_and_features(6, prefix="dev")
        initial = MockPointer()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "feature-manifest.json"
            manifest.write_text("{}", encoding="utf-8")
            prepared = dict(train_features=train_features, dev_features=dev_features,
                            head=copy.deepcopy(initial), checkpoint_meta=SimpleNamespace(),
                            feature_manifest=str(manifest))
            config = {"checkpoint": str(root / "official"), "base": str(root / "base"),
                      "device": "cpu"}
            resolved = {"identity": "run7-budget"}
            with patch.object(round7_fit, "ARM_SIZES", (4,)), \
                 patch.object(round7_fit, "DEV_ROWS", 6), \
                 patch.object(round7_fit.experiment, "save_best_checkpoint", side_effect=AssertionError("not reached")):
                with self.assertRaises(round7_fit.Round7BudgetStop) as context:
                    round7_fit.fit_arm(root / "scale-4", config, resolved, prepared,
                                       train, dev, None, time_deadline())
            self.assertIsInstance(context.exception, ExperimentBudgetStop)
            self.assertEqual(context.exception.state["next_epoch"], 1)


def time_deadline():
    import time
    return time.time() - 1


if __name__ == "__main__":
    unittest.main()
