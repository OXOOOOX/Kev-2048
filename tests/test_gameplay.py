import copy
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kev2048_release import gameplay
from kev2048_release.game import Game, legal


class GameplayRunnerTest(unittest.TestCase):
    def test_development_seed_guard_excludes_all_other_pools(self):
        plan = dict(cap=5000, target_tile=2048, seeds=dict(gameplay_dev=list(range(100)),
                    final_test=list(range(100, 600)), teacher_calibration=list(range(600, 700))))
        self.assertEqual(gameplay.development_seeds(plan), list(range(100)))
        bad = copy.deepcopy(plan)
        bad["seeds"]["final_test"][0] = 0
        with self.assertRaises(ValueError):
            gameplay.development_seeds(bad)
        bad = copy.deepcopy(plan)
        bad["seeds"]["gameplay_dev"][-1] = 0
        with self.assertRaises(ValueError):
            gameplay.development_seeds(bad)

    def test_batch_gate_rejects_argmax_and_tolerance_failures(self):
        rows = [dict(valid_moves=["up", "left"])]
        self.assertTrue(gameplay.batch_gate([[.6, .4]], [[.6, .4]], rows)["passed"])
        self.assertFalse(gameplay.batch_gate([[.6, .4]], [[.60002, .39998]], rows)["passed"])
        self.assertFalse(gameplay.batch_gate([[.500001, .499999]], [[.499999, .500001]], rows)["passed"])
        with self.assertRaises(ValueError):
            gameplay.batch_gate([[.6, .4]], [[float("nan"), .4]], rows)

    def test_config_and_deadline_validation(self):
        path = Path(__file__).resolve().parents[1] / "configs/gameplay-head-2000.json"
        self.assertEqual(gameplay.load_config(path)["requested_batch_size"], 8)
        config = json.loads(path.read_text())
        config["feature_lru_size"] = 1
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "bad.json"
            target.write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                gameplay.load_config(target)
        with self.assertRaises(gameplay.BudgetStop):
            gameplay.check_deadline(time.time()-1)

    def test_completed_report_must_match_replayed_data_and_complete_hash_map(self):
        from kev2048_release.gameplay_metrics import summarize
        from kev2048_release.data import digest
        results = {arm: [dict(seed=s, score=100, max_tile=256, turn=20, stop="terminal") for s in range(100)]
                   for arm in ("official", "candidate-a", "candidate-b")}
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            hashes = {}
            for arm, rows in results.items():
                for row in rows:
                    path = out / arm / str(row["seed"]) / "result.json"
                    path.parent.mkdir(parents=True)
                    path.write_text(json.dumps(row))
                    hashes[str(path.relative_to(out))] = digest(path)
            protocol = dict(identity="run")
            old = dict(identity="run", results=results, inference=protocol, episode_result_sha256=hashes,
                       summary=summarize(results), total_completed_games=300, final_test_seeds_used=0)
            gameplay.validate_completed(out, dict(identity="run"), protocol, results, old)
            with self.assertRaises(ValueError):
                gameplay.validate_completed(out, dict(identity="run"), protocol, results,
                                            dict(old, episode_result_sha256={}))
            with self.assertRaises(ValueError):
                gameplay.validate_completed(out, dict(identity="run"), protocol, results, dict(old, summary={}))

    @unittest.skipUnless(find_spec("torch") and find_spec("kev"), "native dependencies required")
    def test_feature_reuse_keeps_policy_heads_independent(self):
        import torch
        class Head(torch.nn.Module):
            def __init__(self, sign):
                super().__init__()
                self.sign = sign
            def forward(self, q, k):
                return k[:, 0] * self.sign
        def encode(tok, model, rows):
            return [(torch.ones(4), torch.arange(len(row["valid_moves"]), dtype=torch.float32)[:, None].expand(-1, 4).clone()) for row in rows]
        engine = gameplay.PolicyEngine(None, None, {"a": Head(1), "b": Head(-1)}, 1, 8, time.time()+60)
        episodes = [(arm, SimpleNamespace(game=Game.seeded(11))) for arm in ("a", "b")]
        with patch.object(gameplay, "official_features", side_effect=encode) as encoding, \
             patch.object(torch.cuda, "synchronize", return_value=None):
            first = engine.predict(episodes)
            second = engine.predict(episodes)
        self.assertEqual(encoding.call_count, 1)
        self.assertEqual(engine.encoded, 1)
        self.assertNotEqual(first[0][0], first[1][0])
        self.assertEqual([x[0] for x in first], [x[0] for x in second])
        self.assertTrue(all(x[3] for x in second))
        self.assertTrue(all(x[0] in legal(ep.game.state) for x, (_, ep) in zip(first, episodes)))


if __name__ == "__main__":
    unittest.main()
