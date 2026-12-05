import importlib.util
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kev2048_release import experiment, round6_views as views


MOVES = ["up", "down", "left", "right"]


def row(stage, episode, ply):
    return dict(stage=stage, episode_id=f"game-{episode}", ply=ply, valid_moves=MOVES[:],
                action="left", best_actions=["up", "left"],
                action_values=dict(zip(MOVES, (6.99, 2.0, 7.0, 4.0))),
                board=[[2, 0, 0, 0]], probabilities=[.4, .1, .3, .2])


class Round6ViewsTests(unittest.TestCase):
    def test_reorders_option_values_ties_and_vector_probabilities(self):
        original = row("early", 0, 13)
        reverse, = views.reverse_rows([original])
        cycle, = views._ordered_rows([original], "cycle")
        self.assertEqual(reverse["valid_moves"], ["right", "left", "down", "up"])
        self.assertEqual(reverse["best_actions"], ["left", "up"])
        self.assertEqual(reverse["action"], "left")
        self.assertEqual(reverse["action_values"], original["action_values"])
        self.assertEqual(list(reverse["action_values"]), reverse["valid_moves"])
        self.assertEqual(reverse["probabilities"], [.2, .3, .1, .4])
        self.assertEqual(cycle["valid_moves"], ["down", "left", "right", "up"])
        self.assertEqual(cycle["probabilities"], [.1, .3, .2, .4])
        reverse["board"][0][0] = 4
        self.assertEqual(original, row("early", 0, 13))
        original["probabilities"] = dict(zip(MOVES, (.4, .1, .3, .2)))
        reverse, = views.reverse_rows([original])
        self.assertEqual(list(reverse["probabilities"].items()),
                         [("right", .2), ("left", .3), ("down", .1), ("up", .4)])

    def test_development_panel_prioritizes_distinct_episodes_before_filling_each_stage(self):
        dev = [row(stage, episode, ply) for stage, count in zip(views.STAGES, (2, 3, 5), strict=True)
               for episode in range(count) for ply in range(3)]
        three_moves = row("early", 99, 21)
        three_moves["valid_moves"].pop()
        dev.append(three_moves)
        with patch.object(views, "PROBES_PER_STAGE", 4):
            plan = views._probe_plan(dev)
            self.assertEqual(plan, views._probe_plan(dev))
        self.assertEqual(len(plan["indices"]), 12)
        self.assertEqual(plan["indices"], sorted(set(plan["indices"])))
        self.assertNotIn(len(dev) - 1, plan["indices"])
        self.assertEqual([item["distinct_episodes"] for item in plan["coverage"].values()], [2, 3, 4])
        self.assertEqual([item["stage_quota_fill"] for item in plan["coverage"].values()], [2, 1, 0])

    def test_half_groups_balance_odd_stages_and_are_repeatable(self):
        train = [dict(stage=stage) for stage, count in zip(views.STAGES, (601, 599, 800), strict=True)
                 for _ in range(count)]
        groups = views.half_groups(train)
        self.assertEqual(groups, views.half_groups(train))
        self.assertEqual(groups.count(0), 1000)
        self.assertEqual(groups.count(1), 1000)
        for stage in views.STAGES:
            self.assertLessEqual(abs(sum(1 - 2 * group for data, group in zip(train, groups, strict=True)
                                         if data["stage"] == stage)), 1)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
                         "optional FP32 cache dependencies required")
    def test_resumes_completed_shards_and_recovers_unpublished_damage(self):
        import torch

        canonical = [row("early", 0, i) for i in range(5)]
        reversed_rows = views.reverse_rows(canonical)
        events = SimpleNamespace(emit=lambda *args, **kwargs: None)
        model = SimpleNamespace(lm=SimpleNamespace(config=SimpleNamespace(hidden_size=3)))

        def encode(_tokenizer, _model, batch):
            return [(torch.tensor([float(item["ply"]), float(MOVES.index(item["valid_moves"][0])), 1.0]),
                     torch.tensor([[float(MOVES.index(move)), float(position), 2.0]
                                   for position, move in enumerate(item["valid_moves"])]))
                    for item in batch]

        with tempfile.TemporaryDirectory() as directory, patch.object(views, "CHUNK_ROWS", 2):
            folder = Path(directory)
            args = (folder, "reverse_train", reversed_rows, "frozen", None, model, "cpu", events, time.time() + 60)
            with patch.object(experiment, "official_features", side_effect=(encode(None, model, reversed_rows[:2]),
                              experiment.ExperimentBudgetStop("paused"))):
                with self.assertRaises(experiment.ExperimentBudgetStop):
                    views._fresh_features(*args, approved=None)
            paths = [Path(desc["path"]) for _, desc in views._new_chunks(folder, "reverse_train", reversed_rows, "frozen")]
            self.assertTrue(paths[0].is_file())
            self.assertFalse(paths[1].exists())
            paths[1].write_bytes(b"invalid unpublished cache")
            with patch.object(experiment, "official_features", side_effect=encode) as native:
                restored, report = views._fresh_features(*args, approved=None)
                self.assertEqual(native.call_count, 2)
            expected = encode(None, model, reversed_rows)
            for (q, k), (eq, ek) in zip(restored, expected, strict=True):
                self.assertTrue(torch.equal(q, eq) and torch.equal(k, ek))
            normal_q, normal_k = encode(None, model, canonical)[0]
            self.assertFalse(torch.equal(restored[0][0], normal_q))
            self.assertFalse(torch.equal(restored[0][1], normal_k.flip(0)))
            with patch.object(experiment, "official_features") as native:
                _, resumed = views._fresh_features(*args, approved=report)
                self.assertEqual(report, resumed)
                native.assert_not_called()
            paths[1].write_bytes(b"invalid published cache")
            with self.assertRaisesRegex(ValueError, "missing or changed"):
                views._fresh_features(*args, approved=report)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("kev"),
                         "optional native API required")
    def test_native_request_keeps_requested_option_order(self):
        from kev.api import option_text
        from kev2048_release import native

        model = SimpleNamespace(encode=lambda _tokenizer, record: record)
        original = row("early", 0, 0)
        for moved in (original, views.reverse_rows([original])[0], views._ordered_rows([original], "cycle")[0]):
            record = native.record(None, model, moved)
            self.assertEqual(record["questions"][0]["options"],
                             [option_text(move, "Slide " + move) for move in moved["valid_moves"]])


if __name__ == "__main__":
    unittest.main()
