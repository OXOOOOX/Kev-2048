import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import torch
    from torch import nn
except ModuleNotFoundError as error:  # keep no-ML test discovery usable
    raise unittest.SkipTest("round6-fit tests require torch") from error

from kev2048_release import improve_fit
from kev2048_release.experiment import ExperimentBudgetStop
from kev2048_release.round6_fit import (Round6BudgetStop, Round6Error, fit, load_epoch)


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


def make_data(n=8):
    generator = torch.Generator().manual_seed(901)
    rows, reverse, normal, reversed_features, dev, dev_features = [], [], [], [], [], []
    for index in range(n):
        count = 2 + index % 3
        moves = ["up", "down", "left", "right"][:count]
        query = torch.randn(4, generator=generator)
        options = torch.randn(count, 4, generator=generator)
        values = {move: float(count - offset) for offset, move in enumerate(moves)}
        row = dict(episode_id=f"e{index}", ply=index, valid_moves=moves,
                   best_actions=moves[:1], action=moves[0], action_values=values,
                   stage=("early", "middle", "late")[index % 3], crowded=False,
                   source_policy="teacher")
        permutation = list(reversed(range(count)))
        reverse_row = dict(row, valid_moves=[moves[i] for i in permutation],
                           best_actions=list(row["best_actions"]))
        rows.append(row); reverse.append(reverse_row)
        normal.append((query, options))
        reversed_features.append((query, options[permutation]))
    dev = [dict(row, episode_id=f"d{index}") for index, row in enumerate(rows[:4])]
    dev_features = normal[:4]
    return rows, reverse, normal, reversed_features, dev, dev_features


def groups_for(rows):
    if len(rows) % 2:
        raise AssertionError("the matched-view fixture needs balanced groups")
    return [index % 2 for index in range(len(rows))]


class Round6FitTest(unittest.TestCase):
    def test_fixed_epochs_persistence_resume_and_alignment(self):
        rows, reverse, normal, reversed_features, dev, dev_features = make_data()
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "round"
            head = MockPointer()
            groups = groups_for(rows)
            summary = fit(head, rows, reverse, normal, reversed_features, groups,
                          dev, dev_features, folder, "round6-test")
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["completed_epoch"], 22)
            self.assertEqual(summary["retained_epochs"], [6, 10, 14, 18, 22])
            history = json.loads((folder / "history.json").read_text())
            self.assertEqual(len(history), 22)
            self.assertTrue(all(entry["view"] == "mixed" for entry in history))
            self.assertTrue(all(entry["normal_rows"] == entry["reverse_rows"] == len(rows) // 2
                                for entry in history))
            self.assertEqual(sum(entry["normal_rows"] for entry in history), 11 * len(rows))
            self.assertEqual(sum(entry["reverse_rows"] for entry in history), 11 * len(rows))
            for index in range(len(rows)):
                assignments = [entry["view_assignment"][index] for entry in history]
                self.assertEqual(assignments.count(0), 11)
                self.assertEqual(assignments.count(1), 11)
                self.assertEqual(assignments[0], groups[index])
            self.assertTrue(all("R" in entry["dev"] and entry["dev"]["slices"] for entry in history))
            expected_screen = improve_fit.screen_metrics(dev, improve_fit.predict(head, dev, dev_features))
            self.assertAlmostEqual(history[-1]["dev"]["R"], expected_screen["R"], places=7)
            latest = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
            self.assertEqual(latest["completed_epoch"], 22)
            self.assertEqual(latest["history"], history)
            self.assertEqual(latest["identity"], "round6-test")
            for epoch in (6, 10, 14, 18, 22):
                retained = torch.load(folder / "epochs" / f"epoch-{epoch:02d}.pt",
                                      map_location="cpu", weights_only=True)
                self.assertEqual(retained["completed_epoch"], epoch)
                self.assertEqual(retained["history"], history[:epoch])
            epoch_state = load_epoch(folder, "round6-test", 10)
            self.assertEqual(set(epoch_state), set(head.state_dict()))
            resumed_head = MockPointer()
            resumed = fit(resumed_head, rows, reverse, normal, reversed_features, groups,
                          dev, dev_features, folder, "round6-test")
            self.assertEqual(resumed["completed_epoch"], 22)
            self.assertEqual(resumed["history_path"], summary["history_path"])
            for key, value in head.state_dict().items():
                self.assertTrue(torch.equal(value, resumed_head.state_dict()[key]), key)

    def test_reverse_action_order_is_aligned(self):
        rows, reverse, normal, reversed_features, dev, dev_features = make_data(6)
        groups = groups_for(rows)
        with tempfile.TemporaryDirectory() as temporary:
            first = MockPointer(); second = MockPointer()
            second.load_state_dict(copy.deepcopy(first.state_dict()))
            first_summary = fit(first, rows, rows, normal, normal, groups, dev, dev_features,
                                Path(temporary) / "a", "same")
            second_summary = fit(second, rows, reverse, normal, reversed_features, groups, dev, dev_features,
                                 Path(temporary) / "b", "same")
            self.assertEqual(first_summary["completed_epoch"], second_summary["completed_epoch"])
            for key, value in first.state_dict().items():
                self.assertTrue(torch.allclose(value, second.state_dict()[key], atol=1e-3, rtol=1e-3), key)

    def test_budget_recovery_and_identity_validation(self):
        rows, reverse, normal, reversed_features, dev, dev_features = make_data(6)
        groups = groups_for(rows)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "round"
            with self.assertRaises(Round6BudgetStop) as context:
                fit(MockPointer(), rows, reverse, normal, reversed_features, groups, dev, dev_features,
                    folder, "budget", deadline=0)
            self.assertIsInstance(context.exception, ExperimentBudgetStop)
            self.assertEqual(context.exception.state["completed_epoch"], 0)
            resumed = fit(MockPointer(), rows, reverse, normal, reversed_features, groups, dev, dev_features,
                          folder, "budget")
            self.assertEqual(resumed["completed_epoch"], 22)
            with self.assertRaises(Round6Error):
                load_epoch(folder, "other", 6)

    def test_mismatched_reverse_rows_rejected(self):
        rows, reverse, normal, reversed_features, dev, dev_features = make_data(4)
        groups = groups_for(rows)
        reverse[0] = dict(reverse[0], valid_moves=["up", "left"])
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(Round6Error):
                fit(MockPointer(), rows, reverse, normal, reversed_features, groups, dev, dev_features,
                    Path(temporary) / "round", "bad")

    def test_partial_epoch_rolls_back_before_resume(self):
        rows, reverse, normal, reversed_features, dev, dev_features = make_data(6)
        groups = groups_for(rows)
        initial = MockPointer()
        expected = copy.deepcopy(initial.state_dict())
        class Clock:
            def __init__(self):
                self.calls = 0

            def __call__(self):
                self.calls += 1
                # Four reference checks, the epoch check, then the first
                # batch check pass; the post-batch boundary expires.
                return 0.0 if self.calls < 7 else 1.0

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "round"
            clock = Clock()
            with patch("kev2048_release.round6_fit.time.time", new=clock):
                with self.assertRaises(Round6BudgetStop) as context:
                    fit(initial, rows, reverse, normal, reversed_features, groups,
                        dev, dev_features, folder, "partial", deadline=.5)
            self.assertEqual(clock.calls, 7)
            self.assertEqual(context.exception.state["completed_epoch"], 0)
            for key, value in expected.items():
                self.assertTrue(torch.equal(value, initial.state_dict()[key]), key)
            resumed_head = MockPointer()
            resumed = fit(resumed_head, rows, reverse, normal, reversed_features, groups,
                          dev, dev_features, folder, "partial")
            self.assertEqual(resumed["completed_epoch"], 22)
            continuous_head = MockPointer()
            continuous_head.load_state_dict(expected)
            fit(continuous_head, rows, reverse, normal, reversed_features, groups,
                dev, dev_features, Path(temporary) / "continuous", "continuous")
            for key, value in continuous_head.state_dict().items():
                self.assertTrue(torch.equal(value, resumed_head.state_dict()[key]), key)


if __name__ == "__main__":
    unittest.main()
