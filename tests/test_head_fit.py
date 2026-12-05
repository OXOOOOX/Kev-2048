import copy
import time
import unittest
from unittest.mock import patch

try:
    import torch
    from torch import nn
except ModuleNotFoundError as error:  # keep the no-ML test discovery suite usable
    raise unittest.SkipTest("head-fit tests require torch") from error

from kev2048_release.head_fit import (BudgetStop, FitConfig, FitError, evaluate_head,
    fit_head, load_best_head)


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


def rows_and_features(n=12, d=4):
    g = torch.Generator().manual_seed(91)
    rows, features = [], []
    for i in range(n):
        k = 2 + (i % 2)
        q = torch.randn(d, generator=g)
        opts = torch.randn(k, d, generator=g)
        moves = ["up", "left", "right"][:k]
        best = moves[:1] if i % 3 else moves[:2]
        rows.append(dict(valid_moves=moves, best_actions=best, action=moves[0],
                         action_values={move: float(k - j) for j, move in enumerate(moves)},
                         stage="early" if i % 2 else "middle", crowded=bool(i % 4 == 0),
                         source_policy="teacher" if i % 2 else "official"))
        features.append((q, opts))
    return rows, features


class HeadFitTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)

    def test_evaluation_uses_official_single_head_arithmetic(self):
        rows, features = rows_and_features(4)
        head = MockPointer()
        with patch.object(head, "many", side_effect=AssertionError("evaluation must use forward")):
            metrics, predictions = evaluate_head(head, rows, features)
        self.assertEqual(metrics["n"], 4)
        self.assertEqual(len(predictions), 4)

    def test_input_validation_and_evaluate_predictions(self):
        rows, features = rows_and_features(4)
        head = MockPointer()
        metrics, predictions = evaluate_head(head, rows, features)
        self.assertEqual(metrics["n"], 4)
        self.assertEqual(len(predictions), 4)
        self.assertIn("slices", metrics)
        with self.assertRaises(FitError):
            evaluate_head(head, rows, features[:-1])
        bad = copy.deepcopy(rows)
        bad[0]["best_actions"] = ["down"]
        with self.assertRaises(FitError):
            fit_head(head, bad, features, rows, features, FitConfig(max_epochs=1))

    def test_pointer_batch_matches_forward_and_gradients(self):
        rows, features = rows_and_features(6)
        head_a, head_b = MockPointer(), MockPointer()
        head_b.load_state_dict(copy.deepcopy(head_a.state_dict()))
        from kev2048_release.head_fit import _predict_batch
        a = _predict_batch(head_a, features)
        b = [head_b(q, k) for q, k in features]
        self.assertTrue(all(torch.allclose(x, y, atol=1e-6, rtol=1e-6) for x, y in zip(a, b)))
        la = sum(x.square().sum() for x in a); lb = sum(x.square().sum() for x in b)
        la.backward(); lb.backward()
        for pa, pb in zip(head_a.parameters(), head_b.parameters()):
            self.assertTrue(torch.allclose(pa.grad, pb.grad, atol=1e-6, rtol=1e-6))

    def test_real_pointer_head_many_matches_forward_and_gradients(self):
        try:
            from kev.model import PointerHead
        except ModuleNotFoundError as error:
            self.skipTest(f"real PointerHead test requires kev: {error}")
        rows, features = rows_and_features(5)
        head_a, head_b = PointerHead(4, 3), PointerHead(4, 3)
        head_b.load_state_dict(copy.deepcopy(head_a.state_dict()))
        from kev2048_release.head_fit import _predict_batch
        a = _predict_batch(head_a, features)
        b = [head_b(q, k) for q, k in features]
        self.assertTrue(all(torch.allclose(x, y, atol=1e-6, rtol=1e-6) for x, y in zip(a, b)))
        sum(x.square().sum() for x in a).backward(); sum(x.square().sum() for x in b).backward()
        for pa, pb in zip(head_a.parameters(), head_b.parameters()):
            self.assertTrue(torch.allclose(pa.grad, pb.grad, atol=1e-6, rtol=1e-6))

    def test_early_stop_anchor_and_epoch_zero_best(self):
        rows, features = rows_and_features(8)
        for row in rows:
            row["best_actions"] = row["valid_moves"]
        head = MockPointer()
        # A uniform policy gives an exact zero-loss boundary; random logits
        # can turn FP32 round-off into spurious tiny relative improvements.
        with torch.no_grad():
            for parameter in head.parameters():
                parameter.zero_()
        state, report = fit_head(head, rows, features, rows, features,
                                 FitConfig(max_epochs=20, weight_decay=0.0, lr=1e-3))
        self.assertEqual(state["history"][0]["epoch"], 0)
        self.assertIsNotNone(state["history"][0]["train"])
        self.assertEqual(state["stopped"], "early_stop")
        self.assertLessEqual(state["next_epoch"], 6)
        self.assertEqual(state["best_dev_teacher_loss"], 0.0)
        restored = MockPointer()
        load_best_head(restored, state)
        metrics, _ = evaluate_head(restored, rows, features)
        self.assertEqual(metrics["teacher_loss"], 0.0)
        resumed, _ = fit_head(MockPointer(), rows, features, rows, features, state=state)
        self.assertEqual(resumed["next_epoch"], state["next_epoch"])
        self.assertEqual(resumed["history"], state["history"])

    def test_config_mismatch_and_max_epoch_stop(self):
        rows, features = rows_and_features(8)
        cfg = FitConfig(max_epochs=1, weight_decay=0.0)
        state, _ = fit_head(MockPointer(), rows, features, rows, features, cfg)
        self.assertEqual(state["stopped"], "reached_max_epochs")
        with self.assertRaises(FitError):
            fit_head(MockPointer(), rows, features, rows, features,
                     FitConfig(max_epochs=2, weight_decay=0.0), state=state)

    def test_resume_matches_continuous_training(self):
        rows, features = rows_and_features(16)
        cfg = FitConfig(max_epochs=4, batch_size=4, weight_decay=0.0)
        torch.manual_seed(1234)
        continuous = MockPointer()
        full, _ = fit_head(continuous, rows, features, rows, features, cfg)
        torch.manual_seed(1234)
        split_head = MockPointer()
        captured = []
        fit_head(split_head, rows, features, rows, features, cfg,
                 on_epoch=lambda state: captured.append(copy.deepcopy(state)) if state["next_epoch"] == 3 else None)
        self.assertEqual(len(captured), 1)
        resumed, _ = fit_head(split_head, rows, features, rows, features, cfg, state=captured[0])
        for key, value in full["head_state"].items():
            self.assertTrue(torch.equal(value, resumed["head_state"][key]), key)
        self.assertEqual(full["history"], resumed["history"])

    def test_budget_stop_rolls_back_incomplete_epoch(self):
        rows, features = rows_and_features(20)
        head = MockPointer()
        before = copy.deepcopy(head.state_dict())
        with self.assertRaises(BudgetStop) as context:
            fit_head(head, rows, features, rows, features,
                     FitConfig(max_epochs=2), deadline=time.time() - 1)
        state = context.exception.state
        self.assertEqual(state["next_epoch"], 1)
        self.assertEqual(len(state["history"]), 1)
        for key, value in before.items():
            self.assertTrue(torch.equal(value, head.state_dict()[key]), key)

    def test_budget_stop_after_one_batch_rolls_back_epoch(self):
        rows, features = rows_and_features(20)
        head = MockPointer()
        before = copy.deepcopy(head.state_dict())
        # fit checks the clock once before the epoch, then once per batch. The
        # third value expires after the first optimizer step and before batch 2.
        with patch("kev2048_release.head_fit.time.time", side_effect=[0.0, 0.0, 2.0]):
            with self.assertRaises(BudgetStop) as context:
                fit_head(head, rows, features, rows, features,
                         FitConfig(max_epochs=2, batch_size=4), deadline=1.0)
        state = context.exception.state
        self.assertEqual(state["next_epoch"], 1)
        self.assertEqual(len(state["history"]), 1)
        for key, value in before.items():
            self.assertTrue(torch.equal(value, head.state_dict()[key]), key)


if __name__ == "__main__":
    unittest.main()
