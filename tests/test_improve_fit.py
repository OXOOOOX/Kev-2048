import copy
import math
import unittest
from unittest.mock import patch

try:
    import torch
    from torch import nn
except ModuleNotFoundError as error:
    raise unittest.SkipTest("pointer fit tests require torch") from error

from kev2048_release.head_fit import BudgetStop, FitConfig, FitError
from kev2048_release.improve_fit import (Recipe, SCREEN_WEIGHTS, _losses, _Targets,
    action_costs, fit, predict, screen_metrics, stage_row_weights)


def row(stage, moves=("up", "left", "right"), values=(100, 99.5, 0), best=("up", "left")):
    return dict(stage=stage, valid_moves=list(moves), action_values=dict(zip(moves, values, strict=True)),
                best_actions=list(best), action=best[0])


class ToyPointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(-0.24))

    def forward(self, query, options):
        return self.weight * query[0] * options[:, 0]


def rows_and_features():
    rows = [row(stage, ("up", "left"), (2, 0), ("up",))
            for stage in ("early", "early", "middle", "late")]
    features = [(torch.tensor([1.0]), torch.tensor([[1.0], [0.0]]))] * len(rows)
    return rows, features


class ImproveFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_near_ties_and_flat_spans_cost_zero(self):
        self.assertEqual(action_costs(row("early")), [0.0, 0.0, 1.0])
        flat = row("early", values=(7, 7, 7), best=("up", "left", "right"))
        self.assertEqual(action_costs(flat), [0.0, 0.0, 0.0])
        partial = row("early", values=(10, 15, 20), best=("right",))
        self.assertEqual(action_costs(partial), [1.0, 0.5, 0.0])

    def test_stage_mass_and_screening_are_independent_of_stage_counts(self):
        rows = [row(stage) for stage in ("early", "early", "middle", "late")]
        weights = stage_row_weights(rows, SCREEN_WEIGHTS)
        self.assertEqual(weights, [1.0, 1.0, 1.4, 0.6])
        scores = screen_metrics(rows, [
            dict(predicted="right", probabilities=[0.15, 0.15, 0.70]),
            dict(predicted="left", probabilities=[0.15, 0.80, 0.05]),
            dict(predicted="left", probabilities=[0.15, 0.80, 0.05]),
            dict(predicted="right", probabilities=[0.15, 0.15, 0.70]),
        ])
        self.assertAlmostEqual(scores["R"], 0.5 * 0.5 + 0.15)
        self.assertEqual(scores["stages"]["early"]["best_rate"], 0.5)
        self.assertEqual(scores["stages"]["middle"]["best_rate"], 1.0)
        self.assertAlmostEqual(scores["weighted_teacher_loss"], -.4 * math.log(.3) - .6 * math.log(.95))
        with self.assertRaisesRegex(FitError, "all three"):
            stage_row_weights(rows[:-1], SCREEN_WEIGHTS)

    def test_padded_imitation_cost_and_kl_match_legal_action_formula(self):
        rows = [row("early"), row("middle", ("up", "down"), (5, 5), ("up", "down"))]
        targets = _Targets.from_rows(rows, Recipe(), torch.device("cpu"))
        probabilities = torch.tensor([[0.2, 0.5, 0.3], [0.6, 0.4, 1.0]])
        logits = probabilities.log().requires_grad_()
        reference = torch.tensor([[0.30, 0.60, 0.10], [0.20, 0.80, 0.0]])
        teacher, objective, total = _losses(logits, targets, reference, 0.15, 0.5)
        expected_teacher = -math.log(0.7)
        expected_kl = sum(q * math.log(q / p) for q, p in zip((0.3, 0.6, 0.1), (.2, .5, .3), strict=True))
        self.assertAlmostEqual(teacher[0].item(), expected_teacher, places=6)
        self.assertAlmostEqual(objective[0].item(), expected_teacher + 0.5 * .3, places=6)
        self.assertAlmostEqual(total[0].item(), expected_teacher + .15 + .15 * expected_kl, places=6)
        self.assertEqual(teacher[1].item(), 0.0)
        self.assertEqual(objective[1].item(), 0.0)
        total.sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[1, 2].item(), 0.0)

    def test_resume_preserves_optimizer_order_and_best_checkpoint(self):
        rows, features = rows_and_features()
        config = FitConfig(lr=.1, batch_size=2, max_epochs=4, patience=8)
        recipe = Recipe(SCREEN_WEIGHTS, .5)
        snapshots = []
        complete = fit(ToyPointer(), rows, features, rows, features, config, recipe,
                       on_epoch=lambda state: snapshots.append(state))
        resumed = fit(ToyPointer(), rows, features, rows, features, config, recipe, state=snapshots[1])
        self.assertEqual(complete["history"], resumed["history"])
        for key in ("head_state", "best_head_state"):
            self.assertTrue(torch.equal(complete[key]["weight"], resumed[key]["weight"]))
        self.assertEqual(complete["stopped"], "reached_max_epochs")
        with self.assertRaisesRegex(FitError, "objective"):
            fit(ToyPointer(), rows, features, rows, features, config, Recipe(), state=snapshots[1])

    def test_diagnostic_runs_past_patience_and_stops_at_hit_target(self):
        rows, features = rows_and_features()
        config = FitConfig(lr=.10, max_epochs=12, batch_size=4, kl_weight=0, weight_decay=0,
                           patience=1, improvement_threshold=.999)
        fitted = fit(ToyPointer(), rows, features, rows, features, config, Recipe(), target_train_hit=.95)
        self.assertEqual(fitted["stopped"], "target_train_hit")
        self.assertEqual(fitted["history"][0]["train"]["best_rate"], 0.0)
        self.assertEqual(fitted["history"][-1]["train"]["best_rate"], 1.0)
        self.assertGreater(fitted["history"][-1]["epoch"], config.patience)
        self.assertGreater(fitted["history"][-1]["max_grad_norm"], 0)

    def test_expiration_rolls_back_partial_update(self):
        rows, features = rows_and_features()
        head = ToyPointer()
        initial = copy.deepcopy(head.state_dict())
        with patch("kev2048_release.improve_fit.time.time", side_effect=[0.0, 2.0]):
            with self.assertRaises(BudgetStop) as error:
                fit(head, rows, features, rows, features, FitConfig(batch_size=2, max_epochs=3),
                    Recipe(), deadline=1.0)
        self.assertEqual(error.exception.state["next_epoch"], 1)
        self.assertEqual(error.exception.state["optimizer_state"]["state"], {})
        self.assertTrue(torch.equal(initial["weight"], head.state_dict()["weight"]))

    def test_prediction_uses_single_board_and_legal_probability_argmax(self):
        rows, features = rows_and_features()
        head = ToyPointer()
        with torch.no_grad():
            head.weight.zero_()
        with patch.object(head, "forward", wraps=head.forward) as forward:
            preds = predict(head, rows, features)
        self.assertEqual(forward.call_count, len(rows))
        self.assertTrue(all(pred["predicted"] == "up" and pred["probabilities"] == [.5, .5] for pred in preds))
        self.assertTrue(head.training)


if __name__ == "__main__":
    unittest.main()
