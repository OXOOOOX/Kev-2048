import copy
import unittest
from unittest.mock import patch

import torch

from kev2048_release import round21_lora_fit as fit


class TeacherOnlyTrainingTest(unittest.TestCase):
    def test_ties_learn_total_best_probability_and_all_best_is_exact_zero(self):
        logits = torch.tensor([.7, -.3, 1.1], requires_grad=True)
        row = dict(valid_moves=["left", "up", "right"], best_actions=["left", "right"])
        expected = -torch.log(logits.softmax(-1)[[0, 2]].sum())
        torch.testing.assert_close(fit.teacher_loss(logits, row), expected)
        tied = dict(valid_moves=row["valid_moves"], best_actions=row["valid_moves"])
        zero = fit.teacher_loss(logits, tied)
        self.assertEqual(float(zero.detach()), 0.0)
        zero.backward()
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))

    def test_short_accumulation_group_preserves_per_board_weight(self):
        torch.manual_seed(41)
        source = torch.nn.Linear(3, 4)
        features = [(torch.randn(3), k) for k in [2, 4, 3, 2, 3, 4, 2]]
        rows = [dict(valid_moves=list(range(k)), best_actions=[i % k]) for i, (_, k) in enumerate(features)]
        states = []

        def forward(head, selected):
            return [head(q)[:k] for q, k in selected]

        for micro in (1, 2, 4, 8):
            model = torch.nn.Module()
            model.head = copy.deepcopy(source)
            opt = torch.optim.SGD(model.head.parameters(), lr=.01)
            with patch.object(fit, "cached_logits", side_effect=forward):
                stats = fit.update(model, opt, rows, [], list(range(7)), micro,
                                   list(model.head.parameters()), [], features)
            self.assertEqual(stats["rows"], 7)
            states.append(model.head.state_dict())
        for state in states[1:]:
            for key in state:
                torch.testing.assert_close(state[key], states[0][key], rtol=0, atol=1e-7)

    def test_both_arms_share_order_and_only_declared_parameters_are_trainable(self):
        model = torch.nn.Module()
        model.head = torch.nn.Linear(3, 2)
        model.lm = torch.nn.Module()
        model.lm.base = torch.nn.Linear(3, 3)
        model.lm.branch = torch.nn.Module()
        model.lm.branch.lora_A = torch.nn.Linear(3, 2, bias=False)
        model.lm.branch.lora_B = torch.nn.Linear(2, 3, bias=False)
        for enabled in (False, True):
            opt, head, adapter = fit.optimizer(model, enabled)
            self.assertTrue(all(p.requires_grad for p in head))
            self.assertTrue(all(not p.requires_grad for p in model.lm.base.parameters()))
            self.assertEqual(bool(adapter), enabled)
            self.assertEqual(len(opt.param_groups), 2 if enabled else 1)
        order = fit.order(4000, 96730100, 3)
        self.assertEqual(sorted(order), list(range(4000)))
        self.assertEqual(order, fit.order(4000, 96730100, 3))
        self.assertNotEqual(order, fit.order(4000, 96730100, 4))


if __name__ == "__main__":
    unittest.main()
