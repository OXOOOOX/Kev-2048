import copy
import unittest

import torch

from kev2048_release import round23_scope as scope


class AdapterBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base = torch.nn.Linear(2, 2, bias=False)
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2, bias=False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2, bias=False)})


def tiny_model():
    model = torch.nn.Module()
    model.lm = torch.nn.Module()
    model.lm.layers = torch.nn.ModuleList([AdapterBlock() for _ in range(24)])
    model.head = torch.nn.Linear(2, 2)
    return model


def metric(epoch, cost, severe, early_cost=None, early_severe=None):
    return dict(epoch=epoch, panel={
        "all": dict(rows=256, mean_cost=cost, strict_errors=severe),
        "64": dict(rows=128, mean_cost=cost if early_cost is None else early_cost,
                   strict_errors=severe if early_severe is None else early_severe)})


class ScopeTest(unittest.TestCase):
    def test_only_last_four_adapters_and_head_change_with_weight_decay(self):
        model = tiny_model()
        config = dict(head_lr=2e-5, adapter_lr=2e-6, weight_decay=.02)
        opt, heads, adapters, meta = scope.optimizer(model, config)
        initial = {n: p.detach().clone() for n, p in model.named_parameters()}
        sum(p.square().sum() for p in model.parameters()).backward()
        scope.audit_gradients(model)
        opt.step()
        for n, p in model.named_parameters():
            expected = n.startswith("head.") or (".lora_" in n and scope.layer(n) >= 20)
            self.assertEqual(p.requires_grad, expected)
            self.assertEqual(not torch.equal(p, initial[n]), expected)
        self.assertEqual(meta["frozen_adapter_tensors"], 40)
        self.assertEqual(meta["adapter_tensors"], 8)
        self.assertEqual(len(heads), 2)
        self.assertEqual(len(adapters), 8)
        saved = copy.deepcopy(opt.state_dict())
        wrong = copy.deepcopy(saved)
        wrong["param_groups"][1]["param_names"][0] = "lm.layers.0.lora_A.default.weight"
        with self.assertRaisesRegex(ValueError, "names or order"):
            scope.restore_optimizer(opt, wrong, config)
        scope.restore_optimizer(opt, saved, config)

    def test_gate_allows_improvement_or_stability_but_rejects_early_regression(self):
        baseline = metric(0, .28, 38, .32, 30)
        stable = [metric(e, .28 + e * .001, 38, .32, 30) for e in (1, 2, 3)]
        self.assertTrue(scope.continuation(stable, baseline)["extend_to_five"])
        improving = [metric(1, .30, 42, .33, 31), metric(2, .29, 40, .32, 30), metric(3, .28, 38, .32, 30)]
        self.assertTrue(scope.continuation(improving, baseline)["improved_cost"])
        self.assertTrue(scope.continuation(improving, baseline)["extend_to_five"])
        improving[2]["panel"]["64"]["strict_errors"] = 33
        self.assertFalse(scope.continuation(improving, baseline)["extend_to_five"])
        flat_bad = [metric(e, .31, 43, .35, 34) for e in (1, 2, 3)]
        self.assertTrue(scope.continuation(flat_bad, baseline)["stable"])
        self.assertFalse(scope.continuation(flat_bad, baseline)["extend_to_five"])
        with self.assertRaisesRegex(ValueError, "exactly"):
            scope.continuation(stable[:2], baseline)

    def test_adapter_export_retains_early_layers_and_detects_changes(self):
        initial = {f"base.layers.{i}.q_proj.lora_A.weight": torch.ones(2) for i in range(24)}
        final = {k: v.clone() for k, v in initial.items()}
        for n in final:
            if scope.layer(n) >= 20:
                final[n] += 1
        result = scope.adapter_changes(initial, final)
        self.assertEqual(result["changed_adapter_layers"], [20, 21, 22, 23])
        final["base.layers.0.q_proj.lora_A.weight"] += 1
        with self.assertRaisesRegex(ValueError, "last four"):
            scope.adapter_changes(initial, final)


if __name__ == "__main__":
    unittest.main()
