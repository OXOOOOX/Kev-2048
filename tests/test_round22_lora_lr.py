import copy
import json
from pathlib import Path
import unittest

import torch

from kev2048_release import round22_lora_lr as low, round21_lora_fit as fit


class LowLearningRateTest(unittest.TestCase):
    def test_head_control_recipe_and_sample_order_stay_matched(self):
        parent = json.loads((low.PARENT / "configuration.json").read_text())
        config = low.recipe(parent)
        changed = {k for k in config if config[k] != parent[k]}
        self.assertEqual(changed, {"epochs", "adapter_lr", "updates_per_arm", "rows_seen_per_arm", "schedule",
                                  "primary_comparison", "head_control"})
        self.assertAlmostEqual(config["adapter_lr"], parent["adapter_lr"] / 5, places=12)
        self.assertEqual(config["head_lr"], 2e-5)
        self.assertEqual(config["epochs"] * config["updates_per_epoch"], 750)
        for epoch in range(1, 4):
            self.assertEqual(fit.order(4000, config["seed"], epoch), fit.order(4000, parent["seed"], epoch))

    def test_resume_rejects_old_lr_instead_of_overwriting_the_new_recipe(self):
        head, adapter = torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.ones(3))
        config = dict(head_lr=2e-5, adapter_lr=2e-6, weight_decay=.02)
        opt = torch.optim.AdamW([dict(params=[head], lr=config["head_lr"]),
                                 dict(params=[adapter], lr=config["adapter_lr"])], weight_decay=.02)
        (head.sum() + adapter.sum()).backward()
        opt.step()
        saved = copy.deepcopy(opt.state_dict())
        wrong = copy.deepcopy(saved)
        wrong["param_groups"][1]["lr"] = 1e-5
        with self.assertRaisesRegex(ValueError, "another arm or learning rate"):
            low.restore_optimizer(opt, wrong, config)
        self.assertEqual(opt.param_groups[1]["lr"], 2e-6)
        low.restore_optimizer(opt, saved, config)
        self.assertEqual([int(s["step"]) for s in opt.state.values()], [1, 1])
        low.assert_optimizer(opt, config)


if __name__ == "__main__":
    unittest.main()
