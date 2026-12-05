import copy
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

try:
    import torch
    from torch import nn
except ModuleNotFoundError as error:
    raise unittest.SkipTest("LoRA tests require torch") from error

from kev2048_release import improve_lora
from kev2048_release.data import digest
from kev2048_release.improve_fit import Recipe


def timing_sample():
    return dict(optimizer=dict(seconds=256.0, steps=32), control_timing=dict(seconds=8.0, steps=4),
                dev_seconds=25.6, dev_rows=128, wall_seconds=330.0, reference_rows=512,
                reference_seconds=102.4)


class LoRAPlanTest(unittest.TestCase):
    def test_matched_forecast_reserves_both_arms_and_validation(self):
        pilot = timing_sample()
        computed = improve_lora._forecast(pilot, 2000, 2000, 1e5)
        one, two = (computed["estimated_seconds"][str(i)] for i in (1, 2))
        self.assertAlmostEqual(one, 1.25 * (3488 * 0.2 + 125 * (8 + 2) + 2 * (400 + 40.4)))
        self.assertEqual(improve_lora._forecast(pilot, 2000, 2000, one - 1)["epochs"], 0)
        self.assertEqual(improve_lora._forecast(pilot, 2000, 2000, two - 1)["epochs"], 1)
        self.assertEqual(improve_lora._forecast(pilot, 2000, 2000, two)["epochs"], 2)

    def test_soft_planning_deadline_limits_forecast_but_not_the_pilot(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            initial = base / "warm-start"
            initial.mkdir()
            for name in improve_lora.PATHS:
                (initial / name).write_bytes(name.encode("ascii"))
            out = base / "branch"
            hard = time.time() + 36000
            soft = time.time() + 900
            pinned = {"adapter_model.safetensors": digest(initial / "adapter_model.safetensors")}
            sample = [{}] * 2000

            def fake_pilot(*args):
                self.assertEqual(args[-1], hard)
                path = out / "pilot"
                path.mkdir()
                (path / "result.json").write_text("{}", encoding="utf-8")
                return timing_sample()

            with patch.object(improve_lora, "ORIGINAL_DIGESTS", pinned), \
                 patch.object(improve_lora.torch.cuda, "is_available", return_value=True), \
                 patch.object(improve_lora.torch.cuda, "is_bf16_supported", return_value=True), \
                 patch.object(improve_lora, "_free_cuda"), \
                 patch.object(improve_lora, "_pilot", side_effect=fake_pilot), \
                 patch.object(improve_lora, "_baseline") as baseline:
                result = improve_lora.run(base, initial, out, sample, sample, Recipe(), "test-parent", Mock(),
                                          hard, planning_deadline=soft)
            self.assertEqual(result["status"], "skipped")
            self.assertEqual(result["trials"], [])
            baseline.assert_not_called()

    def test_peft_checkpoint_round_trip_with_only_declared_weights_trainable(self):
        try:
            from kev.checkpoint import Meta
            from peft import LoraConfig, PeftModel, get_peft_model
            from transformers import BertConfig, BertModel
        except ModuleNotFoundError:
            self.skipTest("Adapter checkpoint test requires native Kev and PEFT")

        class TinyDecoder(nn.Module):
            def __init__(self, lm):
                super().__init__()
                self.lm = lm
                self.head = nn.Linear(16, 2)

            def forward(self, ids):
                return self.head(self.lm(input_ids=ids).last_hidden_state[:, 0])

        torch.manual_seed(54)
        backbone = BertModel(BertConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1,
                                        num_attention_heads=2, intermediate_size=32))
        adapter = LoraConfig(task_type="FEATURE_EXTRACTION", r=2, lora_alpha=4, lora_dropout=0.05,
                             target_modules=["query", "value"])
        ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            initial = folder / "initial"
            seed = TinyDecoder(get_peft_model(copy.deepcopy(backbone), adapter))
            seed.lm.save_pretrained(initial)
            for name in ("tokenizer_config.json", "tokenizer.json", "head.pt"):
                (initial / name).write_bytes(name.encode("ascii"))
            for arm in improve_lora.ARMS:
                with self.subTest(arm=arm):
                    train_adapter = arm == "lora"
                    model = TinyDecoder(PeftModel.from_pretrained(copy.deepcopy(backbone), initial))
                    model.head.load_state_dict(seed.head.state_dict())
                    model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                    self.assertTrue(model.lm.is_gradient_checkpointing)
                    start_adapter = improve_lora._adapter_state(model)
                    start_head = improve_lora._head_state(model)
                    optimizer, head, trainable_adapter = improve_lora._optimizer(model, train_adapter)
                    frozen = improve_lora._base_digest(model)
                    model.train()
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        logits = model(ids)
                    logits.float().square().mean().backward()
                    self.assertGreater(improve_lora._group_norm(head), 0)
                    self.assertEqual(bool(improve_lora._group_norm(trainable_adapter)), train_adapter)
                    optimizer.step()
                    learned = improve_lora._adapter_state(model)
                    self.assertEqual(improve_lora._base_digest(model), frozen)
                    self.assertFalse(improve_lora._same_state(start_head, improve_lora._head_state(model)))
                    self.assertEqual(improve_lora._same_state(start_adapter, learned), not train_adapter)

                    saved = folder / arm
                    improve_lora._checkpoint(saved, model, Meta(base="tiny-bert"), initial, learned,
                                              "test-identity", arm, 1)
                    if not train_adapter:
                        for name in improve_lora.FILES:
                            self.assertEqual(digest(initial / name), digest(saved / name))
                    model.eval().requires_grad_(False)
                    model.lm = model.lm.merge_and_unload()
                    loaded = TinyDecoder(PeftModel.from_pretrained(copy.deepcopy(backbone), saved).merge_and_unload())
                    loaded.head.load_state_dict(torch.load(saved / "head.pt", weights_only=True)["head"])
                    loaded.eval()
                    with torch.no_grad():
                        torch.testing.assert_close(model(ids), loaded(ids), rtol=0.0, atol=0.0)
