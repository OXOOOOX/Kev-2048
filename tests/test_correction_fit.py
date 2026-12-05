from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kev2048_release import correction_fit, experiment
from kev2048_release.data import digest


def board(episode, ply, policy="official"):
    return dict(episode_id=episode, ply=ply, split="train", source_policy=policy,
                valid_moves=["up", "left"], best_actions=["up"])


class CorrectionFitTest(unittest.TestCase):
    def test_mixed_mapping_preserves_order_and_only_trusts_exact_master_rows(self):
        master = [board("old", i) for i in range(3)]
        fresh = board("new", 7, "current-kev")
        self.assertEqual(correction_fit.mixed_indices(master, [master[2], fresh, master[0]]), [2, None, 0])
        for rows in ([fresh, fresh], [dict(master[0], best_actions=["left"])],
                     [dict(fresh, source_policy="official")], [dict(fresh, split="dev")]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                correction_fit.mixed_indices(master, rows)

    @unittest.skipUnless(find_spec("torch") and find_spec("kev"), "optional native dependencies required")
    def test_fresh_cache_encodes_only_on_first_use_and_rechecks_native(self):
        import torch
        from kev2048_release import native

        rows = [board("new", i, "current-kev") for i in range(11)]
        pairs = [(torch.full((4,), float(i)), torch.full((2, 4), float(i + 1))) for i in range(len(rows))]
        head = torch.nn.Linear(4, 4).requires_grad_(False)
        head.temperature = 1.
        model = SimpleNamespace(head=head, parameters=head.parameters,
                                lm=SimpleNamespace(config=SimpleNamespace(hidden_size=4)))
        events = SimpleNamespace(emit=lambda *args, **kwargs: None)
        with TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "head.pt").write_bytes(b"official head")
            config = dict(base=folder, checkpoint=folder, device="cpu")
            inputs = dict(initial_head_sha256=digest(out / "head.pt"))
            with patch.object(native, "local_model", return_value=(None, model, None)), \
                 patch.object(experiment, "official_features",
                              side_effect=lambda tok, loaded, batch: [pairs[row["ply"]] for row in batch]) as encode, \
                 patch.object(native, "parity", return_value={"rows": len(rows), "max_abs_probability_error": 0}) as parity:
                args = (out, config, inputs, head, rows, "sealed-master", events, time.time() + 30)
                cold, cold_report = correction_fit._new_features(*args)
                warm, warm_report = correction_fit._new_features(*args)
                self.assertEqual(encode.call_count, 2)  # Eight rows, then three, with no warm re-encoding.
                self.assertEqual(parity.call_count, 2)
                self.assertEqual((cold_report["status"], warm_report["status"]), ("miss", "hit"))
                self.assertEqual(cold_report["file_sha256"], warm_report["file_sha256"])
                self.assertTrue(all(torch.equal(a, b) for pair, cached in zip(cold, warm, strict=True)
                                    for a, b in zip(pair, cached, strict=True)))
                with self.assertRaises(ValueError):
                    correction_fit._new_features(out, config, inputs, head, rows[::-1], "sealed-master",
                                                 events, time.time() + 30)


if __name__ == "__main__":
    unittest.main()
