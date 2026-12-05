from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from kev.model import PointerHead

from kev2048_release import experiment, round18_fit as fit


def fixture():
    moves = ("up", "down", "left")
    rows = [
        dict(valid_moves=list(moves[:2]), best_actions=["down"], stage="early", action_values={"up": 0, "down": 5}),
        dict(valid_moves=list(moves), best_actions=["up", "down"], stage="early",
             action_values={"up": 5, "down": 5, "left": 0}),
        dict(valid_moves=list(moves[:2]), best_actions=["up", "down"], stage="early",
             action_values={"up": 5, "down": 5}),
    ]
    identity = torch.eye(3)
    features = [(identity[i], k) for i, k in enumerate(
        (identity[[0, 1]], identity, identity[[1, 2]]))]
    head = PointerHead(3, 3)
    with torch.no_grad():
        head.k.weight.copy_(identity)
        head.k.bias.zero_()
    groups = {"fit_hard": [0, 1], "fit_easy": [2], "all_training": [0, 1, 2]}
    return head, rows, features, groups


class Round18FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_vector_ce_and_gradient_match_actual_pointer(self):
        head, rows, features, _ = fixture()
        head.double()
        with torch.no_grad():
            head.q.weight[1].copy_(head.q.weight[0])
            head.q.bias[1].copy_(head.q.bias[0])
        features = fit._feature_view(features, "cpu", torch.float64)
        packed = fit.FullBatch(rows, features)(head)
        unpacked = []
        for row, features_i in zip(rows, features, strict=True):
            logits = head(*features_i)
            mask = [i for i, action in enumerate(row["valid_moves"]) if action in row["best_actions"]]
            unpacked.append(-torch.logsumexp(logits.log_softmax(-1)[mask], dim=-1))
        actual = torch.stack(unpacked).mean()
        torch.testing.assert_close(actual, packed, atol=1e-12, rtol=1e-12)
        for a, b in zip(torch.autograd.grad(actual, head.parameters()),
                        torch.autograd.grad(packed, head.parameters()), strict=True):
            torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)

    def test_certificate_uses_original_pointer_fp32_and_checks_both_ranks(self):
        head, rows, features, _ = fixture()
        source = head.state_dict()
        weights, proof = fit.certificate(source, rows, features)
        self.assertEqual(proof["status"], "solved")
        self.assertTrue(proof["k_bitwise_unchanged"])
        self.assertLess(proof["logit_difference_residual_max_abs"], 1e-12)
        self.assertTrue(torch.equal(weights["k.weight"], source["k.weight"]))
        records = fit.replay(fit._head(weights), rows, features, [0, 1, 2])
        self.assertTrue(all(row["best_hit"] for row in records))
        self.assertGreaterEqual(min(row["best_nonbest_logit_margin"] for row in records[:2]), .5)
        self.assertIsNone(records[2]["best_nonbest_logit_margin"])
        dependent = [(features[0][0], k) for _, k in features]
        _, deficient_query = fit.certificate(source, rows, dependent)
        self.assertEqual(deficient_query["status"], "rank_deficient")
        self.assertFalse(deficient_query["query"]["full_row_rank"])
        dependent = list(features)
        dependent[0] = features[0][0], features[0][1][[0, 0]]
        _, deficient_keys = fit.certificate(source, rows, dependent)
        self.assertEqual(deficient_keys["status"], "rank_deficient")
        self.assertEqual(deficient_keys["option_full_rank_count"], 2)

    def test_trajectory_resume_and_artifact_checksum(self):
        head, rows, features, groups = fixture()
        data = rows, features, groups
        spec = dict(adam_methods={"adam_low": {"lr": .005}}, adam_updates=4, adam_grad_clip=1,
                    weight_decay=0, adam_check_every=1, adam_checkpoint_every=2)

        class Events:
            def emit(self, *_args, **_fields):
                pass

        save = experiment.save_fit_state

        def stop_after_commit(folder, state, run_id):
            save(folder, state, run_id)
            raise RuntimeError("interruption")

        with tempfile.TemporaryDirectory() as directory:
            clean, resumed = Path(directory) / "clean", Path(directory) / "resumed"

            def run(folder):
                return fit._optimizer(folder, "test", head.state_dict(), data, [0, 1], "hard_only",
                                      "adam_low", spec, Events(), 1)

            complete = run(clean)
            with patch.object(experiment, "save_fit_state", stop_after_commit), self.assertRaisesRegex(
                    RuntimeError, "interruption"):
                run(resumed)
            self.assertEqual(experiment.load_fit_state(resumed, "test")["step"], 2)
            recovered = run(resumed)
            self.assertEqual(recovered["history"], complete["history"])
            self.assertEqual(recovered["head_parameter_sha256"], complete["head_parameter_sha256"])
            self.assertEqual((resumed / "predictions.jsonl").read_bytes(), (clean / "predictions.jsonl").read_bytes())
            with patch.object(fit, "replay", side_effect=AssertionError("Replay must be skipped")):
                self.assertEqual(run(resumed), recovered)
            (resumed / "predictions.jsonl").write_text("invalid", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                run(resumed)

    def test_lbfgs_closure_budget_finishes_boundary(self):
        head, rows, features, groups = fixture()
        plan = dict(lbfgs=dict(lr=1, history_size=10, max_iter_per_step=1, max_eval_per_step=25,
                               line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12,
                               max_outer_steps=5, target_closure_calls=3))

        class Events:
            def emit(self, *_args, **_fields):
                pass

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "trial"
            source = deepcopy(head.state_dict())
            result = fit._optimizer(folder, "test", source, (rows, features, groups), [0, 1],
                                    "hard_only", "lbfgs", plan, Events(), 1)
            terminal = result["terminal"]
            self.assertGreaterEqual(terminal["closure_calls"], 3)
            self.assertEqual(terminal["closure_overshoot"], terminal["closure_calls"] - 3)
            self.assertEqual(terminal["step"], len(result["history"]))
            self.assertTrue(all(terminal["closure_calls"] > item["closure_calls"] for item in result["history"][:-1]))
            self.assertEqual(experiment.load_fit_state(folder, "test")["closure_calls"], terminal["closure_calls"])


if __name__ == "__main__":
    unittest.main()
