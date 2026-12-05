"""CPU checks for one-epoch continuation of the sealed optimizer."""

from copy import deepcopy
import math
import time
import unittest
from unittest.mock import patch

import torch
from kev.model import PointerHead

from kev2048_release import head_fit, improve_fit
from kev2048_release.round16_schedule import advance, learning_rate, state_equal


class Round16ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        generator = torch.Generator().manual_seed(71)
        self.rows = []
        self.features = []
        for count in (2, 3, 4, 2, 3, 4, 2):
            query = torch.randn(8, generator=generator)
            options = torch.randn(count, 8, generator=generator)
            moves = ["up", "down", "left", "right"][:count]
            for index in (0, 1):
                best = moves[index]
                # Conflicting labels on identical features make the training-hit
                # stop unattainable. The final minibatch is intentionally uneven.
                self.rows.append(dict(valid_moves=moves, best_actions=[best],
                                      action_values={move: 9. if move == best else float(i)
                                                     for i, move in enumerate(moves)}))
                self.features.append((query, options))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            self.head = PointerHead(8, 4)
        self.config = head_fit.FitConfig(max_epochs=5, batch_size=4, seed=96730100, kl_weight=0.)
        self.controls = {}
        improve_fit.fit(
            deepcopy(self.head), self.rows, self.features, self.rows, self.features,
            self.config, improve_fit.Recipe(), target_train_hit=1.,
            on_epoch=lambda state: self.controls.update({state["history"][-1]["epoch"]: state}),
        )

    def _advance(self, state, epoch, rate_fn, deadline=None):
        return advance(self.head, self.rows, self.features, self.rows, self.features,
                       self.config, state, epoch, deadline=deadline, rate_fn=rate_fn)

    def test_learning_rate_endpoints_and_linear_decay(self):
        self.assertTrue(all(learning_rate(epoch) == 8e-5 for epoch in range(1, 12)))
        self.assertEqual(learning_rate(30), 8e-6)
        for epoch in range(12, 30):
            self.assertAlmostEqual(learning_rate(epoch + 1) - learning_rate(epoch),
                                   (8e-6 - 8e-5) / 19, places=17)

    def test_constant_warm_continuation_matches_the_original_loop_exactly(self):
        begin = self.controls[2]
        independent = deepcopy(begin)
        current = begin
        for epoch in range(3, 6):
            current = self._advance(current, epoch, lambda _: self.config.lr)
            self.assertEqual(current["applied_learning_rate"], self.config.lr)
            comparable = {key: value for key, value in current.items() if key != "applied_learning_rate"}
            self.assertTrue(state_equal(comparable, self.controls[epoch]), f"Epoch {epoch}")
        self.assertTrue(state_equal(begin, independent))

    def test_decay_persists_group_rate_without_resetting_moments_or_mutating_input(self):
        begin = self.controls[2]
        untouched = deepcopy(begin)
        first = self._advance(begin, 3, lambda _: 3e-5)
        second = self._advance(first, 4, lambda _: 1.5e-5)
        self.assertTrue(state_equal(begin, untouched))
        self.assertEqual(first["optimizer_state"]["param_groups"][0]["lr"], 3e-5)
        self.assertEqual(second["optimizer_state"]["param_groups"][0]["lr"], 1.5e-5)
        self.assertEqual(second["applied_learning_rate"], 1.5e-5)
        self.assertEqual(second["config"], begin["config"])
        steps = math.ceil(len(self.rows) / self.config.batch_size)
        self.assertTrue(all(float(moment["step"]) == 4 * steps
                            for moment in second["optimizer_state"]["state"].values()))
        self.assertFalse(state_equal(second["head_state"], self.controls[4]["head_state"]))

    def test_deadline_after_an_update_preserves_prior_rate_and_exact_resume(self):
        begin = self._advance(self.controls[2], 3, lambda _: 3e-5)
        begin_copy = deepcopy(begin)
        target_rate = lambda _: 1.5e-5
        uninterrupted = self._advance(begin, 4, target_rate)
        check_deadline = improve_fit._check_deadline
        calls = 0

        def expire_after_first_batch(deadline):
            nonlocal calls
            calls += 1
            if calls == 2:
                check_deadline(time.time() - 1.)

        with patch.object(improve_fit, "_check_deadline", side_effect=expire_after_first_batch):
            with self.assertRaises(head_fit.BudgetStop) as caught:
                self._advance(begin, 4, target_rate, deadline=float("inf"))
        self.assertEqual(calls, 2)
        paused = caught.exception.state
        self.assertTrue(state_equal(paused, begin_copy))
        self.assertTrue(state_equal(begin, begin_copy))
        self.assertTrue(state_equal(self.head.state_dict(), begin_copy["head_state"]))
        self.assertEqual(paused["optimizer_state"]["param_groups"][0]["lr"], 3e-5)
        final = self._advance(paused, 4, target_rate)
        self.assertTrue(state_equal(final, uninterrupted))

    def test_skipped_epoch_and_missing_adam_step_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "complete, active"):
            self._advance(self.controls[2], 4, lambda _: 8e-5)
        corrupt = deepcopy(self.controls[2])
        first = next(iter(corrupt["optimizer_state"]["state"].values()))
        first["step"] -= 1
        with self.assertRaisesRegex(ValueError, "AdamW"):
            self._advance(corrupt, 3, lambda _: 8e-5)
