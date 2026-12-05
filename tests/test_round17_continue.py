"""CPU regression tests for the fixed low-rate continuation."""

from copy import deepcopy
from dataclasses import replace
import time
import unittest
from unittest.mock import patch

import torch
from kev.model import PointerHead

from kev2048_release import head_fit, improve_fit, round16_schedule, round17_continue as run


def screen(epoch, *, cost64=.3, strict64=28, cost128=.25, strict128=10, hits=580, eligible=True):
    return dict(epoch=epoch, eligible=eligible,
                panel={"64": {"mean_cost": cost64, "strict_errors": strict64},
                       "128": {"mean_cost": cost128, "strict_errors": strict128}},
                teacher_panel={"all": {"hits": hits}})


class FixedWindowTests(unittest.TestCase):
    def test_fixed_center_never_searches_other_epochs(self):
        screens = [
            screen(47, cost64=.1),
            screen(48, cost64=.2),
            screen(49, cost64=.35),
            screen(50, cost64=.15),
        ]
        chosen = run.fixed_window(screens)
        self.assertEqual(chosen["window_epochs"], [48, 49, 50])
        self.assertIs(chosen["center"], screens[2])
        screens[1]["eligible"] = False
        self.assertFalse(run.fixed_window(screens)["original_guards_pass"])
        self.assertEqual(run.fixed_window(screens)["epoch"], 49)

    def test_gate_requires_each_seed_and_two_combined_strict_repairs(self):
        reference = screen(23)
        comparison = run.compare(run.fixed_window([
            screen(48), screen(49, strict64=27, strict128=12, cost128=.25 + .01, hits=570), screen(50),
        ]), reference)
        self.assertTrue(comparison["pass_gate"])
        self.assertEqual(comparison["strict64_reduction"], 1)
        pair = {str(seed): comparison for seed in run.SEEDS}
        self.assertTrue(run.advancement(pair)["advance_to_fresh_games"])
        pair[str(run.SEEDS[1])] = {**comparison, "strict64_reduction": 0}
        self.assertFalse(run.advancement(pair)["advance_to_fresh_games"])
        pair[str(run.SEEDS[1])] = {**comparison, "strict64_reduction": 3, "pass_gate": False}
        self.assertFalse(run.advancement(pair)["advance_to_fresh_games"])
        failing = run.compare(run.fixed_window([
            screen(48, eligible=False), screen(49, strict64=26), screen(50),
        ]), reference)
        self.assertFalse(failing["checks"]["window_guards"])
        self.assertFalse(failing["pass_gate"])


class ContinuationCpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_extend_cap_and_resume_match_uninterrupted_adam(self):
        generator = torch.Generator().manual_seed(7)
        rows, features = [], []
        for count in (2, 3, 4, 2):
            query = torch.randn(8, generator=generator)
            options = torch.randn(count, 8, generator=generator)
            moves = ("up", "down", "left", "right")[:count]
            for index in (0, 1):
                best = moves[index]
                rows.append(dict(valid_moves=moves, best_actions=(best,),
                                 action_values={move: 8. if move == best else float(i)
                                                for i, move in enumerate(moves)}))
                features.append((query, options))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            model = PointerHead(8, 4)
        cfg = head_fit.FitConfig(max_epochs=5, batch_size=3, lr=run.RATE, kl_weight=0.)
        args = (rows, features, rows, features)
        recipe = improve_fit.Recipe()
        continuous = improve_fit.fit(deepcopy(model), *args, cfg, recipe, target_train_hit=1.)
        stopped = improve_fit.fit(deepcopy(model), *args, replace(cfg, max_epochs=2), recipe, target_train_hit=1.)
        protected = deepcopy(stopped)
        restarted = run.extend_state(stopped, next_cap=cfg.max_epochs)
        self.assertTrue(round16_schedule.state_equal(
            restarted["optimizer_state"], stopped["optimizer_state"]))
        self.assertTrue(round16_schedule.state_equal(restarted["head_state"], stopped["head_state"]))

        def advance(state, epoch):
            return round16_schedule.advance(model, *args, cfg, state, epoch, rate_fn=lambda _: run.RATE)

        step = advance(restarted, 3)
        actual_check = improve_fit._check_deadline
        calls = 0

        def cutoff(_):
            nonlocal calls
            calls += 1
            if calls == 2:
                actual_check(time.time() - 1.)

        with patch.object(improve_fit, "_check_deadline", side_effect=cutoff):
            with self.assertRaises(head_fit.BudgetStop) as stopped_again:
                advance(step, 4)
        self.assertEqual(calls, 2)
        self.assertTrue(round16_schedule.state_equal(stopped_again.exception.state, step))
        final = advance(advance(stopped_again.exception.state, 4), 5)
        self.assertEqual(final.pop("applied_learning_rate"), run.RATE)
        self.assertTrue(round16_schedule.state_equal(final, continuous))
        self.assertTrue(round16_schedule.state_equal(stopped, protected))
