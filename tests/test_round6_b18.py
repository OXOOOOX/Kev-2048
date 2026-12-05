"""Regression checks for the pinned B18 export and staged development report."""

from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kev2048_release import round6_b18 as b18
from kev2048_release.data import write


class B18EvidenceTests(unittest.TestCase):
    def test_only_the_matching_board_result_can_use_the_exception(self):
        cost, early, middle, late_hit = b18.EXPECTED_SCREEN
        candidate = dict(best_epoch=18, eligible=False,
            screen=dict(R=cost, stages=dict(early={"mean_cost": early}, middle={"mean_cost": middle},
                                           late={"best_rate": late_hit})),
            conditions=dict(relative_cost_reduction=False, early_cost=True, middle_cost=True, late_hit_floor=True))
        b18._require_b18_screen(candidate)
        for field in ("early_cost", "middle_cost", "late_hit_floor"):
            changed = deepcopy(candidate)
            changed["conditions"][field] = False
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "research exception"):
                b18._require_b18_screen(changed)
        with self.assertRaisesRegex(ValueError, "research exception"):
            b18._require_b18_screen(dict(candidate, best_epoch=17))
        with self.assertRaisesRegex(ValueError, "research exception"):
            b18._require_b18_screen(dict(candidate, screen=dict(candidate["screen"], R=cost + .0001)))

    @unittest.skipUnless(find_spec("torch"), "optional torch required")
    def test_extracts_epoch_head_instead_of_loss_selected_head(self):
        import torch

        with TemporaryDirectory() as directory:
            trial = Path(directory)
            states = trial / "states"
            states.mkdir()
            state_path = states / "epoch.pt"
            history = [dict(epoch=epoch) for epoch in range(21)]
            write(trial / "history.json", history)
            state = dict(next_epoch=19, history=history[:19],
                         head_state={"weight": torch.tensor([18.])},
                         best_head_state={"weight": torch.tensor([12.])})
            torch.save(dict(identity="original", state=state), state_path)
            resolved = dict(source_state=str(state_path), source_run_identity="original")
            self.assertEqual(b18._source_head(resolved)["weight"].item(), 18.)
            with self.assertRaisesRegex(ValueError, "exact completed B epoch 18"):
                b18._source_head(dict(resolved, source_run_identity="changed"))

    def test_completed_report_resumes_only_the_matching_stage_evidence(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "gameplay").mkdir()
            for name in ("resolved-config.json", "export.json", "selection.json", "dev-predictions.json",
                         "gameplay/result.json"):
                write(out / name, {})
            write(out / "result.json", {"status": "budget_stopped"})
            count = 100
            games = dict(status="completed", stage="full_100", candidate_games=count, newly_evaluated_games=count,
                         reference_games_reused=300, gameplay_dev_seeds_used=count, final_test_seeds_used=0,
                         quick_screening_decision={"promote_to_30": True},
                         results={b18.CANDIDATE: [None] * count, "official": [], "head1": [], "head2": []})
            args = (out, {"identity": "sealed"}, {}, {})
            result = b18._finish(*args, games)
            self.assertEqual(result["reference_games_reused"], 300)
            self.assertEqual(b18._finish(*args, games), result)
            with self.assertRaisesRegex(ValueError, "complete staged development"):
                b18._finish(*args, dict(games, final_test_seeds_used=1))
            write(out / "gameplay" / "result.json", {"modified": 1})
            with self.assertRaisesRegex(ValueError, "Previously recorded evidence changed"):
                b18._finish(*args, games)
