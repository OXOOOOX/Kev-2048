from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from kev2048_release import gameplay, round10_games as blind
from kev2048_release.data import digest, write
from kev2048_release.staged_gameplay import read_object


class BlindGamesTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.training, self.control = root / "training", root / "control"
        self.out = self.training / "gameplay"
        self.config = {key: str(root / key) for key in blind.PATHS}
        self.seeds = list(blind.SEEDS)
        self.resolved = dict(identity="locked", seeds=self.seeds, candidates=list(blind.ARMS),
                             baseline=str(self.control), baseline_training_identity="prior",
                             config=dict(requested_batch_size=8))
        self.old_protocol = dict(encoder={"mode": "official"}, probe_indices=[0], probe_sha256="probe")
        checks = {arm: dict(rows=1, max_abs_probability_error=0, argmax_equal=True) for arm in blind.ARMS}
        batch = {arm: dict(rows=1, max_abs_probability_error=0, argmax_disagreements=0, passed=True) for arm in blind.ARMS}
        self.protocol = dict(self.old_protocol, identity=self.resolved["identity"], live_arms=list(blind.ARMS),
                             mode="official_prefix_single", requested_batch_size=8, selected_batch_size=1,
                             shared_frozen_encoder=True, training_predictions=checks, official_reload=checks, batch_parity=batch)
        self.events = Mock()
        self.load = Mock(side_effect=self.load_engine)
        self.play = Mock(side_effect=self.persist)
        for module, name, replacement in (
            (blind, "_resolve_inputs", Mock(return_value=(self.resolved, {}, self.old_protocol, []))),
            (blind.scale, "_load_engine", self.load),
            (blind.scale, "_verify_inputs", Mock()),
            (blind.scale.staged_gameplay, "play_stage", self.play),
            (gameplay, "collect_results", Mock(side_effect=self.collect)),
            (gameplay, "Events", Mock(return_value=self.events)),
        ):
            patcher = patch.object(module, name, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)

    def load_engine(self, out, *_):
        blind.improve.lock_json(out / "inference-plan.json", self.protocol)
        return object(), self.protocol

    def collect(self, out, _):
        return {arm: [read_object(path) for seed in self.seeds
                      if (path := out / arm / str(seed) / "result.json").is_file()] for arm in blind.ARMS}

    def persist(self, out, resolved, seeds, rows, *_):
        arm = resolved["config"]["candidate_id"]
        for seed in seeds:
            self.assertIn(seed, self.seeds)
            path = out / arm / str(seed) / "result.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            self.assertFalse(path.exists(), "Completed game was rescheduled")
            index = self.seeds.index(seed)
            reach_256 = index in ((0, 1, 2) if arm == blind.CONTROL else (0, 4, 5))
            row = dict(seed=seed, score=2000 if arm == blind.CONTROL else 2200,
                       max_tile=256 if reach_256 else 128, turn=200, stop="terminal")
            write(path, row)
            rows.append(row)

    def execute(self):
        return blind.run(self.config, self.control, self.training, {}, self.out, time.time() + 60)

    def test_stages_resume_two_fresh_arms_and_complete_read_only(self):
        def interrupt(out, resolved, seeds, rows, *tail):
            if resolved["config"]["candidate_id"] == blind.ARM:
                self.persist(out, resolved, seeds[:3], rows, *tail)
                raise gameplay.BudgetStop("simulated stop")
            self.persist(out, resolved, seeds, rows, *tail)

        self.play.side_effect = interrupt
        stopped = self.execute()
        self.assertEqual((stopped["status"], stopped["fresh_games"], stopped["candidate_games"]), ("budget_stopped", 13, 3))
        self.assertFalse((self.out / "result.json").exists())
        self.play.side_effect = self.persist
        report = self.execute()
        schedule = [(entry.args[1]["config"]["candidate_id"], entry.args[2]) for entry in self.play.call_args_list]
        self.assertEqual(schedule, [(blind.CONTROL, self.seeds), (blind.ARM, self.seeds), (blind.ARM, self.seeds[3:])])
        self.assertEqual((report["stage"], report["fresh_games"], report["reference_games_reused"], report["final_test_seeds_used"]),
                         ("fixed_blind_10", 20, 0, 0))
        self.assertEqual([row["seed"] for row in report["results"][blind.CONTROL]], self.seeds)
        self.assertEqual([row["seed"] for row in report["results"][blind.ARM]], self.seeds)
        tile = report["paired"]["thresholds"]["256"]
        self.assertEqual(tile["candidate_only_seeds"], [self.seeds[4], self.seeds[5]])
        self.assertEqual(tile["reference_only_seeds"], [self.seeds[1], self.seeds[2]])
        self.assertEqual(report["paired"]["score_median_difference"], 200)
        self.assertIs(self.play.call_args_list[0].args[4], self.play.call_args_list[1].args[4])

        saved = {path: digest(path) for path in self.out.rglob("*") if path.is_file()}
        self.play.reset_mock()
        self.load.reset_mock()
        self.events.reset_mock()
        self.assertEqual(self.execute(), report)
        self.assertEqual({path: digest(path) for path in self.out.rglob("*") if path.is_file()}, saved)
        self.play.assert_not_called()
        self.load.assert_not_called()
        self.events.emit.assert_not_called()

    def test_rejects_unauthorized_seed_and_missing_completed_episode(self):
        report = self.execute()
        self.play.reset_mock()
        self.load.reset_mock()
        extra = self.out / blind.CONTROL / str(self.seeds[-1] + 1)
        extra.mkdir()
        with self.assertRaisesRegex(ValueError, "Unexpected candidate seed directory"):
            self.execute()
        extra.rmdir()
        (self.out / blind.ARM / str(self.seeds[0]) / "result.json").unlink()
        with self.assertRaisesRegex(ValueError, "missing one or more"):
            self.execute()
        self.assertEqual(read_object(self.out / "result.json"), report)
        self.play.assert_not_called()
        self.load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
