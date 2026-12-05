from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from kev2048_release import gameplay, round9_games as kl
from kev2048_release.data import digest, write
from kev2048_release.staged_gameplay import read_object


class FixedKLGameplayTests(unittest.TestCase):
    def setUp(self):
        location = tempfile.TemporaryDirectory()
        self.addCleanup(location.cleanup)
        self.root = Path(location.name)
        self.training = self.root / "training"
        self.out = self.training / "gameplay"
        self.baseline = self.root / "baseline"
        self.config = {key: str(self.root / key) for key in kl.PATHS}
        self.seeds = list(range(100, 110))
        self.resolved = dict(identity="locked", seeds=self.seeds, candidates=[kl.ARM],
                             baseline=str(self.baseline), baseline_gameplay_identity="reference",
                             config=dict(requested_batch_size=8))
        self.reference = [dict(seed=seed, score=2000, max_tile=256 if seed in (100, 101) else 64,
                               turn=200, stop="terminal") for seed in self.seeds]
        self.old_protocol = dict(encoder={"mode": "official"}, probe_indices=[0], probe_sha256="probe")
        checks = {kl.ARM: dict(rows=1, max_abs_probability_error=0, argmax_equal=True)}
        batch = {kl.ARM: dict(rows=1, max_abs_probability_error=0, argmax_disagreements=0, passed=True)}
        self.protocol = dict(self.old_protocol, identity=self.resolved["identity"], live_arms=[kl.ARM],
                             mode="official_prefix_single", requested_batch_size=8, selected_batch_size=1,
                             shared_frozen_encoder=True, training_predictions=checks, official_reload=checks, batch_parity=batch)
        self.load = Mock(side_effect=self.load_engine)
        self.play = Mock(side_effect=self.persist)
        self.events = Mock()
        for module, name, replacement in (
            (kl, "_resolve_inputs", Mock(return_value=(self.resolved, {}, self.reference, self.old_protocol, []))),
            (kl.scale, "_load_engine", self.load),
            (kl.scale, "_verify_inputs", Mock()),
            (kl.scale.staged_gameplay, "play_stage", self.play),
            (gameplay, "collect_results", Mock(side_effect=self.collect)),
            (gameplay, "Events", Mock(return_value=self.events)),
        ):
            patcher = patch.object(module, name, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)

    def load_engine(self, out, *_):
        kl.improve.lock_json(out / "inference-plan.json", self.protocol)
        return object(), self.protocol

    def collect(self, out, _):
        return {kl.ARM: [read_object(path) for seed in self.seeds
                         if (path := out / kl.ARM / str(seed) / "result.json").is_file()]}

    def persist(self, out, resolved, seeds, rows, *_):
        self.assertEqual(resolved["config"]["candidate_id"], kl.ARM)
        for seed in seeds:
            path = out / kl.ARM / str(seed) / "result.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            self.assertFalse(path.exists(), "Completed game was rescheduled")
            row = dict(seed=seed, score=4600, max_tile=512, turn=250, stop="terminal")
            write(path, row)
            rows.append(row)

    def execute(self):
        return kl.run(self.config, self.baseline, self.training, {}, self.out, time.time() + 60)

    def test_only_ten_even_with_a_strong_head_and_resume_without_replaying_predictions(self):
        def interrupt(out, resolved, seeds, rows, *args):
            self.persist(out, resolved, seeds[:4], rows, *args)
            raise gameplay.BudgetStop("simulated stop")

        self.play.side_effect = interrupt
        partial = self.execute()
        self.assertEqual((partial["status"], partial["candidate_games"]), ("budget_stopped", 4))
        self.play.side_effect = self.persist
        report = self.execute()
        self.assertEqual([call.args[2] for call in self.play.call_args_list], [self.seeds, self.seeds[4:]])
        self.assertEqual((report["stage"], report["candidate_games"], report["reference_games_reused"],
                          report["final_test_seeds_used"]), ("fixed_10", 10, 10, 0))
        self.assertEqual(report["paired"]["thresholds"]["256"]["candidate_only_seeds"], self.seeds[2:])
        self.assertEqual(report["paired"]["score_median_difference"], 2600)
        self.assertEqual(set(report["results"]), {kl.ARM, kl.BASELINE})
        self.assertFalse((self.out / kl.BASELINE).exists())
        self.assertFalse((self.out / "stage-30.json").exists())

        self.play.reset_mock()
        self.load.reset_mock()
        self.events.reset_mock()
        expected = {path: digest(path) for path in self.out.rglob("*") if path.is_file()}
        self.assertEqual(self.execute(), report)
        self.assertEqual({path: digest(path) for path in self.out.rglob("*") if path.is_file()}, expected)
        self.play.assert_not_called()
        self.load.assert_not_called()
        self.events.emit.assert_not_called()

    def test_eleventh_seed_is_rejected_before_inference_or_report_rewrite(self):
        report = self.execute()
        (self.out / kl.ARM / str(self.seeds[-1] + 1)).mkdir()
        self.load.reset_mock()
        self.play.reset_mock()
        with self.assertRaisesRegex(ValueError, "Unexpected candidate seed directory"):
            self.execute()
        self.assertEqual(read_object(self.out / "result.json"), report)
        self.load.assert_not_called()
        self.play.assert_not_called()


if __name__ == "__main__":
    unittest.main()
