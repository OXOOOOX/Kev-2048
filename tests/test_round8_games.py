from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from kev2048_release import gameplay, round8_games as retest
from kev2048_release.data import digest, write
from kev2048_release.staged_gameplay import read_object


def episodes(seeds, reaches_128, reaches_256):
    return [dict(seed=seed, max_tile=256 if i < reaches_256 else 128 if i < reaches_128 else 64,
                 score=6000 - i, turn=100, stop="terminal") for i, seed in enumerate(seeds)]


class RetestRunnerTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.source = root / "round7"
        self.training = root / "round8"
        self.out = self.training / "gameplay"
        self.config = {name: str(root / name) for name in ("reference_run", "b18_run", "base", "checkpoint", "preparation")}
        self.seeds = list(range(100, 200))
        self.references = {arm: episodes(self.seeds, 70, 30) for arm in retest.scale.REFERENCE_ARMS}
        self.references[retest.scale.B18] = episodes(self.seeds[:30], 26, 14)
        self.references[retest.ORIGINAL] = episodes(self.seeds[:10], 7, 5)
        self.records = {row["seed"]: row for row in (episodes(self.seeds[:10], 8, 4)
            + episodes(self.seeds[10:30], 18, 11) + episodes(self.seeds[30:], 54, 36))}
        self.resolved = dict(identity="locked", candidates=[retest.ARM], sizes=[4000], seeds=self.seeds,
                             config=dict(requested_batch_size=8))
        self.old_protocol = dict(encoder={"mode": "official"}, probe_sha256="probe", probe_indices=[0])
        checks = {retest.ARM: dict(rows=1, max_abs_probability_error=0, argmax_equal=True)}
        batch = {retest.ARM: dict(rows=1, max_abs_probability_error=0, argmax_disagreements=0, passed=True)}
        self.protocol = dict(self.old_protocol, identity=self.resolved["identity"], live_arms=[retest.ARM],
            mode="official_prefix_single", requested_batch_size=8, selected_batch_size=1, shared_frozen_encoder=True,
            official_reload=checks, training_predictions=checks, batch_parity=batch)
        self.events = Mock()
        self.play = Mock(side_effect=self.persist)
        self.load = Mock(side_effect=self.load_engine)
        for module, name, replacement in (
            (retest, "_resolve_inputs", Mock(return_value=(self.resolved, {}, self.references, self.old_protocol, []))),
            (retest.scale, "_verify_inputs", Mock()),
            (retest.scale, "_load_engine", self.load),
            (retest.scale.staged_gameplay, "play_stage", self.play),
            (gameplay, "collect_results", Mock(side_effect=self.collect)),
            (gameplay, "Events", Mock(return_value=self.events)),
        ):
            patcher = patch.object(module, name, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)

    def collect(self, out, _):
        return {retest.ARM: [read_object(path) for seed in self.seeds
                             if (path := out / retest.ARM / str(seed) / "result.json").is_file()]}

    def persist(self, out, resolved, seeds, rows, _engine, _events, _deadline):
        self.assertEqual(resolved["config"]["candidate_id"], retest.ARM)
        for seed in seeds:
            target = out / retest.ARM / str(seed) / "result.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            self.assertFalse(target.exists(), "Completed episode was scheduled again")
            write(target, self.records[seed])
            rows.append(self.records[seed])

    def load_engine(self, out, *_):
        retest.improve.lock_json(out / "inference-plan.json", self.protocol)
        return object(), self.protocol

    def execute(self, resume=False):
        return retest.run(self.config, self.source, self.training, {}, self.out, time.time() + 60, resume)

    def test_resume_thirty_then_full_and_cap_archived_comparisons_to_coverage(self):
        def interrupt(out, resolved, seeds, rows, *tail):
            if seeds[0] == self.seeds[10]:
                self.persist(out, resolved, seeds[:5], rows, *tail)
                raise gameplay.BudgetStop("simulated stop")
            self.persist(out, resolved, seeds, rows, *tail)

        self.play.side_effect = interrupt
        partial = self.execute()
        self.assertEqual((partial["status"], partial["candidate_games"]), ("budget_stopped", 15))
        self.assertTrue((self.out / "stage-10.json").is_file())
        self.assertFalse((self.out / "stage-30.json").exists())
        self.play.side_effect = self.persist
        report = self.execute(resume=True)
        self.assertEqual([call.args[2] for call in self.play.call_args_list],
                         [self.seeds[:10], self.seeds[10:30], self.seeds[15:30], self.seeds[30:]])
        self.assertEqual((report["stage"], report["candidate_games"], report["reference_games_reused"],
                          report["final_test_seeds_used"]), ("full_100", 100, 340, 0))
        self.assertEqual(report["reference_coverage"][retest.ORIGINAL], {"available": 10, "paired": 10})
        self.assertEqual(len(report["results"][retest.ORIGINAL]), 10)
        self.assertNotIn(retest.ORIGINAL, report["stages"]["30"]["reference_arms"])
        self.assertNotIn(retest.scale.B18, report["stages"]["100"]["reference_arms"])
        self.assertEqual(report["original_4k_comparison"]["thresholds"]["128"]["candidate_only_seeds"], [107])
        self.assertEqual(report["original_4k_comparison"]["thresholds"]["256"]["reference_only_seeds"], [104])
        self.assertEqual(report["target_arms"], [retest.ARM])
        hashes = {path: digest(path) for path in self.out.rglob("*") if path.is_file()}
        self.load.reset_mock()
        self.play.reset_mock()
        self.events.reset_mock()
        self.assertEqual(self.execute(resume=True), report)
        self.load.assert_not_called()
        self.play.assert_not_called()
        self.events.emit.assert_not_called()
        self.assertEqual({path: digest(path) for path in self.out.rglob("*") if path.is_file()}, hashes)

    def test_early_stop_on_128_and_reject_episode_after_it(self):
        failed = episodes(self.seeds[:10], 7, 5)
        self.records.update((row["seed"], row) for row in failed)
        report = self.execute()
        self.assertEqual((report["stage"], report["candidate_games"], report["reference_games_reused"]),
                         ("screened_out_10", 10, 50))
        self.assertFalse(report["stages"]["10"]["decisions"][retest.ARM]["n128_passed"])
        extra = self.out / retest.ARM / str(self.seeds[10])
        extra.mkdir()
        with self.assertRaisesRegex(ValueError, "without a sealed promotion"):
            self.execute(resume=True)


if __name__ == "__main__":
    unittest.main()
