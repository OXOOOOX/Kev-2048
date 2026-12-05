from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from kev2048_release import gameplay, round12_games as games, round12_diagnosis as diagnosis
from kev2048_release.data import digest, write
from kev2048_release.staged_gameplay import read_object


class GameplayTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "round12"
        self.training = dict(baseline_run=str(self.root / "old"), reference_gameplay_run=str(self.root / "extension"),
            config={key: str(self.root / key) for key in ("base", "checkpoint", "preparation", "data")})
        self.locked = dict(identity="locked", seeds=games.SEEDS, candidates=[games.ARM],
                           config=dict(requested_batch_size=8), reference_episode_sha256={str(s): "old" for s in games.SEEDS})
        self.reference = [dict(seed=s, score=100, max_tile=128, turn=100, stop="terminal") for s in games.SEEDS]
        checks = {games.ARM: dict(rows=1, max_abs_probability_error=0, argmax_equal=True)}
        batch = {games.ARM: dict(rows=1, max_abs_probability_error=0, argmax_disagreements=0, passed=True)}
        self.protocol = dict(identity="locked", encoder={}, probe_indices=[0], probe_sha256="probe",
            live_arms=[games.ARM], mode="official_prefix_single", selected_batch_size=1, requested_batch_size=8,
            shared_frozen_encoder=True, training_predictions=checks, official_reload=checks, batch_parity=batch)
        self.events = Mock()
        self.loader = Mock(side_effect=self.load)
        self.player = Mock(side_effect=self.play)
        for module, name, replacement in (
            (games, "_resolve_inputs", Mock(return_value=(self.locked, {}, self.protocol, [], self.reference))),
            (games.scale, "_verify_inputs", Mock()), (games.scale, "_load_engine", self.loader),
            (games.scale.staged_gameplay, "play_stage", self.player),
            (gameplay, "Events", Mock(return_value=self.events)),
            (gameplay, "collect_results", Mock(side_effect=self.collect)),
        ):
            p = patch.object(module, name, replacement)
            p.start()
            self.addCleanup(p.stop)

    def load(self, out, *args):
        games.improve.lock_json(out / "inference-plan.json", self.protocol)
        return object(), self.protocol

    def collect(self, out, _):
        return {games.ARM: [read_object(path) for seed in games.SEEDS
                           if (path := out / games.ARM / str(seed) / "result.json").exists()]}

    def play(self, out, resolved, seeds, rows, *args):
        self.assertEqual(resolved["config"]["candidate_id"], games.ARM)
        for seed in seeds:
            self.assertIn(seed, games.SEEDS)
            path = out / games.ARM / str(seed) / "result.json"
            path.parent.mkdir(parents=True)
            row = dict(seed=seed, score=120, max_tile=256, turn=110, stop="terminal")
            write(path, row)
            rows.append(row)

    def execute(self, deadline=None):
        return games.run(self.out, self.training, {}, time.time()+60 if deadline is None else deadline)

    def test_only_candidate_runs_resume_skips_done_and_completed_is_read_only(self):
        def interrupt(out, resolved, seeds, rows, *args):
            self.play(out, resolved, seeds[:7], rows, *args)
            raise gameplay.BudgetStop("fixture")
        self.player.side_effect = interrupt
        self.assertEqual(self.execute()["candidate_games"], 7)
        self.assertFalse((self.out / "gameplay/result.json").exists())
        self.player.side_effect = self.play
        report = self.execute()
        self.assertEqual(self.player.call_args.args[2], games.SEEDS[7:])
        self.assertEqual((report["fresh_games"], report["reference_games_reused"], report["final_test_seeds_used"]), (30, 30, 0))
        self.assertEqual(report["all_30"]["metrics"][games.ARM]["conversions"]["128-to-256"]["successes"], 30)
        self.assertFalse((self.out / "gameplay" / games.CONTROL).exists())
        saved = {p: digest(p) for p in self.out.rglob("*") if p.is_file()}
        self.loader.reset_mock(); self.player.reset_mock(); self.events.reset_mock()
        self.assertEqual(self.execute(), report)
        self.assertEqual({p: digest(p) for p in self.out.rglob("*") if p.is_file()}, saved)
        self.loader.assert_not_called(); self.player.assert_not_called(); self.events.emit.assert_not_called()
        self.assertEqual(self.execute(time.time()-1)["status"], "verification_budget_stopped")
        self.assertEqual({p: digest(p) for p in self.out.rglob("*") if p.is_file()}, saved)

    def test_missing_completed_episode_and_extra_seed_are_rejected(self):
        report = self.execute()
        self.loader.reset_mock(); self.player.reset_mock()
        extra = self.out / "gameplay" / games.ARM / str(games.SEEDS[-1]+1)
        extra.mkdir()
        with self.assertRaisesRegex(ValueError, "Unexpected candidate seed"):
            self.execute()
        extra.rmdir()
        (self.out / "gameplay" / games.ARM / str(games.SEEDS[0]) / "result.json").unlink()
        with self.assertRaisesRegex(ValueError, "missing one or more"):
            self.execute()
        self.assertEqual(read_object(self.out / "gameplay/result.json"), report)
        self.loader.assert_not_called(); self.player.assert_not_called()

    def test_conversion_common_denominator_excludes_unreached_starts(self):
        left = [dict(seed=s, score=100, max_tile=t, turn=10, stop="terminal") for s, t in ((1, 32), (2, 128), (3, 64))]
        right = [dict(seed=s, score=100, max_tile=t, turn=10, stop="terminal") for s, t in ((1, 128), (2, 256), (3, 32))]
        report = games.cohort(left, right, [1, 2, 3])
        self.assertEqual(report["metrics"][games.CONTROL]["conversions"]["64-to-128"]["eligible_games"], 2)
        self.assertEqual(report["paired"]["common_eligible_conversions"]["64-to-128"]["seeds"], [2])


class DiagnosisTests(unittest.TestCase):
    @staticmethod
    def row(seed, cost, *, stage="middle", forced=False, max_tile=128, empty=2, gap=50):
        return dict(seed=seed, turn=1, stage=stage, max_tile=max_tile, empty_cells=empty,
                    choice=not forced, hit=cost == 0, normalized_cost=cost, raw_gap=gap,
                    high_cost=cost >= .5, all_equal=False, best_actions=["up"])

    def test_game_equal_weight_dual_denominators_and_forced_exclusion(self):
        rows = [self.row(1, 1), *[self.row(2, 0) for _ in range(9)],
                self.row(2, 0, forced=True), self.row(3, 1, stage="late", max_tile=512)]
        result = diagnosis.arm_summary(rows, [1, 2, 3], {"early": 10, "middle": 20})
        bucket = result["buckets"]["all"]
        self.assertEqual(bucket["choice_turns"], 11)
        self.assertEqual(bucket["forced_turns"], 1)
        self.assertAlmostEqual(bucket["game_mean"]["high_cost_rate"], 2/3)
        self.assertAlmostEqual(bucket["pooled"]["high_cost_rate"], 2/11)
        self.assertEqual(bucket["dual"]["choice_turns"], 10)
        self.assertEqual(bucket["dual"]["excluded_choice_turns"], 1)
        self.assertEqual(bucket["dual"]["game_mean_rate"], .5)
        self.assertEqual(result["buckets"]["late"]["dual"]["game_mean_rate"], None)
        self.assertEqual(result["buckets"]["tile128_crowded"]["turns"], 11)

    def test_tied_and_regressed_are_explicit(self):
        left = diagnosis.arm_summary([self.row(1, 0)], [1], {"middle": 20})
        same = diagnosis.comparison(left, left)["by_bucket"]["all"]
        self.assertEqual(same["high_cost_rate"]["assessment"], "tied")
        worse = diagnosis.arm_summary([self.row(1, 1)], [1], {"middle": 20})
        result = diagnosis.comparison(left, worse)["by_bucket"]
        self.assertEqual(result["all"]["high_cost_rate"]["assessment"], "regressed")
        self.assertEqual(result["late"]["high_cost_rate"]["assessment"], "not_comparable")


if __name__ == "__main__":
    unittest.main()
