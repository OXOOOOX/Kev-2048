from pathlib import Path
from statistics import median
import tempfile
import unittest
from unittest.mock import Mock, patch

from kev2048_release import gameplay, round13_fresh as fresh
from kev2048_release.data import digest, write
from kev2048_release.staged_gameplay import read_object


def episode(seed, score=100, tile=128):
    return dict(seed=seed, score=score, max_tile=tile, turn=100, stop="terminal")


class ScreeningTests(unittest.TestCase):
    def cohort(self, scores=None, tiles=None):
        seeds = fresh.SEEDS[:fresh.SCREEN]
        scores = scores or ([100] * 10, [104] * 10)
        tiles = tiles or ([128] * 10, [128] * 10)
        rows = {arm: [episode(seed, score, tile) for seed, score, tile in zip(seeds, score_values, tile_values, strict=True)]
                for arm, score_values, tile_values in zip(fresh.ARMS, scores, tiles, strict=True)}
        return fresh._cohort(rows, seeds)

    def test_score_gate_uses_median_of_paired_differences(self):
        reference = [100] * 5 + [200] * 5
        candidate = [110] * 5 + [210] + [100] * 4
        cohort = self.cohort(scores=(reference, candidate))
        self.assertEqual(cohort["paired"]["score_median_difference"], 10)
        self.assertEqual(median(candidate) - median(reference), -40)
        self.assertTrue(fresh.screen_decision(cohort)["extend"])

    def test_zero_paired_median_does_not_extend(self):
        cohort = self.cohort(scores=([100] * 10, [80] * 5 + [120] * 5))
        self.assertEqual(cohort["paired"]["score_median_difference"], 0)
        decision = fresh.screen_decision(cohort)
        self.assertFalse(decision["score_pass"])
        self.assertTrue(decision["conversion_pass"])
        self.assertFalse(decision["extend"])

    def test_common_128_conversion_uses_only_shared_eligible_openings(self):
        cohort = self.cohort(tiles=([256, 128] + [64] * 8, [128, 256] + [256] * 8))
        common = cohort["paired"]["common_eligible_conversions"]["128-to-256"]
        self.assertEqual(common["seeds"], fresh.SEEDS[:2])
        self.assertEqual((common["eligible_games"], common["reference_successes"], common["candidate_successes"]), (2, 1, 1))
        own = [cohort["metrics"][arm]["conversions"]["128-to-256"]["eligible_games"] for arm in fresh.ARMS]
        self.assertEqual(own, [2, 10])
        decision = fresh.screen_decision(cohort)
        self.assertEqual(decision["conversion_basis"], "common_128_openings")
        self.assertTrue(decision["extend"])

    def test_common_conversion_regression_rejects_positive_total_reach(self):
        cohort = self.cohort(tiles=([256] + [64] * 9, [128] + [256] * 9))
        self.assertEqual(cohort["paired"]["thresholds"]["256"]["delta_count"], 8)
        decision = fresh.screen_decision(cohort)
        self.assertTrue(decision["score_pass"])
        self.assertFalse(decision["conversion_pass"])
        self.assertFalse(decision["extend"])

    def test_no_common_128_requires_strictly_more_total_256_games(self):
        for candidate_successes, expected in ((0, False), (1, False), (2, True)):
            with self.subTest(candidate_successes=candidate_successes):
                reference = [256] + [64] * 9
                candidate = [64] + [256] * candidate_successes + [64] * (9 - candidate_successes)
                cohort = self.cohort(tiles=(reference, candidate))
                self.assertEqual(cohort["paired"]["common_eligible_conversions"]["128-to-256"]["eligible_games"], 0)
                decision = fresh.screen_decision(cohort)
                self.assertEqual(decision["conversion_basis"], "total_reach_256_no_common_128")
                self.assertEqual(decision["conversion_pass"], expected)
                self.assertEqual(decision["extend"], expected)


class ResumeTests(unittest.TestCase):
    """Exercise real stage/report persistence with synthetic replay summaries.

    Archive resolution and episode replay are mocked; their existing tests own
    those contracts. No training artifacts, budget ledger or model are opened.
    """

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.out = self.root / "fresh"
        self.folder = self.out / "gameplay"
        self.folder.mkdir(parents=True)
        self.source = self.root / "baseline"
        self.current = self.root / "candidate"
        self.current.mkdir()
        resources = {key: str(self.root / key) for key in ("base", "checkpoint", "data", "preparation")}
        write(self.current / "resolved-config.json", dict(config=resources))
        self.locked = dict(identity="fresh-fixture", seeds=fresh.SEEDS, candidates=list(fresh.ARMS),
                           config=dict(resources, requested_batch_size=8))
        checks = {arm: dict(rows=1, max_abs_probability_error=0, argmax_equal=True) for arm in fresh.ARMS}
        batch = {arm: dict(rows=1, max_abs_probability_error=0, argmax_disagreements=0, passed=True) for arm in fresh.ARMS}
        self.protocol = dict(identity=self.locked["identity"], encoder={}, probe_indices=[0], probe_sha256="probe",
                             live_arms=list(fresh.ARMS), mode="official_prefix_single", selected_batch_size=1,
                             requested_batch_size=8, shared_frozen_encoder=True, official_reload=checks,
                             training_predictions=checks, batch_parity=batch)
        write(self.out / "plan.json", dict(seeds=fresh.SEEDS, screening_rule=fresh.RULE))
        write(self.folder / "resolved-config.json", self.locked)
        write(self.folder / "inference-plan.json", self.protocol)
        self.events = Mock()
        self.loader = Mock(side_effect=AssertionError("A completed or rejected run must not load a model"))
        self.player = Mock(side_effect=AssertionError("A completed or rejected run must not play games"))
        self.budget = Mock(side_effect=AssertionError("A completed or rejected run must not open the budget"))
        self.verify = Mock()
        for module, name, replacement in (
            (fresh, "_inputs", Mock(return_value=(self.locked, {}, self.protocol, []))),
            (fresh, "Budget", self.budget),
            (fresh.scale, "_load_engine", self.loader),
            (fresh.scale, "_play_stage", self.player),
            (fresh.scale, "_verify_inputs", self.verify),
            (gameplay, "Events", Mock(return_value=self.events)),
            (gameplay, "collect_results", Mock(side_effect=self.collect)),
        ):
            active = patch.object(module, name, replacement)
            active.start()
            self.addCleanup(active.stop)

    def collect(self, folder, _):
        return {arm: [read_object(path) for seed in fresh.SEEDS
                      if (path := folder / arm / str(seed) / "result.json").is_file()] for arm in fresh.ARMS}

    def prepare(self, *, extend=False, seal=True):
        for arm in fresh.ARMS:
            for seed in fresh.SEEDS[:30 if extend else fresh.SCREEN]:
                path = self.folder / arm / str(seed) / "result.json"
                path.parent.mkdir(parents=True)
                score = 104 if extend and arm == fresh.ARMS[1] else 100
                write(path, episode(seed, score))
        if seal:
            write(self.folder / "screen-10.json", fresh._screen(self.collect(self.folder, self.locked), self.locked))

    def execute(self):
        return fresh.run(self.source, self.current, self.out)

    def snapshot(self):
        return {str(path.relative_to(self.out)): (digest(path), path.stat().st_mtime_ns)
                for path in self.out.rglob("*") if path.is_file()}

    def assert_no_execution(self):
        self.loader.assert_not_called()
        self.player.assert_not_called()
        self.budget.assert_not_called()

    def assert_completed_read_only(self, *, extend):
        self.prepare(extend=extend)
        report = self.execute()
        count = 30 if extend else 10
        self.assertEqual((report["games_per_arm"], report["fresh_games"], report["reused_games"], report["final_test_seeds_used"]),
                         (count, 2 * count, 0, 0))
        saved = self.snapshot()
        self.events.reset_mock()
        self.verify.reset_mock()
        self.assertEqual(self.execute(), report)
        self.assertEqual(self.snapshot(), saved)
        self.verify.assert_called_once_with(self.locked, {})
        self.events.emit.assert_not_called()
        self.assert_no_execution()

    def test_screened_out_completed_resume_is_read_only_without_models(self):
        self.assert_completed_read_only(extend=False)
        self.assertEqual(read_object(self.out / "result.json")["stage"], "screened_out_10")
        for arm in fresh.ARMS:
            self.assertEqual({p.name for p in (self.folder / arm).iterdir()}, {str(s) for s in fresh.SEEDS[:10]})

    def test_extended_completed_resume_is_read_only_without_models(self):
        self.assert_completed_read_only(extend=True)
        report = read_object(self.folder / "result.json")
        self.assertEqual(report["stage"], "paired_30")
        self.assertEqual(report["additional_20"]["seeds"], fresh.SEEDS[10:])
        self.assertEqual(report["initial_10"]["seeds"], fresh.SEEDS[:10])

    def test_negative_screen_rejects_even_partial_extension_in_either_arm(self):
        self.prepare()
        for arm in fresh.ARMS:
            for seed in (fresh.SEEDS[10], fresh.SEEDS[-1]):
                with self.subTest(arm=arm, seed=seed):
                    partial = self.folder / arm / str(seed)
                    partial.mkdir()
                    with self.assertRaisesRegex(ValueError, "without a positive sealed screening decision"):
                        self.execute()
                    partial.rmdir()
        self.assertFalse((self.out / "result.json").exists())
        self.assertFalse((self.folder / "result.json").exists())
        self.assert_no_execution()

    def test_positive_but_unsealed_screen_cannot_authorize_extension(self):
        self.prepare(extend=True, seal=False)
        with self.assertRaisesRegex(ValueError, "without a positive sealed screening decision"):
            self.execute()
        self.assertFalse((self.folder / "screen-10.json").exists())
        self.assert_no_execution()

    def test_completed_missing_episode_is_rejected_before_loading_models(self):
        self.prepare()
        self.execute()
        (self.folder / fresh.ARMS[1] / str(fresh.SEEDS[0]) / "result.json").unlink()
        saved = self.snapshot()
        with self.assertRaisesRegex(ValueError, "every requested seed in order"):
            self.execute()
        self.assertEqual(self.snapshot(), saved)
        self.assert_no_execution()


if __name__ == "__main__":
    unittest.main()
