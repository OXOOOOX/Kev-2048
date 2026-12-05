from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from kev2048_release import gameplay, round7_games as scale
from kev2048_release.data import digest, write
from kev2048_release.game import legal
from kev2048_release.gameplay_episode import Episode


def episode(seed, tile):
    return dict(seed=seed, max_tile=tile, score=tile * 4 + seed % 7, turn=100, stop="terminal")


def episodes(seeds, n128, n256):
    return [episode(seed, 256 if i < n256 else 128 if i < n128 else 64) for i, seed in enumerate(seeds)]


class ScaleGateTests(unittest.TestCase):
    def test_thresholds_require_both_targets_at_each_boundary(self):
        for count, n128, n256 in ((10, 8, 4), (30, 26, 15), (100, 80, 51)):
            for d128, d256, passed in ((0, 0, True), (0, -1, False), (-1, 0, False)):
                with self.subTest(count=count, d128=d128, d256=d256):
                    result = scale._stage_decision(count, dict(n=count, n128=n128 + d128, n256=n256 + d256))
                    self.assertIs(result["promote"], passed if count < 100 else False)
                    self.assertIs(result["stage_target_met"], passed if count == 100 else None)
            with self.assertRaisesRegex(ValueError, "complete authorized prefix"):
                scale._stage_decision(count, dict(n=count - 1, n128=n128 - 1, n256=n256))

    def test_paired_results_use_shared_seeds_and_directions(self):
        left = [episode(1, 256), episode(2, 64), episode(3, 512)]
        right = [episode(1, 128), episode(2, 512), episode(3, 512)]
        result = scale._paired(left, right)
        self.assertEqual(result["thresholds"]["256"], dict(candidate_only=1, reference_only=1,
                                                         both=1, neither=0, delta_count=0))
        self.assertEqual((result["score_wins"], result["score_ties"], result["score_losses"]), (1, 1, 1))
        with self.assertRaisesRegex(ValueError, "identical ordered seeds"):
            scale._paired(left, right[::-1])


class ScaleRunnerTests(unittest.TestCase):
    def setUp(self):
        location = tempfile.TemporaryDirectory()
        self.addCleanup(location.cleanup)
        self.root = Path(location.name)
        self.training_out = self.root / "train"
        self.out = self.training_out / "gameplay"
        self.seeds = list(range(100, 200))
        self.arms = [f"scale-{size}" for size in scale.SIZES]
        self.reference = {arm: episodes(self.seeds, 70, 30) for arm in scale.REFERENCE_ARMS}
        self.reference[scale.B18] = episodes(self.seeds[:10], 9, 5) + episodes(self.seeds[10:30], 17, 9)
        segments = (
            ((7, 5),),
            ((8, 3),),
            ((8, 4), (17, 11)),
            ((8, 4), (18, 10)),
            ((8, 4), (18, 11), (54, 36)),
        )
        self.records = {arm: {row["seed"]: row for span, (n128, n256) in zip(
            (self.seeds[:10], self.seeds[10:30], self.seeds[30:]), goals)
            for row in episodes(span, n128, n256)} for arm, goals in zip(self.arms, segments, strict=True)}
        self.resolved = dict(identity="test-lock", sizes=list(scale.SIZES), candidates=self.arms,
                             seeds=self.seeds, config=dict(requested_batch_size=8),
                             checkpoints={arm: "unused" for arm in self.arms},
                             checkpoint_files={arm: {"head.pt": "unused"} for arm in self.arms}, cap=5000)
        self.config = {key: str(self.root / key) for key in
                       ("reference_run", "b18_run", "base", "checkpoint", "preparation")}
        self.old_protocol = dict(encoder={"mode": "official"}, probe_indices=[0], probe_sha256="probe")
        reload_checks = {arm: dict(rows=1, max_abs_probability_error=0, argmax_equal=True) for arm in self.arms}
        batch_checks = {arm: dict(rows=1, max_abs_probability_error=0, argmax_disagreements=0, passed=True)
                        for arm in self.arms}
        self.protocol = dict(self.old_protocol, identity=self.resolved["identity"], live_arms=self.arms,
                             mode="official_prefix_single", selected_batch_size=1, requested_batch_size=8,
                             shared_frozen_encoder=True, training_predictions=reload_checks,
                             official_reload=reload_checks, batch_parity=batch_checks)
        self.events = Mock()
        self.verify_inputs = Mock()
        self.load = Mock(side_effect=self.load_engine)
        self.play = Mock(side_effect=self.persist)
        self.collect = Mock(side_effect=self.collect_episodes)
        for module, name, placeholder in (
            (scale, "_resolve_inputs", Mock(return_value=(self.resolved, {}, self.reference, self.old_protocol, []))),
            (scale, "_verify_inputs", self.verify_inputs),
            (scale, "_load_engine", self.load),
            (scale.gameplay, "Events", Mock(return_value=self.events)),
            (scale.gameplay, "collect_results", self.collect),
            (scale.staged_gameplay, "play_stage", self.play),
        ):
            runner = patch.object(module, name, placeholder)
            runner.start()
            self.addCleanup(runner.stop)

    def collect_episodes(self, out, resolved):
        return {arm: [scale.staged_gameplay.read_object(path) for seed in self.seeds
                      if (path := out / arm / str(seed) / "result.json").is_file()] for arm in self.arms}

    def load_engine(self, out, *_):
        scale.improve.lock_json(out / "inference-plan.json", self.protocol)
        return object(), self.protocol

    def persist(self, out, resolved, seeds, rows, engine, events, deadline):
        arm = resolved["config"]["candidate_id"]
        for seed in seeds:
            row = self.records[arm][seed]
            path = out / arm / str(seed) / "result.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            self.assertFalse(path.exists(), "An already completed game was scheduled again")
            write(path, row)
            rows.append(row)
            events.emit("episode_completed", games=len(rows), total=0, seed=seed)

    def execute(self, resume=False, seconds=60):
        return scale.run(self.config, self.training_out, [], self.out, time.time() + seconds, resume=resume)

    def test_all_sizes_play_ten_before_any_advances_and_b18_has_no_hundred(self):
        result = self.execute()
        calls = [(call.args[1]["config"]["candidate_id"], call.args[2]) for call in self.play.call_args_list]
        self.assertEqual(calls, [(arm, self.seeds[:10]) for arm in self.arms] +
                         [(arm, self.seeds[10:30]) for arm in self.arms[2:]] + [(self.arms[-1], self.seeds[30:])])
        self.assertEqual([len(result["results"][arm]) for arm in self.arms], [10, 10, 30, 30, 100])
        self.assertEqual(result["target_arms"], [self.arms[-1]])
        self.assertEqual((result["candidate_games"], result["reference_games_reused"], result["final_test_seeds_used"]),
                         (180, 330, 0))
        self.assertEqual(result["stages"]["10"]["arms"], self.arms)
        self.assertIn(scale.B18, result["stages"]["30"]["paired"][self.arms[-1]])
        self.assertNotIn(scale.B18, result["stages"]["100"]["paired"][self.arms[-1]])
        self.assertEqual(len(result["results"][scale.B18]), 30)
        self.assertEqual(result["vectors"][self.arms[-1]][:2], [80, 51])
        self.assertEqual([c.kwargs["total"] for c in self.events.emit.call_args_list
                          if c.args[0] == "episode_completed" and c.kwargs["seed"] in (100, 110, 130)],
                         [50] * 5 + [110] * 3 + [180])
        self.load.assert_called_once()

    def test_interruption_resumes_only_pending_episodes_and_completed_run_is_read_only(self):
        def interrupt(out, resolved, seeds, rows, engine, events, deadline):
            self.persist(out, resolved, seeds[:4], rows, engine, events, deadline)
            raise gameplay.BudgetStop("simulated budget limit")

        self.play.side_effect = interrupt
        stopped = self.execute()
        self.assertEqual((stopped["status"], stopped["candidate_games"]), ("budget_stopped", 4))
        self.assertFalse((self.out / "stage-10.json").exists())
        self.play.side_effect = self.persist
        complete = self.execute(resume=True)
        self.assertEqual(self.play.call_args_list[1].args[2], self.seeds[4:10])
        self.load.reset_mock()
        self.play.reset_mock()
        self.events.reset_mock()
        files = {path: digest(path) for path in self.out.rglob("*") if path.is_file()}
        self.assertEqual(self.execute(resume=True, seconds=-1)["status"], "verification_budget_stopped")
        self.assertEqual(self.execute(resume=True), complete)
        self.assertEqual({path: digest(path) for path in self.out.rglob("*") if path.is_file()}, files)
        self.events.emit.assert_not_called()
        self.load.assert_not_called()
        self.play.assert_not_called()

    def test_out_of_stage_seed_and_forged_results_are_rejected(self):
        future = self.out / self.arms[0] / str(self.seeds[10])
        future.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "without a sealed promotion"):
            self.execute(resume=True)
        self.load.assert_not_called()
        self.play.assert_not_called()
        future.rmdir()
        self.execute(resume=True)
        target = self.out / self.arms[0] / str(self.seeds[0]) / "result.json"
        write(target, dict(self.records[self.arms[0]][self.seeds[0]], score=999))
        with self.assertRaisesRegex(ValueError, "differs from its replayed episodes"):
            self.execute(resume=True)

    def test_completed_verification_replays_actual_episode_logs(self):
        self.resolved["cap"] = 1
        self.collect.side_effect = ORIGINAL_COLLECT

        def play_one_move(out, resolved, seeds, rows, _engine, _events, _deadline):
            arm = resolved["config"]["candidate_id"]
            for seed in seeds:
                game = Episode(out / arm / str(seed), seed, gameplay.episode_metadata(resolved, arm), cap=1)
                options = legal(game.game.state)
                action = options[0]
                game.apply(action, {move: float(move == action) for move in options})
                rows.append(game.finish())

        self.play.side_effect = play_one_move
        complete = self.execute()
        self.assertEqual((complete["candidate_games"], complete["reference_games_reused"]), (50, 40))
        self.assertEqual(self.execute(resume=True), complete)
        target = self.out / self.arms[0] / str(self.seeds[0]) / "moves.jsonl"
        with target.open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "moves digest mismatch"):
            self.execute(resume=True)


ORIGINAL_COLLECT = gameplay.collect_results


if __name__ == "__main__":
    unittest.main()
