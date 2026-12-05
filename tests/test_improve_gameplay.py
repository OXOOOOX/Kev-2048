"""Exercise selected-candidate provenance and staged evaluation without CUDA."""

from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from kev2048_release import improve_gameplay as improvement
from kev2048_release.assets import FILES
from kev2048_release.data import digest, write
from kev2048_release.game import Game, legal, nested


def result(seed, score):
    return dict(seed=seed, score=score, max_tile=128, turn=100, stop="terminal")


class CandidateEvidenceTests(unittest.TestCase):
    def test_changed_adapter_is_valid_only_for_lora_and_tokenizer_must_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            for file in ("head.pt", *FILES):
                (checkpoint / file).write_text(file, encoding="utf-8")
            originals = {name: digest(checkpoint / name) for name in FILES}
            predictions = root / "dev-predictions.json"
            write(predictions, [])
            (checkpoint / "adapter_model.safetensors").write_bytes(b"updated adapter")
            candidate = dict(checkpoint=str(checkpoint), predictions=str(predictions),
                predictions_sha256=digest(predictions), training_kind="head",
                checkpoint_files=improvement._hashes(checkpoint, ("head.pt", *FILES)))

            with self.assertRaisesRegex(ValueError, "frozen assets"):
                improvement._candidate_files(root.resolve(), candidate, originals)
            candidate["training_kind"] = "lora"
            self.assertEqual(improvement._candidate_files(root.resolve(), candidate, originals)[0], checkpoint.resolve())
            (checkpoint / "tokenizer.json").write_bytes(b"changed tokenizer")
            candidate["checkpoint_files"]["tokenizer.json"] = digest(checkpoint / "tokenizer.json")
            with self.assertRaisesRegex(ValueError, "tokenizer"):
                improvement._candidate_files(root.resolve(), candidate, originals)

    def test_prediction_requires_matching_order_and_legal_argmax(self):
        game = Game.seeded(43)
        options = legal(game.state)
        rows = [dict(board=nested(game.state), valid_moves=options)]
        values = [1.0] + [0.0] * (len(options) - 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dev-predictions.json"
            prediction = dict(predicted=options[0], probabilities=values)
            write(path, [prediction])
            self.assertEqual(improvement._checked_predictions(path, rows, [0]), [prediction])
            write(path, [dict(prediction, predicted=options[-1])])
            with self.assertRaisesRegex(ValueError, "Invalid published prediction"):
                improvement._checked_predictions(path, rows, [0])
            with self.assertRaisesRegex(ValueError, "reordered probe options"):
                improvement._checked_predictions(path, [dict(rows[0], valid_moves=options[::-1])], [0])


class QuickScreenDecisionTests(unittest.TestCase):
    def test_early_rejection_requires_all_three_strict_conditions(self):
        seeds = list(range(100, 110))
        rule = improvement._quick_rule(seeds)
        reference = {rule["reference_arm"]: [result(seed, 200) for seed in reversed(seeds)]}
        for case, scores, reaches_512, promote, losses in (
            ("eight losses", [159] * 8 + [200] * 2, False, False, 8),
            ("seven losses", [159] * 7 + [200] * 3, False, True, 7),
            ("exactly eighty percent", [160] * 10, False, True, 10),
            ("reached 512", [159] * 10, True, True, 10),
        ):
            with self.subTest(case=case):
                rows = [result(seed, score) for seed, score in zip(seeds, scores, strict=True)]
                if reaches_512:
                    rows[0]["max_tile"] = 512
                decision = improvement._quick_decision(reference, list(reversed(rows)), rule)
                self.assertEqual(decision["promote_to_30"], promote)
                self.assertEqual(decision["paired_score_losses"], losses)


class StagedImprovementTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name) / "gameplay"
        self.seeds = list(range(100, 200))
        self.first = self.seeds[:30]
        self.arm = "head-c"
        self.candidate = {"id": self.arm}
        self.resolved = dict(identity="run", config=dict(candidate_id=self.arm, reference_run="old",
            requested_batch_size=8), seeds=self.seeds, screening_seeds=self.first, training_kind="lora",
            candidate_training_files={"selection.json": "selection-sha"}, reference_files={})
        self.old_protocol = dict(encoder={"mode": "native"}, probe_sha256="probes", probe_indices=[0])
        reload_check = {self.arm: dict(rows=1, max_abs_probability_error=0, argmax_equal=True)}
        self.protocol = dict(self.old_protocol, identity="run", live_arms=[self.arm], mode="official_prefix_single",
            selected_batch_size=1, requested_batch_size=8, shared_frozen_encoder=False,
            training_predictions=reload_check, official_reload=reload_check, batch_parity={
                self.arm: dict(rows=1, max_abs_probability_error=2e-5, argmax_disagreements=0, passed=False)})
        self.references = dict(official=[result(seed, 100) for seed in self.seeds],
                               other=[result(seed, 200) for seed in self.seeds])
        self.events = Mock()
        self.load = Mock(side_effect=self.load_candidate)
        self.play = Mock()
        for module, name, mock in (
            (improvement, "_resolve_inputs", Mock(return_value=(self.resolved, {}, self.references, self.old_protocol, []))),
            (improvement, "_verify_unchanged", Mock()),
            (improvement, "_load_candidate", self.load),
            (improvement.gameplay, "Events", Mock(return_value=self.events)),
            (improvement.staged, "collect_candidate", Mock(side_effect=self.collect)),
            (improvement.staged, "play_stage", self.play),
        ):
            patcher = patch.object(module, name, mock)
            patcher.start()
            self.addCleanup(patcher.stop)

    def load_candidate(self, out, *_):
        write(out / "inference-plan.json", self.protocol)
        return object(), self.protocol

    def collect(self, out, _):
        return [improvement.staged.read_object(path) for seed in self.seeds
                if (path := out / self.arm / str(seed) / "result.json").is_file()]

    def persist(self, seeds, score):
        for seed in seeds:
            path = self.out / self.arm / str(seed) / "result.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.is_file():
                write(path, result(seed, score))

    def execute(self, resume=False, seconds=60, quick=False):
        return improvement.run({}, self.out.parent, self.candidate, self.out, time.time()+seconds,
                               resume=resume, quick=quick)

    def enable_quick(self):
        self.resolved["quick_screening"] = improvement._quick_rule(self.first)
        self.references["lr8e-5-kl015"] = [result(seed, 200) for seed in self.seeds]

    def test_tie_stops_at_30_and_completed_resume_is_read_only(self):
        self.play.side_effect = lambda _out, _resolved, seeds, *_: self.persist(seeds, 200)
        report = self.execute()
        self.assertEqual([call.args[2] for call in self.play.call_args_list], [self.first])
        self.assertEqual((report["stage"], report["candidate_games"], report["reference_games_reused"],
                          report["final_test_seeds_used"]), ("screened_out_30", 30, 60, 0))
        self.assertFalse((self.out / "official").exists())
        self.assertFalse((self.out / "other").exists())
        hashes = {p: digest(p) for p in self.out.rglob("*.json")}
        self.events.reset_mock()
        self.load.reset_mock()
        self.play.reset_mock()

        self.assertEqual(self.execute(resume=True, seconds=-1)["status"], "verification_budget_stopped")
        self.assertEqual(self.execute(resume=True), report)
        self.assertEqual({p: digest(p) for p in self.out.rglob("*.json")}, hashes)
        self.load.assert_not_called()
        self.play.assert_not_called()
        self.events.emit.assert_not_called()

    def test_incomplete_first_stage_resumes_then_promotion_adds_exact_tail(self):
        def interrupt(_out, _resolved, seeds, *_):
            self.persist(seeds[:10], 201)
            raise improvement.gameplay.BudgetStop("simulated expiry")

        self.play.side_effect = interrupt
        self.assertEqual(self.execute()["status"], "budget_stopped")
        self.assertFalse((self.out / "screening-decision.json").exists())
        self.play.side_effect = lambda _out, _resolved, seeds, *_: self.persist(seeds, 201)
        report = self.execute(resume=True)
        self.assertEqual([call.args[2] for call in self.play.call_args_list],
                         [self.first, self.first, self.seeds[30:]])
        self.assertEqual((report["stage"], report["candidate_games"], report["reference_games_reused"],
                          report["final_test_seeds_used"]), ("full_100", 100, 200, 0))

    def test_existing_later_seed_cannot_be_authorized_retroactively(self):
        self.out.mkdir()
        self.persist(self.first + [self.seeds[30]], 201)
        with self.assertRaisesRegex(ValueError, "before a successful screening"):
            self.execute(resume=True)
        self.assertFalse((self.out / "screening-decision.json").exists())
        self.load.assert_not_called()

    def test_lora_protocol_rejects_claim_of_shared_encoder(self):
        with self.assertRaisesRegex(ValueError, "inference protocols differ"):
            improvement._validate_protocol(dict(self.protocol, shared_frozen_encoder=True), self.resolved,
                                           self.old_protocol)

    def test_quick_rejection_reuses_three_arms_and_completed_verification_is_read_only(self):
        self.enable_quick()
        self.play.side_effect = lambda _out, _resolved, seeds, *_: self.persist(seeds, 159)
        report = self.execute(quick=True)
        self.assertEqual([call.args[2] for call in self.play.call_args_list], [self.seeds[:10]])
        self.assertEqual((report["stage"], report["candidate_games"], report["reference_games_reused"],
                          report["total_completed_games"], report["final_test_seeds_used"]),
                         ("screened_out_10", 10, 30, 40, 0))
        for arm, records in report["results"].items():
            self.assertEqual([row["seed"] for row in records], self.seeds[:10])
            if arm != self.arm:
                self.assertFalse((self.out / arm).exists())
        quick = report["quick_screening_decision"]
        self.assertFalse(quick["promote_to_30"])
        self.assertEqual(set(quick["candidate_episode_sha256"]), {str(seed) for seed in self.seeds[:10]})
        self.assertFalse((self.out / "screening-decision.json").exists())
        hashes = {p: digest(p) for p in self.out.rglob("*.json")}
        self.events.reset_mock()
        self.load.reset_mock()
        self.play.reset_mock()
        self.assertEqual(self.execute(resume=True, seconds=-1, quick=True)["status"], "verification_budget_stopped")
        self.assertEqual(self.execute(resume=True, quick=True), report)
        self.assertEqual({p: digest(p) for p in self.out.rglob("*.json")}, hashes)
        self.load.assert_not_called()
        self.play.assert_not_called()
        self.events.emit.assert_not_called()

    def test_quick_resume_runs_only_missing_seeds_and_reports_each_stage_total(self):
        self.enable_quick()
        played = set()
        totals = []

        def play(_out, _resolved, seeds, rows, _engine, progress, _deadline):
            first_partial = seeds == self.seeds[:10]
            second_partial = seeds == self.seeds[10:30]
            segment = seeds[:4] if first_partial else seeds[:5] if second_partial else seeds
            self.assertTrue(played.isdisjoint(segment))
            played.update(segment)
            self.persist(segment, 201)
            rows.extend(result(seed, 201) for seed in segment)
            progress.emit("episode_completed", games=len(rows), total=-1)
            totals.append(self.events.emit.call_args.kwargs["total"])
            if first_partial or second_partial:
                raise improvement.gameplay.BudgetStop("simulated expiry")

        self.play.side_effect = play
        first = self.execute(quick=True)
        self.assertEqual((first["status"], first["candidate_games"]), ("budget_stopped", 4))
        self.assertFalse((self.out / improvement._QUICK_DECISION_FILE).exists())
        second = self.execute(resume=True, quick=True)
        self.assertEqual((second["status"], second["candidate_games"]), ("budget_stopped", 15))
        self.assertTrue((self.out / improvement._QUICK_DECISION_FILE).is_file())
        self.assertFalse((self.out / "screening-decision.json").exists())
        report = self.execute(resume=True, quick=True)
        self.assertEqual([call.args[2] for call in self.play.call_args_list],
                         [self.seeds[:10], self.seeds[4:10], self.seeds[10:30], self.seeds[15:30], self.seeds[30:]])
        self.assertEqual(totals, [10, 10, 30, 30, 100])
        self.assertEqual(played, set(self.seeds))
        self.assertEqual((report["stage"], report["candidate_games"], report["reference_games_reused"]),
                         ("full_100", 100, 300))

    def test_quick_borderline_pass_still_uses_strict_thirty_game_gate(self):
        self.enable_quick()
        self.play.side_effect = lambda _out, _resolved, seeds, *_: self.persist(seeds, 160)
        report = self.execute(quick=True)
        self.assertEqual([call.args[2] for call in self.play.call_args_list], [self.seeds[:10], self.seeds[10:30]])
        self.assertTrue(report["quick_screening_decision"]["promote_to_30"])
        self.assertFalse(report["screening_decision"]["promote_to_100"])
        self.assertEqual((report["stage"], report["candidate_games"]), ("screened_out_30", 30))

    def test_quick_future_episode_cannot_be_authorized_retroactively(self):
        self.enable_quick()
        self.out.mkdir()
        self.persist(self.seeds[:10], 201)
        (self.out / self.arm / str(self.seeds[10])).mkdir()
        with self.assertRaisesRegex(ValueError, "before a successful quick screening"):
            self.execute(resume=True, quick=True)
        self.assertFalse((self.out / improvement._QUICK_DECISION_FILE).exists())
        self.load.assert_not_called()

    def test_completed_quick_run_rejects_changed_first_ten_evidence(self):
        self.enable_quick()
        self.play.side_effect = lambda _out, _resolved, seeds, *_: self.persist(seeds, 159)
        self.execute(quick=True)
        self.load.reset_mock()
        self.play.reset_mock()
        path = self.out / self.arm / str(self.seeds[0]) / "result.json"
        write(path, dict(improvement.staged.read_object(path), extra="changed hash with identical scores"))
        with self.assertRaisesRegex(ValueError, "first-ten evidence changed"):
            self.execute(resume=True, quick=True)
        self.load.assert_not_called()
        self.play.assert_not_called()


if __name__ == "__main__":
    unittest.main()
