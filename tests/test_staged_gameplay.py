"""Pure-function and mocked orchestration tests for staged gameplay screening."""

from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from kev2048_release import staged_gameplay
from kev2048_release.data import digest, write


SEEDS_30 = list(range(30))
SEEDS_100 = list(range(100))


@contextmanager
def fake_native_import():
    module = types.ModuleType("kev2048_release.native")
    module.configure = Mock()
    # Relative imports can use the package attribute even when sys.modules is
    # patched, especially after other native tests have run in this process.
    with patch.dict(sys.modules, {"kev2048_release.native": module}), \
         patch.object(sys.modules["kev2048_release"], "native", module, create=True):
        yield module


def episodes(seeds, *, reach_2048=0, reach_1024=0, reach_512=0, score_base=100):
    """Make valid metric rows with monotone 2048/1024/512 thresholds."""
    if reach_2048 > reach_1024 or reach_1024 > reach_512 or reach_512 > len(seeds):
        raise ValueError("threshold counts must be monotone")
    rows = []
    for index, seed in enumerate(seeds):
        if index < reach_2048:
            tile, stop = 2048, "target"
        elif index < reach_1024:
            tile, stop = 1024, "capped"
        elif index < reach_512:
            tile, stop = 512, "capped"
        else:
            tile, stop = 256, "capped"
        rows.append(dict(seed=seed, score=score_base + index, max_tile=tile,
                         turn=10, stop=stop))
    return rows


class StagedGameplayPureTest(unittest.TestCase):
    def test_select_rows_uses_only_fixed_prefix_and_rejects_bad_sets(self):
        old_results = list(reversed(episodes(SEEDS_100)))
        selected = staged_gameplay.select_rows(old_results, SEEDS_30)
        self.assertEqual([row["seed"] for row in selected], SEEDS_30)
        with self.assertRaisesRegex(ValueError, "duplicated"):
            staged_gameplay.select_rows(old_results, SEEDS_30[:-1] + [SEEDS_30[-2]])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            staged_gameplay.select_rows(old_results, SEEDS_30[:-1] + [1000])

    def test_strict_lexicographic_four_tuple_and_arm_names(self):
        # Each case exercises the first differing component of
        # (reach_2048, reach_1024, reach_512, score_median).
        cases = [
            ((0, 2, 4, 100), (1, 1, 4, 100), True),
            ((1, 1, 4, 100), (1, 2, 2, 100), True),
            ((1, 2, 2, 100), (1, 2, 3, 100), True),
            ((1, 2, 3, 100), (1, 2, 3, 200), True),
            ((1, 2, 3, 100), (1, 2, 3, 100), False),
            ((1, 2, 3, 200), (1, 2, 3, 100), False),
        ]
        for reference_vector, candidate_vector, expected in cases:
            with self.subTest(reference=reference_vector, candidate=candidate_vector):
                reference = {
                    "z-reference": episodes(SEEDS_100, reach_2048=reference_vector[0],
                                              reach_1024=reference_vector[1],
                                              reach_512=reference_vector[2],
                                              score_base=reference_vector[3]),
                    "a-reference": episodes(SEEDS_100, reach_2048=reference_vector[0],
                                              reach_1024=reference_vector[1],
                                              reach_512=reference_vector[2],
                                              score_base=reference_vector[3]),
                }
                candidate = episodes(SEEDS_30, reach_2048=candidate_vector[0],
                                     reach_1024=candidate_vector[1],
                                     reach_512=candidate_vector[2],
                                     score_base=candidate_vector[3])
                result = staged_gameplay.screening_decision(reference, candidate, SEEDS_30)
                self.assertEqual(result["promote_to_100"], expected)
                self.assertEqual(result["equal_is_improvement"], False)
                self.assertEqual(set(result["strongest_reference_arms"]),
                                 {"z-reference", "a-reference"})

    def test_screening_gate_persists_and_detects_first_thirty_hash_change(self):
        candidate_id = "lr8e-5-kl003"
        resolved = dict(identity="staged-identity", screening_seeds=SEEDS_30,
                        seeds=SEEDS_100, config={"candidate_id": candidate_id})
        reference = {"official": episodes(SEEDS_100),
                     "other-arm-name": episodes(SEEDS_100, score_base=90)}
        candidate = episodes(SEEDS_30, score_base=90)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            for row in candidate:
                folder_path = out / candidate_id / str(row["seed"])
                folder_path.mkdir(parents=True)
                (folder_path / "result.json").write_text(json.dumps(row), encoding="utf-8")
            first = staged_gameplay.lock_screening(out, resolved, reference, candidate)
            second = staged_gameplay.lock_screening(out, resolved, reference, candidate)
            self.assertEqual(first, second)
            self.assertTrue((out / "screening-decision.json").is_file())
            self.assertTrue((out / "screening-30.json").is_file())
            summary_text = (out / "screening-30.json").read_text(encoding="utf-8")
            (out / "screening-30.json").unlink()
            repaired = staged_gameplay.lock_screening(out, resolved, reference, candidate)
            self.assertEqual(repaired, first)
            self.assertEqual((out / "screening-30.json").read_text(encoding="utf-8"),
                             summary_text)
            changed = out / candidate_id / "0" / "result.json"
            changed.write_text(changed.read_text(encoding="utf-8") + "\nchanged", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Persisted screening decision"):
                staged_gameplay.lock_screening(out, resolved, reference, candidate)

    def test_make_report_reuses_only_same_thirty_reference_games(self):
        resolved = dict(identity="staged-identity", seeds=SEEDS_100,
                        screening_seeds=SEEDS_30,
                        config={"candidate_id": "candidate"},
                        reference_files={})
        reference = {"official": episodes(SEEDS_100), "prior": episodes(SEEDS_100, score_base=90)}
        candidate = episodes(SEEDS_30, score_base=90)
        decision = staged_gameplay.screening_decision(reference, candidate, SEEDS_30)
        with tempfile.TemporaryDirectory() as folder:
            resolved["config"]["reference_run"] = "reference"
            for row in candidate:
                episode = Path(folder) / "candidate" / str(row["seed"])
                episode.mkdir(parents=True)
                write(episode / "result.json", row)
            report = staged_gameplay.make_report(Path(folder), resolved, reference, candidate,
                                                 {"mode": "mock"}, decision)
        self.assertEqual(report["stage"], "screened_out_30")
        self.assertEqual(report["candidate_games"], 30)
        self.assertEqual(report["reference_games_reused"], 60)
        self.assertEqual(report["total_completed_games"], 90)
        self.assertEqual(set(report["results"]), {"official", "prior", "candidate"})
        self.assertEqual(report["final_test_seeds_used"], 0)


class StagedGameplayRunMockTest(unittest.TestCase):
    def _config(self, root):
        preparation = root / "preparation"
        preparation.mkdir()
        write(preparation / "budget.json", dict(elapsed_seconds=0.0, calibration_seconds=0.0, sessions=[]))
        config = {
            "schema_version": 1, "preparation": str(preparation),
            "reference_run": str(root / "reference"), "experiment": str(root / "experiment"),
            "candidate_trial": "trial", "candidate_id": "candidate", "base": str(root / "base"),
            "official": str(root / "official"), "device": "cuda", "threads": 2,
            "requested_batch_size": 8, "feature_lru_size": 8, "seed_group_size": 4,
            "max_runtime_seconds": 120,
        }
        config_path = root / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        return config_path, config, preparation

    def _resolved(self, config, reference):
        protocol = {
            "identity": "staged-identity",
            "mode": "official_prefix_single",
            "requested_batch_size": 8,
            "selected_batch_size": 1,
            "probe_indices": [0, 3, 7],
            "probe_sha256": "probe",
            "shared_frozen_encoder": True,
            "encoder": {"probe": "same"},
        }
        return dict(identity="staged-identity", config=config, seeds=SEEDS_100,
                    screening_seeds=SEEDS_30, reference_environment={"environment": "mock"}), {
                        "official": Path("official"), "candidate": Path("candidate")}, {}, reference, {
                            **protocol
                        }

    def _completed_fixture(self, root, *, promote=False, games=30,
                           screening=True, gate=True):
        config_path, config, _ = self._config(root)
        reference = {"official": episodes(SEEDS_100),
                     "prior": episodes(SEEDS_100, score_base=90)}
        score_base = 200 if promote else 90
        rows = episodes(SEEDS_100[:games], score_base=score_base)
        resolved, paths, snapshot, reference, protocol = self._resolved(config, reference)
        out = root / "run"
        out.mkdir()
        write(out / "resolved-config.json", resolved)
        candidate_root = out / "candidate"
        for row in rows[:30]:
            episode = candidate_root / str(row["seed"])
            episode.mkdir(parents=True)
            write(episode / "result.json", row)
        decision = staged_gameplay.screening_decision(reference, rows[:30], SEEDS_30)
        decision.update(identity=resolved["identity"], candidate_arm="candidate",
                        candidate_episode_sha256={
                            str(seed): digest(candidate_root / str(seed) / "result.json")
                            for seed in SEEDS_30})
        selected = {name: staged_gameplay.select_rows(records, SEEDS_30)
                    for name, records in reference.items()}
        selected["candidate"] = staged_gameplay.select_rows(rows[:30], SEEDS_30)
        if screening:
            write(out / "screening-decision.json", decision)
            write(out / "screening-30.json",
                  staged_gameplay.summarize(selected, baseline="official"))
        if gate:
            write(out / "inference-plan.json", protocol)
        fake_report = {
            "status": "completed",
            "stage": "full_100" if promote else "screened_out_30",
            "identity": resolved["identity"],
            "candidate_games": 100 if promote else 30,
            "reference_games_reused": 200 if promote else 60,
        }
        write(out / "result.json", fake_report)
        return (config_path, config, resolved, paths, snapshot, reference, protocol,
                rows, decision, fake_report, out)

    def _run_mock(self, *, promote, resume=False, existing_out=None):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config_path, config, _ = self._config(root)
            reference = {"official": episodes(SEEDS_100), "prior": episodes(SEEDS_100, score_base=90)}
            resolved, paths, snapshot, reference, protocol = self._resolved(config, reference)
            state = {"rows": []}
            play_calls = []

            def collect(_out, _resolved):
                return state["rows"]

            def play(_out, _resolved, seeds, rows, _engine, _events, _deadline):
                play_calls.append(list(seeds))
                rows.extend(episodes(seeds, score_base=200))

            decision = dict(identity="staged-identity", candidate_arm="candidate", seeds=SEEDS_30,
                            n=30, criterion=["reach_2048", "reach_1024", "reach_512", "score_median"],
                            reference_vectors={}, candidate_vector=[], strongest_reference_vector=[],
                            strongest_reference_arms=[], promote_to_100=promote,
                            equal_is_improvement=False,
                            candidate_episode_sha256={str(seed): "hash" for seed in SEEDS_30})
            fake_report = dict(status="completed", stage="full_100" if promote else "screened_out_30",
                               reference_games_reused=200 if promote else 60)
            load_gate = Mock(return_value=(object(), object(), {"official": object(), "candidate": object()},
                                           protocol))
            engine_ctor = Mock(return_value=object())

            def make_report(*args):
                return fake_report

            with patch.object(staged_gameplay, "resolve_inputs", return_value=(resolved, paths, snapshot, reference, protocol)), \
                 patch.object(staged_gameplay.gameplay_baseline, "encoder_environment", return_value={"environment": "mock"}), \
                 patch.object(staged_gameplay, "collect_candidate", side_effect=collect), \
                 patch.object(staged_gameplay.gameplay, "load_models_and_gate", load_gate), \
                 patch.object(staged_gameplay.gameplay, "PolicyEngine", engine_ctor), \
                 patch.object(staged_gameplay, "play_stage", side_effect=play), \
                 patch.object(staged_gameplay, "lock_screening", return_value=decision), \
                 patch.object(staged_gameplay, "verify_unchanged"), \
                 patch.object(staged_gameplay, "make_report", side_effect=make_report), \
                 fake_native_import():
                result = staged_gameplay.run(config_path, root / "run", resume=False, seconds=120)
                self.assertEqual(result, fake_report)
                self.assertEqual(play_calls, [SEEDS_30] + ([SEEDS_100[30:]] if promote else []))
                engine_args = engine_ctor.call_args.args
                self.assertEqual(set(engine_args[2]), {"candidate"})
                self.assertEqual(load_gate.call_count, 1)
                if resume:
                    self.fail("resume is exercised by the dedicated test")
            return play_calls, load_gate, engine_ctor

    def test_mocked_failure_stops_after_first_thirty(self):
        calls, _, _ = self._run_mock(promote=False)
        self.assertEqual(calls, [SEEDS_30])

    def test_mocked_promotion_runs_remaining_seventy(self):
        calls, _, _ = self._run_mock(promote=True)
        self.assertEqual(calls, [SEEDS_30, SEEDS_100[30:]])

    def test_completed_resume_does_zero_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (config_path, config, resolved, paths, snapshot, reference, protocol,
             rows, decision, fake_report, out) = self._completed_fixture(root)
            collect = Mock(return_value=rows)
            gate = Mock(side_effect=AssertionError("resume must not load models"))
            engine_ctor = Mock(side_effect=AssertionError("resume must not construct inference engine"))
            with patch.object(staged_gameplay, "resolve_inputs", return_value=(resolved, paths, snapshot, reference, protocol)), \
                 patch.object(staged_gameplay.gameplay_baseline, "encoder_environment", return_value={"environment": "mock"}), \
                 patch.object(staged_gameplay, "collect_candidate", collect), \
                 patch.object(staged_gameplay, "lock_screening", return_value=decision), \
                 patch.object(staged_gameplay, "verify_unchanged"), \
                 patch.object(staged_gameplay, "make_report", return_value=fake_report), \
                 patch.object(staged_gameplay.gameplay, "load_models_and_gate", gate), \
                 patch.object(staged_gameplay.gameplay, "PolicyEngine", engine_ctor):
                result = staged_gameplay.run(config_path, out, resume=True, seconds=120)
            self.assertEqual(result, fake_report)
            gate.assert_not_called()
            engine_ctor.assert_not_called()
            self.assertEqual(collect.call_count, 2)

    def test_completed_resume_rejects_missing_evidence_without_inference(self):
        cases = (
            ("missing screening summary", dict(screening=False, gate=True, promote=False, games=30)),
            ("missing inference gate", dict(screening=True, gate=False, promote=False, games=30)),
            ("missing authorized later episodes", dict(screening=True, gate=True, promote=True, games=30)),
        )
        for label, options in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                (config_path, config, resolved, paths, snapshot, reference, protocol,
                 rows, decision, fake_report, out) = self._completed_fixture(root, **options)
                collect = Mock(return_value=rows)
                lock = Mock(return_value=decision)
                gate = Mock(side_effect=AssertionError("completed resume must not load models"))
                engine_ctor = Mock(side_effect=AssertionError("completed resume must not construct engine"))
                with patch.object(staged_gameplay, "resolve_inputs",
                                  return_value=(resolved, paths, snapshot, reference, protocol)), \
                     patch.object(staged_gameplay.gameplay_baseline, "encoder_environment",
                                  return_value={"environment": "mock"}), \
                     patch.object(staged_gameplay, "collect_candidate", collect), \
                     patch.object(staged_gameplay, "lock_screening", lock), \
                     patch.object(staged_gameplay, "verify_unchanged"), \
                     patch.object(staged_gameplay, "make_report", return_value=fake_report), \
                     patch.object(staged_gameplay.gameplay, "load_models_and_gate", gate), \
                     patch.object(staged_gameplay.gameplay, "PolicyEngine", engine_ctor):
                    with self.assertRaises((ValueError, FileNotFoundError)):
                        staged_gameplay.run(config_path, out, resume=True, seconds=120)
                gate.assert_not_called()
                engine_ctor.assert_not_called()

    def test_completed_resume_budget_stop_preserves_completed_result(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (config_path, config, resolved, paths, snapshot, reference, protocol,
             rows, decision, fake_report, out) = self._completed_fixture(root)
            original = (out / "result.json").read_text(encoding="utf-8")
            stop = staged_gameplay.gameplay.BudgetStop("verification budget exhausted")
            with patch.object(staged_gameplay, "resolve_inputs",
                              return_value=(resolved, paths, snapshot, reference, protocol)), \
                 patch.object(staged_gameplay.gameplay, "check_deadline", side_effect=stop), \
                 patch.object(staged_gameplay.gameplay, "load_models_and_gate",
                              side_effect=AssertionError("budget stop must not load models")), \
                 patch.object(staged_gameplay.gameplay, "PolicyEngine",
                              side_effect=AssertionError("budget stop must not construct engine")):
                result = staged_gameplay.run(config_path, out, resume=True, seconds=1)
            self.assertEqual(result["status"], "verification_budget_stopped")
            self.assertEqual((out / "result.json").read_text(encoding="utf-8"), original)

    def test_partial_later_seed_is_rejected_without_a_successful_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config_path, config, _ = self._config(root)
            reference = {"official": episodes(SEEDS_100),
                         "prior": episodes(SEEDS_100, score_base=90)}
            resolved, paths, snapshot, reference, protocol = self._resolved(config, reference)
            rows = episodes(SEEDS_30, score_base=90)
            decision = staged_gameplay.screening_decision(reference, rows, SEEDS_30)
            decision.update(identity=resolved["identity"], candidate_arm="candidate")
            state = {"created": False}

            def collect(out, _resolved):
                if not state["created"]:
                    (Path(out) / "candidate" / str(SEEDS_100[30])).mkdir(parents=True)
                    state["created"] = True
                return rows

            load_gate = Mock(side_effect=AssertionError("later seed must not enter inference"))
            engine_ctor = Mock(side_effect=AssertionError("later seed must not construct engine"))
            with patch.object(staged_gameplay, "resolve_inputs",
                              return_value=(resolved, paths, snapshot, reference, protocol)), \
                 patch.object(staged_gameplay.gameplay_baseline, "encoder_environment",
                              return_value={"environment": "mock"}), \
                 patch.object(staged_gameplay, "collect_candidate", side_effect=collect), \
                 patch.object(staged_gameplay, "lock_screening", return_value=decision), \
                 patch.object(staged_gameplay.gameplay, "load_models_and_gate", load_gate), \
                 patch.object(staged_gameplay.gameplay, "PolicyEngine", engine_ctor), \
                 fake_native_import():
                with self.assertRaisesRegex(ValueError, "successful screening gate"):
                    staged_gameplay.run(config_path, root / "run", resume=False, seconds=120)
            load_gate.assert_not_called()
            engine_ctor.assert_not_called()


if __name__ == "__main__":
    unittest.main()
