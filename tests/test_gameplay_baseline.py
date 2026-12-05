import copy
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import kev2048_release
from kev2048_release import gameplay, gameplay_baseline as baseline
from kev2048_release.data import digest, write
from kev2048_release.game import Game, legal
from kev2048_release.preparation import identity, stop_reason, transition


ENVIRONMENT = dict(runtime={"gpu_uuid": "fixture", "driver": ["fixture"]}, kev_source=["kev"])


def manifest(root, name, *, count=100, cap=5000):
    config = dict(schema_version=1, device="cuda", threads=2, requested_batch_size=8,
                  feature_lru_size=8192, seed_group_size=8, max_runtime_seconds=360,
                  preparation=str(root / "preparation"), experiment=str(root / name))
    seeds = list(range(1000, 1000 + count))
    arms = dict(official="official", candidate_a="a", candidate_b="b")
    result = dict(schema_version=1, config=config, seeds=seeds, screening_seeds=seeds[:30],
                  frozen_files={"encoder": "weights"},
                  checkpoints=arms, checkpoint_files={arm: {"head.pt": arm if arm == "official" else name}
                                                     for arm in arms},
                  implementation_sha256={"game.py": "rules"}, runtime={"packages": {}},
                  cap=cap, target_tile=2048, dtype="fp32", temperature=1.0, inference_policy="fixture",
                  final_test_seeds_used=0)
    return dict(result, identity=identity(result))


def make_source(directory, resolved):
    metadata = gameplay.episode_metadata(resolved, "official")
    results, hashes = [], {}
    directory.mkdir()
    write(directory / "resolved-config.json", resolved)
    cap = resolved["cap"]
    for seed in resolved["seeds"]:
        game = Game.seeded(seed)
        game.seed, game.cap = seed, cap
        path = directory / "official" / str(seed)
        path.mkdir(parents=True)
        write(path / "identity.json", dict(schema_version=1, seed=seed, cap=cap, metadata=metadata))
        with (path / "moves.jsonl").open("w", encoding="utf-8", newline="\n") as journal:
            while not stop_reason(game, cap):
                options = legal(game.state)
                probabilities = dict.fromkeys(options, 0.)
                probabilities[options[0]] = 1.
                row = transition(game, options[0], probabilities=probabilities)
                journal.write(json.dumps(dict(row, inference_seconds=0., cache_hit=False)) + "\n")
        result = dict(metadata, schema_version=1, seed=seed, cap=cap, turn=game.turn,
                      score=game.score, max_tile=max(game.state), stop=stop_reason(game, cap),
                      moves_sha256=digest(path / "moves.jsonl"), elapsed_seconds_kind="policy_inference_time",
                      elapsed_seconds=0., policy_elapsed_seconds=0., wall_elapsed_seconds=0.)
        write(path / "result.json", result)
        hashes[str((path / "result.json").relative_to(directory))] = digest(path / "result.json")
        results.append(result)
    protocol = dict(identity=resolved["identity"], mode="official_prefix_single",
                    requested_batch_size=8, selected_batch_size=1, shared_frozen_encoder=True,
                    encoder=dict(ENVIRONMENT, packages={}))
    write(directory / "inference-plan.json", protocol)
    write(directory / "result.json", dict(status="completed", identity=resolved["identity"],
          total_completed_games=3 * len(resolved["seeds"]), final_test_seeds_used=0, inference=protocol,
          results={"official": results}, episode_result_sha256=hashes))
    return results


class GameplayBaselineTest(unittest.TestCase):
    def test_baseline_key_excludes_candidates_but_pins_settings(self):
        root = Path(".")
        original = manifest(root, "old")
        new = manifest(root, "new")
        self.assertNotEqual(original["identity"], new["identity"])
        self.assertEqual(baseline.baseline_identity(original), baseline.baseline_identity(new))
        for key in ("seeds", "screening_seeds", "runtime", "implementation_sha256", "cap", "temperature"):
            wrong = dict(new, **{key: "changed"})
            self.assertNotEqual(baseline.baseline_identity(original), baseline.baseline_identity(wrong))
        for key in ("device", "threads", "seed_group_size", "feature_lru_size", "requested_batch_size"):
            wrong = dict(new, config=dict(new["config"], **{key: "changed"}))
            self.assertNotEqual(baseline.baseline_identity(original), baseline.baseline_identity(wrong))
        wrong = copy.deepcopy(new)
        wrong["checkpoint_files"]["official"]["head.pt"] = "other"
        self.assertNotEqual(baseline.baseline_identity(original), baseline.baseline_identity(wrong))

    def test_reuses_100_official_trajectories_then_only_candidate_games_reach_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old, target = manifest(root, "old"), manifest(root, "new")
            source, out = root / "baseline-source", root / "comparison"
            original = make_source(source, old)
            prep = root / "preparation"
            prep.mkdir()
            write(prep / "budget.json", dict(elapsed_seconds=0, calibration_seconds=0, sessions=[]))

            def resolve(config, path, resume):
                if resume:
                    self.assertEqual(baseline.read_object(path / "resolved-config.json"), target)
                else:
                    write(path / "resolved-config.json", target)
                return target, target["checkpoints"], {}

            requests = []
            class ProbeEngine:
                def __init__(self, *args):
                    pass
                def predict(self, active):
                    requests.extend((arm, episode.seed) for arm, episode in active)
                    raise gameplay.BudgetStop("Fixture stops before native model inference")

            with patch.object(gameplay, "load_config", return_value=target["config"]), \
                 patch.object(gameplay, "resolve_inputs", side_effect=resolve), \
                 patch.object(baseline, "encoder_environment", return_value=ENVIRONMENT), \
                 patch.object(gameplay, "load_models_and_gate", return_value=(None, None, {}, {"selected_batch_size": 1})), \
                 patch.object(gameplay, "PolicyEngine", ProbeEngine), \
                 patch.object(kev2048_release, "native", SimpleNamespace(configure=lambda args: None), create=True), \
                 patch.object(kev2048_release, "feature_cache", SimpleNamespace(), create=True):
                result = baseline.run(root / "fixture.json", out)
                self.assertEqual(result["status"], "budget_stopped")
                self.assertEqual(result["baseline_reused_games"], 100)
                expected = [(arm, seed) for seed in target["seeds"][:8] for arm in ("candidate_a", "candidate_b")]
                self.assertEqual(requests, expected)
                # The new run owns independent copies and resumes without access to the source.
                stored = source.rename(root / "relocated-source")
                requests.clear()
                self.assertEqual(baseline.run(root / "fixture.json", out, resume=True)["baseline_reused_games"], 100)
                self.assertEqual(requests, expected)
            proof = baseline.read_provenance(out)
            self.assertEqual(proof["source_identity"], old["identity"])
            self.assertEqual(proof["source_report_sha256"], digest(stored / "result.json"))
            transferred = gameplay.collect_results(out, target)["official"]
            for prior, copy_result in zip(original, transferred, strict=True):
                seed = prior["seed"]
                prior_path = stored / "official" / str(seed) / "moves.jsonl"
                copy_path = out / "official" / str(seed) / "moves.jsonl"
                self.assertEqual(copy_result, dict(prior, run_identity=target["identity"]))
                self.assertEqual(digest(prior_path), digest(copy_path))
                self.assertEqual(proof["moves_sha256"][str(seed)], prior["moves_sha256"])
            self.assertEqual(len(transferred), 100)

    def test_incomplete_or_corrupt_source_never_publishes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old, target = manifest(root, "old", count=2, cap=1), manifest(root, "new", count=2, cap=1)
            source, stage = root / "source", root / "stage"
            make_source(source, old)
            signature = baseline.baseline_identity(target)
            previous = baseline.read_source(source, signature)
            stage.mkdir()
            partial = dict(previous[1], status="budget_stopped")
            write(source / "result.json", partial)
            with self.assertRaisesRegex(ValueError, "must be completed"):
                baseline.read_source(source, signature)
            path = source / "official" / str(old["seeds"][-1]) / "moves.jsonl"
            path.write_bytes(path.read_bytes() + b"tampered")
            with self.assertRaisesRegex(ValueError, "moves digest mismatch"):
                baseline.stage_official(source, previous, target, stage, time.time() + 10)
            self.assertEqual(list(stage.iterdir()), [])
            self.assertTrue(path.read_bytes().endswith(b"tampered"))


if __name__ == "__main__":
    unittest.main()
