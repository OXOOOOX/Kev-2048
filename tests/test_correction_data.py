import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from kev2048_release import correction_data as cd
from kev2048_release.data import digest, read, write
from kev2048_release.game import legal
from kev2048_release.gameplay import BudgetStop
from kev2048_release.prepared_data import _atomic_jsonl


def board(seed, ply, stage, high, source=cd.SOURCE):
    return dict(episode_seed=seed, ply=ply, stage=stage, source_policy=source,
                teacher_regret=100 if high else 0, normalized_teacher_regret=.7 if high else 0,
                source_best_hit=not high, crowded=ply % 2 == 0)


class DeterministicPolicy:
    def __init__(self, fail_at=None):
        self.calls = 0
        self.fail_at = fail_at

    def predict(self, requests):
        self.calls += 1
        if self.calls == self.fail_at:
            raise BudgetStop("test deadline")
        picks = []
        for source, item in requests:
            if source != cd.SOURCE:
                raise AssertionError("Unexpected rollout policy")
            options = legal(item.game.state)
            picks.append((options[0], {action: float(action == options[0]) for action in options}, 0.0, False))
        return picks


class CorrectionDataTests(unittest.TestCase):
    def test_exact_quotas_and_spacing_across_stages(self):
        candidates = [board(11, 0, "early", True), board(11, 10, "early", False),
                      board(11, 13, "early", False), board(11, 16, "middle", True),
                      board(11, 22, "middle", False), board(12, 2, "early", True),
                      board(12, 19, "middle", True), board(12, 27, "middle", False)]
        threshold = {stage: 60 for stage in cd.STAGES}
        chosen = cd._choose(candidates, 1, threshold)
        self.assertEqual(cd._bucket_counts(chosen, threshold),
                         {f"{stage}/{bucket}": 1 for stage in cd.STAGES for bucket in ("high", "ordinary")})
        self.assertEqual(chosen, cd._choose(candidates, 1, threshold))
        for seed in (11, 12):
            times = [row["ply"] for row in chosen if row["episode_seed"] == seed]
            self.assertTrue(all(b - a >= cd.SPACING for a, b in zip(times, times[1:])))
        self.assertIsNone(cd._choose(candidates, 2, threshold))

    def test_mixing_preserves_old_stages_and_other_sources(self):
        baseline = [board(1, 0, "early", True, "teacher"), board(1, 15, "late", True, "teacher"),
                    board(4, 0, "middle", False, "perturbed")]
        for seed, source in ((2, "official"), (3, "stock")):
            baseline.extend(board(seed, ply, stage, bool(ply % 2), source)
                            for stage in cd.STAGES for ply in range(5))
        selected = [board(seed, ply, stage, bool(ply % 2))
                    for seed, stage in ((5, "early"), (6, "middle")) for ply in range(4)]

        mixed, removed = cd._mix(baseline, selected)
        self.assertEqual(len(removed), 8)
        self.assertEqual(mixed, cd._mix(baseline, selected)[0])
        self.assertEqual(Counter(row["stage"] for row in baseline), Counter(row["stage"] for row in mixed))
        for i, (before, after) in enumerate(zip(baseline, mixed, strict=True)):
            if i not in removed:
                self.assertIs(before, after)
            else:
                self.assertIn(before["source_policy"], cd.HISTORICAL_SOURCES)
                self.assertIn(after, selected)
                self.assertEqual(before["stage"], after["stage"])
        self.assertEqual(Counter((baseline[i]["stage"], baseline[i]["source_policy"]) for i in removed),
                         {(stage, source): 2 for stage in cd.STAGES for source in cd.HISTORICAL_SOURCES})

    def test_pending_rollouts_are_safe_to_repeat_and_published_rollouts_replay(self):
        with TemporaryDirectory() as tmp, patch.object(cd, "MOVE_CAP", 10):
            out = Path(tmp)
            seeds = [cd.FIRST_SEED, cd.FIRST_SEED + 1]
            context = dict(device="cuda", model_files={"head.pt": "test"}, seeds=seeds)
            with self.assertRaises(BudgetStop):
                cd._rollout_group(out, context, DeterministicPolicy(fail_at=3), seeds, time.time() + 10)
            self.assertFalse(cd._episode_root(out).exists())

            result = cd._rollout_group(out, context, DeterministicPolicy(), seeds, time.time() + 10)
            self.assertEqual(result, cd._read_episodes(out, context))
            self.assertEqual([item["result"]["split"] for item in result], ["train", "train"])
            self.assertTrue(all(item["result"]["cap"] == 10 for item in result))
            for item in result:
                self.assertTrue(all(row["action_values"] is None for row in item["rows"]))
            with self.assertRaisesRegex(ValueError, "already exists"):
                cd._rollout_group(out, context, DeterministicPolicy(), seeds, time.time() + 10)

    def test_replay_rejects_teacher_override_even_when_trace_checksum_matches(self):
        with TemporaryDirectory() as tmp, patch.object(cd, "MOVE_CAP", 6):
            out = Path(tmp)
            seeds = [cd.FIRST_SEED]
            context = dict(device="cuda", model_files={"head.pt": "test"}, seeds=seeds)
            cd._rollout_group(out, context, DeterministicPolicy(), seeds, time.time() + 10)
            path = cd._episode_root(out) / str(seeds[0])
            moves = path / "moves.jsonl"
            result_path = path / "result.json"
            rows = read(moves)
            first = next(row for row in rows if len(row["legal_moves"]) >= 2)
            other = next(action for action in first["legal_moves"] if action != first["action"])
            first["probabilities"] = {action: float(action == other) for action in first["legal_moves"]}
            _atomic_jsonl(moves, rows)
            result = json.loads(result_path.read_text(encoding="utf-8"))
            result["moves_sha256"] = digest(moves)
            write(result_path, result)
            with self.assertRaisesRegex(ValueError, "sole policy"):
                cd._read_episodes(out, context)
