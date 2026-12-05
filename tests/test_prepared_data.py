import copy
import json
import tempfile
import unittest
from pathlib import Path

from kev2048_release.game import d4, legal, nested
from kev2048_release.prepared_data import (
    DatasetError,
    _sample_episode,
    _select,
    _stratified_subset,
    _Labeler,
    _priority_group_rows,
    _repair_stage_deficit,
    _values_hash,
    label_values,
    stage_for,
)


def _plan(cap=20, spacing=5):
    return {"targets": {"per_episode_cap": cap, "min_ply_spacing": spacing,
                         "dev_min_episodes": 2, "tie_range_fraction": .01}}


def _row(board, turn, values=None):
    options = legal(tuple(board))
    return {"before": nested(board), "turn": turn, "legal_moves": options,
            "action": options[0], "action_values": values or {a: float(i) for i, a in enumerate(options)}}


def _episode(rows, policy="teacher", split="train", seed=100):
    return {"rows": rows, "path": Path("/tmp") / policy / str(seed),
            "episode_id": f"episodes/{split}/{policy}/{seed}/moves.jsonl",
            "trace_rel": f"episodes/{split}/{policy}/{seed}/moves.jsonl",
            "trace_sha256": "trace", "result": {"seed": seed, "source_policy": policy,
            "split": split, "teacher_depth": 3, "teacher_dll_sha256": "dll"}}


class PreparedDataTest(unittest.TestCase):
    def test_near_tie_uses_legal_action_range(self):
        best, ties, epsilon = label_values({"up": 100.0, "left": 99.5, "right": 0.0})
        self.assertEqual(best, "up")
        self.assertEqual(ties, ["up", "left"])
        self.assertAlmostEqual(epsilon, 1.0)
        best, ties, epsilon = label_values({"up": 1.0, "left": 1.0})
        self.assertEqual((best, ties, epsilon), ("up", ["up", "left"], 0.0))
        with self.assertRaises(DatasetError):
            label_values({"up": float("nan"), "left": 1.0})

    def test_stage_boundaries(self):
        self.assertEqual(stage_for([0, 64] + [0] * 14), "early")
        self.assertEqual(stage_for([0, 128] + [0] * 14), "middle")
        self.assertEqual(stage_for([0, 256] + [0] * 14), "middle")
        self.assertEqual(stage_for([0, 512] + [0] * 14), "late")
        self.assertIsNone(stage_for([0, 2048] + [0] * 14))

    def test_episode_sampling_respects_spacing_and_cap(self):
        board = (2, 2, 0, 0) + (0,) * 12
        rows = [_row(board, turn, {a: float(i) for i, a in enumerate(legal(board))})
                for turn in range(1, 100)]
        sampled, error = _sample_episode(_episode(rows), object(), _plan(cap=3, spacing=5))
        self.assertIsNone(error)
        self.assertLessEqual(len(sampled), 3)
        self.assertTrue(all(b["ply"] - a["ply"] >= 5 for a, b in zip(sampled, sampled[1:])))

    def test_spread_keeps_full_spacing_capacity_on_consecutive_plies(self):
        rows = []
        for turn in range(1, 81):
            board = [0] * 16
            board[0], board[1], board[(turn * 3) % 14 + 2] = 2, 2, 4
            board = tuple(board)
            rows.append(_row(board, turn,
                             {action: float(index) for index, action in enumerate(legal(board))}))
        sampled, error = _sample_episode(_episode(rows), object(), _plan(cap=20, spacing=5))
        self.assertIsNone(error)
        self.assertEqual(len(sampled), 16)
        self.assertTrue(all(b["ply"] - a["ply"] >= 5 for a, b in zip(sampled, sampled[1:])))

    def test_episode_sampling_keeps_late_phase_before_global_cap(self):
        boards = [((2, 2, 0, 0) + (0,) * 12, "early"),
                  ((128, 128, 0, 0) + (0,) * 12, "middle"),
                  ((512, 512, 0, 0) + (0,) * 12, "late"),
                  ((1024, 1024, 0, 0) + (0,) * 12, "late")]
        rows = []
        turn = 1
        for board, _ in boards:
            for _ in range(25):
                rows.append(_row(board, turn, {a: float(i) for i, a in enumerate(legal(board))}))
                turn += 5
        sampled, error = _sample_episode(_episode(rows), object(), _plan(cap=20, spacing=5))
        self.assertIsNone(error)
        self.assertLessEqual(len(sampled), 60)
        self.assertEqual({item["stage"] for item in sampled}, {"early", "middle", "late"})
        self.assertIn(512, {item["max_tile"] for item in sampled})
        self.assertIn(1024, {item["max_tile"] for item in sampled})

    def test_global_selection_rechecks_spacing(self):
        board_a = (2, 2, 0, 0) + (0,) * 12
        board_b = (2, 0, 2, 0) + (0,) * 12
        def candidate(board, ply):
            options = legal(board)
            return {"board": nested(board), "valid_moves": options,
                    "action_values": {a: float(i) for i, a in enumerate(options)},
                    "action": options[0], "best_actions": [options[0]], "tie_epsilon": 0.0,
                    "episode_seed": 1, "episode_id": "e", "source_policy": "teacher",
                    "split": "train", "ply": ply, "stage": "early", "max_tile": 2,
                    "empty_count": 14, "crowded": False, "trace_rel": "x", "trace_sha256": "x",
                    "d4_canonical": list(d4(board)), "teacher_identity": {}}
        selected, report = _select([candidate(board_a, 0), candidate(board_b, 2)], 2,
                                   "train", _plan(), set())
        self.assertEqual(len(selected), 1)
        self.assertEqual(report["deficit"], 1)

    def test_three_phase_pool_is_capped_per_episode_and_reports_deficit(self):
        candidates = []
        for phase_index, stage in enumerate(("early", "middle", "late")):
            for index in range(25):
                candidates.append({"d4_canonical": [phase_index, index],
                                   "source_policy": "teacher", "episode_id": "one",
                                   "ply": phase_index * 100 + index * 5,
                                   "stage": stage})
        selected, report = _select(candidates, 60, "train", _plan(cap=20), set())
        self.assertLessEqual(len(selected), 20)
        self.assertEqual(report["actual"], len(selected))
        self.assertEqual(report["deficit"], 60 - len(selected))

    def test_flow_hits_feasible_source_and_phase_quotas(self):
        candidates = []
        policies = ("teacher", "official", "stock", "perturbed")
        stages = ("early", "middle", "late")
        index = 0
        for policy in policies:
            for stage in stages:
                count = 4 if stage == "late" else 3
                for offset in range(count):
                    candidates.append({"d4_canonical": [index], "source_policy": policy,
                                       "episode_id": f"{policy}-{offset}", "ply": offset * 10,
                                       "stage": stage, "max_tile": 1024})
                    index += 1
        selected, report = _select(candidates, 10, "train", _plan(), set())
        self.assertEqual(len(selected), 10)
        self.assertEqual(report["source_actual"], report["source_target"])
        self.assertEqual(report["stage_actual"], report["stage_target"])

    def test_dev_coverage_never_exceeds_small_target(self):
        candidates = []
        for index in range(20):
            candidates.append({"d4_canonical": [index], "source_policy": "teacher",
                               "episode_id": f"e{index}", "ply": index * 10,
                               "stage": "late", "max_tile": 1024})
        selected, report = _select(candidates, 10, "dev", _plan(), set())
        self.assertLessEqual(len(selected), 10)
        self.assertEqual(report["episodes"], len(selected))
        self.assertEqual(report["deficit"], 10 - len(selected))

    def test_cache_payload_tamper_is_rebuilt(self):
        class FakeTeacher:
            def __init__(self):
                self.calls = 0
            def values(self, board):
                self.calls += 1
                return {action: float(i) for i, action in enumerate(legal(board))}
        with tempfile.TemporaryDirectory() as temporary:
            labeler = _Labeler(Path(temporary), {}, 3, "dll")
            labeler.teacher = FakeTeacher()
            board = (2, 2, 0, 0) + (0,) * 12
            values, info = labeler.values(board)
            cache_path = Path(temporary) / "labels" / (info["cache_key"] + ".json")
            cached = json.loads(cache_path.read_text())
            cached["action_values"][next(iter(values))] += 100
            # Keep the old payload hash: this simulates a finite-value edit.
            cache_path.write_text(json.dumps(cached))
            labeler.values(board)
            self.assertEqual(labeler.teacher.calls, 2)

    def test_select_blocks_d4_duplicate_and_reserves_dev_first(self):
        board = (2, 2, 0, 0) + (0,) * 12
        rotated = tuple(board[r * 4 + c] for c in range(4) for r in range(3, -1, -1))

        def candidate(board, seed, policy, episode):
            return {"board": nested(board), "valid_moves": legal(board), "action_values": {a: float(i) for i, a in enumerate(legal(board))},
                    "action": legal(board)[0], "best_actions": [legal(board)[0]], "tie_epsilon": 0.0,
                    "episode_seed": seed, "episode_id": episode, "source_policy": policy,
                    "split": "dev", "ply": 0, "stage": "early", "max_tile": 2,
                    "empty_count": 14, "crowded": False, "trace_rel": "x", "trace_sha256": "x",
                    "d4_canonical": list(d4(board))}

        first = candidate(board, 1, "teacher", "e1")
        duplicate = candidate(rotated, 2, "official", "e2")
        dev, report = _select([first, duplicate], 2, "dev", _plan(), set())
        self.assertEqual(len(dev), 1)
        self.assertEqual(report["deficit"], 1)
        train, _ = _select([first], 1, "train", _plan(), {tuple(first["d4_canonical"])})
        self.assertEqual(train, [])

    def test_subset_is_deterministic_and_membership_preserved(self):
        rows = []
        for i in range(20):
            rows.append({"episode_seed": i, "ply": i, "episode_id": f"e{i}",
                         "source_policy": "teacher" if i % 2 else "stock",
                         "stage": "early" if i % 3 else "late"})
        a = _stratified_subset(rows, 8)
        b = _stratified_subset(copy.deepcopy(rows), 8)
        self.assertEqual(a, b)
        self.assertTrue({(r["episode_id"], r["ply"]) for r in a} <=
                        {(r["episode_id"], r["ply"]) for r in rows})
        self.assertEqual(len(_stratified_subset(rows, 100)), len(rows))

    def test_manifest_style_quota_recalculation_is_not_self_reported(self):
        from kev2048_release.prepared_data import _largest_remainder
        self.assertEqual(_largest_remainder(10, {"teacher": .4, "official": .2,
                                                 "stock": .2, "perturbed": .2},
                                            ("teacher", "official", "stock", "perturbed")),
                         {"teacher": 4, "official": 2, "stock": 2, "perturbed": 2})
        self.assertEqual(_largest_remainder(10, {"early": .3, "middle": .3, "late": .4},
                                            ("early", "middle", "late")),
                         {"early": 3, "middle": 3, "late": 4})

    def test_regret_priority_keeps_errors_and_regular_rows(self):
        rows = [{"ply": index * 10, "normalized_teacher_regret": .9 if index == 2 else .01,
                 "d4_canonical": [index], "max_tile": 512} for index in range(8)]
        ordered = _priority_group_rows(rows, 5, "stock")
        self.assertEqual(ordered[0]["ply"], 20)
        self.assertTrue(any(row["normalized_teacher_regret"] < .1 for row in ordered[:5]))
        self.assertEqual(len(ordered[:5]), 5)

    def test_stage_repair_one_for_one_preserves_source_and_cap(self):
        def row(episode, stage, ply, key):
            return {"episode_id": episode, "source_policy": "teacher", "stage": stage,
                    "ply": ply, "d4_canonical": [key], "normalized_teacher_regret": 0.0,
                    "max_tile": 512}
        selected = [row("e1", "early", 0, 1), row("e2", "early", 0, 2),
                    row("e2", "middle", 10, 3)]
        candidate = row("e3", "middle", 0, 4)
        selected_counts = __import__("collections").Counter({"e1": 1, "e2": 2})
        selected_plies = {"e1": [0], "e2": [0, 10], "e3": []}
        stage_actual = __import__("collections").Counter({"early": 2, "middle": 1, "late": 0})
        used = {(1,), (2,), (3,)}
        covered = {"e1", "e2"}
        swaps = _repair_stage_deficit(selected, [candidate],
                                      {"early": 1, "middle": 2, "late": 0}, stage_actual,
                                      selected_counts, selected_plies, used, covered, set(),
                                      _plan(), "train")
        self.assertEqual(swaps, 1)
        self.assertEqual(stage_actual["early"], 1)
        self.assertEqual(stage_actual["middle"], 2)
        self.assertEqual(len(selected), 3)
        self.assertEqual(selected_counts["e3"], 1)


if __name__ == "__main__":
    unittest.main()
