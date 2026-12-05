import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from kev2048_release.data import write
from kev2048_release.game import Game, legal
from kev2048_release.preparation import (Budget, RunLock, finish_episode,
    prepare_episode_directory, transition, verify_episode)
from kev2048_release.teacher import labels, pack, unpack


class PreparationTest(unittest.TestCase):
    def test_pack_and_bounds(self):
        board = (0, 2, 4, 1024) * 4
        self.assertEqual(unpack(pack(board)), board)
        for bad in ((1,) * 16, (3,) * 16, (65536,) * 16, (0,) * 15):
            with self.assertRaises(ValueError):
                pack(bad)

    def test_relative_ties(self):
        action, best, epsilon = labels(dict(up=100.0, down=99.5, left=0.0))
        self.assertEqual((action, best, epsilon), ("up", ["up", "down"], 1.0))
        self.assertEqual(labels(dict(left=12., right=12.))[1], ["left", "right"])
        with self.assertRaises(ValueError):
            labels(dict(up=float("nan"), down=1.0))

    def test_replay_and_expected_identity(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            game = Game.seeded(123)
            game.seed, game.cap = 123, 2
            moves = [transition(game, legal(game.state)[0]) for _ in range(2)]
            finish_episode(path, game, moves, dict(split="train", source_policy="teacher", cap=2), time.perf_counter())
            result, _ = verify_episode(path, dict(seed=123, split="train"))
            self.assertEqual(result["stop"], "capped")
            with self.assertRaisesRegex(ValueError, "identity"):
                verify_episode(path, dict(seed=124))
            with (path / "moves.jsonl").open("a") as stream:
                stream.write("{}\n")
            with self.assertRaisesRegex(ValueError, "digest"):
                verify_episode(path)

    def test_orphans_preserved_and_completed_refused(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            write(root / "plan.json", {})
            path = root / "episodes/train/teacher/123"
            path.mkdir(parents=True)
            (path / "moves.jsonl").write_text("unfinished")
            prepare_episode_directory(path)
            saved = list((root / "incomplete").glob("*/moves.jsonl"))
            self.assertEqual(len(saved), 1)
            self.assertEqual(saved[0].read_text(), "unfinished")
            self.assertEqual(list(path.iterdir()), [])
            write(path / "result.json", {})
            with self.assertRaises(ValueError):
                prepare_episode_directory(path)

    def test_lock_reentrant_and_cross_process_exclusive(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            code = "from pathlib import Path; from kev2048_release.preparation import RunLock; import sys\nwith RunLock(Path(sys.argv[1])): pass"
            with RunLock(root), RunLock(root):
                result = subprocess.run([sys.executable, "-c", code, str(root)], capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"Another process owns", result.stderr)
            result = subprocess.run([sys.executable, "-c", code, str(root)], capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_budget_recovery_and_exhaustion(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            state = dict(elapsed_seconds=1., calibration_seconds=0., sessions=[],
                         active=dict(phase="calibration", started_unix=time.time() - 5))
            write(root / "budget.json", state)
            with Budget(root, "collection", 10):
                pass
            recovered = json.loads((root / "budget.json").read_text())
            self.assertGreaterEqual(recovered["calibration_seconds"], 5.)
            self.assertTrue(recovered["sessions"][0]["interrupted"])
            self.assertNotIn("active", recovered)
            recovered["elapsed_seconds"] = 16 * 3600
            write(root / "budget.json", recovered)
            with self.assertRaisesRegex(RuntimeError, "exhausted"):
                with Budget(root, "collection", 10):
                    self.fail("Must not begin work after budget exhaustion")
            with RunLock(root):
                pass


if __name__ == "__main__":
    unittest.main()
