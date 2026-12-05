import json
from pathlib import Path
import tempfile
import unittest

from kev2048_release.game import Game, legal
from kev2048_release.gameplay_episode import Episode


METADATA = dict(run_identity="run-1", arm="official", checkpoint_head_sha256="a" * 64,
                split="gameplay_dev")


def policy(game, choice=None):
    options = legal(game.state)
    action = choice or options[0]
    values = [0.7, *([0.3 / (len(options) - 1)] * (len(options) - 1))] if len(options) > 1 else [1.0]
    return action, dict(zip(options, values, strict=True))


class GameplayEpisodeTest(unittest.TestCase):
    def _episode(self, root, seed=11, cap=2, metadata=None):
        return Episode(Path(root) / "episode", seed, metadata or METADATA, cap=cap)

    def test_complete_continuous_and_resume_have_same_result(self):
        with tempfile.TemporaryDirectory() as folder:
            one = self._episode(Path(folder) / "one", cap=2)
            for _ in range(2):
                action, probs = policy(one.game)
                one.apply(action, probs, inference_seconds=.25, cache_hit=True)
            result_one = one.finish()
            two = self._episode(Path(folder) / "two", cap=2)
            action, probs = policy(two.game)
            two.apply(action, probs, inference_seconds=.25)
            resumed = Episode(Path(folder) / "two" / "episode", 11, METADATA, cap=2)
            action, probs = policy(resumed.game)
            resumed.apply(action, probs, inference_seconds=.5)
            result_two = resumed.finish()
            for key in ("seed", "cap", "turn", "score", "max_tile", "stop"):
                self.assertEqual(result_one[key], result_two[key])

    def test_incomplete_tail_is_backed_up_and_replayed(self):
        with tempfile.TemporaryDirectory() as folder:
            episode = self._episode(folder, cap=2)
            action, probs = policy(episode.game)
            episode.apply(action, probs)
            path = Path(folder) / "episode" / "moves.jsonl"
            with path.open("ab") as stream:
                stream.write(b'{"truncated":')
            resumed = self._episode(folder, cap=2)
            self.assertEqual(resumed.game.turn, 1)
            self.assertEqual(len(list((Path(folder) / "episode" / "incomplete").iterdir())), 1)
            action, probs = policy(resumed.game)
            resumed.apply(action, probs)
            self.assertEqual(resumed.finish()["stop"], "capped")

    def test_rejects_non_argmax_and_one_legal_move_is_allowed(self):
        with tempfile.TemporaryDirectory() as folder:
            episode = self._episode(folder, cap=1)
            options = legal(episode.game.state)
            action = options[-1]
            probabilities = dict(zip(options, [0.9] + [0.1 / (len(options) - 1)] * (len(options) - 1), strict=True))
            with self.assertRaisesRegex(ValueError, "argmax"):
                episode.apply(action, probabilities)
            episode = self._episode(Path(folder) / "one", seed=12, cap=1)
            episode.game.state = (0, 0, 0, 0, 32, 4, 16, 8, 4, 2, 32, 16, 16, 8, 16, 8)
            # A synthetic one-option state is still validated through the same
            # path; bypassing the seeded initial state is only for this edge.
            episode.game.turn = 0
            options = legal(episode.game.state)
            self.assertEqual(options, ["up"])
            action, probabilities = options[0], {options[0]: 1.0}
            episode.apply(action, probabilities)
            self.assertEqual(episode.finish()["stop"], "capped")

    def test_rejects_probability_above_one(self):
        with tempfile.TemporaryDirectory() as folder:
            episode = self._episode(folder, cap=1)
            options = legal(episode.game.state)
            probabilities = dict(zip(options, [1.1] + [0.0] * (len(options) - 1), strict=True))
            with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
                episode.apply(options[0], probabilities)

    def test_target_stop_and_finished_result_are_immutable(self):
        with tempfile.TemporaryDirectory() as folder:
            episode = self._episode(folder, cap=5)
            episode.game.state = (1024, 1024, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            options = legal(episode.game.state)
            episode.game.turn = 0
            action = "left"
            probabilities = dict(zip(options, [0.0, 1.0, 0.0], strict=True))
            episode.apply(action, probabilities)
            self.assertEqual(episode.finish()["stop"], "target")
            with self.assertRaises(ValueError):
                episode.apply(action, probabilities)
            self.assertEqual(episode.finish()["stop"], "target")

    def test_identity_and_completed_digest_tampering_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            episode = self._episode(folder, cap=1)
            action, probs = policy(episode.game)
            episode.apply(action, probs)
            episode.finish()
            moves_path = Path(folder) / "episode" / "moves.jsonl"
            with moves_path.open("ab") as stream:
                stream.write(b'{"partial":')
            before = moves_path.read_bytes()
            with self.assertRaisesRegex(ValueError, "digest"):
                self._episode(folder, cap=1)
            self.assertEqual(moves_path.read_bytes(), before)
            self.assertFalse((Path(folder) / "episode" / "incomplete").exists())
            moves_path.write_bytes(before[:-len(b'{"partial":')])
            identity_path = Path(folder) / "episode" / "identity.json"
            identity = json.loads(identity_path.read_text())
            identity["metadata"]["arm"] = "other"
            identity_path.write_text(json.dumps(identity))
            with self.assertRaisesRegex(ValueError, "identity"):
                self._episode(folder, cap=1)
            identity["metadata"]["arm"] = METADATA["arm"]
            identity_path.write_text(json.dumps(identity))
            with (Path(folder) / "episode" / "moves.jsonl").open("ab") as stream:
                stream.write(b"{}\n")
            with self.assertRaisesRegex(ValueError, "digest"):
                self._episode(folder, cap=1)


if __name__ == "__main__":
    unittest.main()
