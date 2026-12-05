import unittest

from kev2048_release.game import Game, legal, slide
from kev2048_release.round11_takeover import (
    ARMS, aggregate_results, continuation, restore, snapshot,
)


class GreedyTeacher:
    def values(self, state):
        return {action: float(slide(state, action)[1]) for action in legal(state)}


class TakeoverTests(unittest.TestCase):
    def test_fork_restores_post_spawn_rng_without_mutating_original(self):
        original = Game.seeded(2711239100)
        for _ in range(24):
            original.step(legal(original.state)[0])
        saved = snapshot(original)
        fork = restore(saved)
        reference = restore(saved)
        action = legal(fork.state)[-1]
        self.assertEqual(fork.step(action), reference.step(action))
        self.assertEqual(snapshot(fork), snapshot(reference))
        self.assertEqual(snapshot(original), saved)
        self.assertNotEqual(snapshot(fork)["rng_sha256"], saved["rng_sha256"])

    def test_takeover_keeps_original_absolute_cap_and_replays_exactly(self):
        game = Game.seeded(2711239101)
        for _ in range(8):
            game.step(legal(game.state)[0])
        saved = snapshot(game)
        first = continuation(saved, 256, game.turn + 2, GreedyTeacher())
        second = continuation(saved, 256, game.turn + 2, GreedyTeacher())
        self.assertEqual(first, second)
        moves, result = first
        self.assertEqual(result["added_steps"], 2)
        self.assertEqual(result["absolute_turn"], game.turn + 2)
        self.assertEqual(result["stop"], "capped")
        self.assertEqual(moves[0]["rng_before_sha256"], saved["rng_sha256"])
        self.assertEqual(snapshot(game), saved)

    def test_reached_target_needs_no_additional_spawn(self):
        saved = snapshot(Game.seeded(11))
        moves, result = continuation(saved, 2, 5000, GreedyTeacher())
        self.assertEqual(moves, [])
        self.assertEqual(result["endpoint"], saved)
        self.assertTrue(result["success"])

    def test_denominator_only_includes_eligible_source_games(self):
        row = dict(arm=ARMS[0], seed=1, checkpoint_tile=64, model_success=False,
                   teacher_success=True, rescued=True,
                   teacher=dict(added_steps=12, max_tile=128, stop="diagnostic_target"))
        result = aggregate_results([row], [1, 2, 3])[ARMS[0]]["64-to-128"]
        self.assertEqual((result["source_games"], result["eligible_games"], result["ineligible_games"]),
                         (3, 1, 2))
        self.assertEqual((result["model_successes"], result["teacher_successes"], result["rescued"]),
                         (0, 1, 1))


if __name__ == "__main__":
    unittest.main()
