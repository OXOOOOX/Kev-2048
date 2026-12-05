import unittest
from unittest.mock import patch
from pathlib import Path

from kev2048_release import improve


def screen(overall, early, middle, late_hit, loss=1.0):
    return {"R": overall, "weighted_teacher_loss": loss,
            "stages": {"early": {"mean_cost": early}, "middle": {"mean_cost": middle},
                       "late": {"best_rate": late_hit}}}


class ImprovementDecisionTests(unittest.TestCase):
    def test_exact_board_gate_and_independent_guards(self):
        baseline = screen(.20, .20, .24, .65)
        self.assertTrue(all(improve.gate(screen(.18, .20, .24, .62), baseline).values()))
        for key, scores in (("relative_cost_reduction", (.181, .20, .24, .62)),
                            ("early_cost", (.17, .201, .24, .62)),
                            ("middle_cost", (.17, .20, .241, .62)),
                            ("late_hit_floor", (.17, .20, .24, .619))):
            with self.subTest(key=key):
                self.assertEqual([k for k, passed in improve.gate(screen(*scores), baseline).items() if not passed], [key])

    def test_only_qualified_candidates_enter_the_ordered_selection(self):
        entries = [{"id": "blocked", "screen": screen(.12, .2, .2, .5), "eligible": False},
                   {"id": "b", "screen": screen(.15, .2, .2, .65, .9), "eligible": True},
                   {"id": "a", "screen": screen(.15, .2, .2, .65, .9), "eligible": True},
                   {"id": "c", "screen": screen(.15, .2, .2, .65, .8), "eligible": True}]
        result = improve.selection_record("run", entries, {})
        self.assertEqual(result["rank"], ["c", "a", "b"])
        self.assertEqual(result["candidate"], entries[-1])
        self.assertEqual(result["final_test_seeds_used"], 0)

    def test_lora_requires_no_qualifying_head_and_a_training_plateau(self):
        baseline = screen(.20, .20, .24, .65)
        head = dict(trial="a-optimization", changed_parameters=1, best_epoch=6,
                    best_train={"best_rate": .7}, screening=screen(.22, .22, .24, .65))
        history = [{"epoch": i, "train": {"teacher_loss": loss}}
                   for i, loss in enumerate([1.2, 1.0, .995, 1.00])]
        diagnostic = [{"optimization_checked": True}]
        with patch.object(improve, "read_json", return_value=history):
            blocked = improve.lora_decision(Path("."), [head], diagnostic, [{"eligible": True}], baseline)
            allowed = improve.lora_decision(Path("."), [head], diagnostic, [{"eligible": False}], baseline)
            history[-1]["train"]["teacher_loss"] = .97
            improving = improve.lora_decision(Path("."), [head], diagnostic, [{"eligible": False}], baseline)
        self.assertEqual(blocked["reason"], "qualified_head_available")
        self.assertTrue(allowed["start"])
        self.assertEqual(improving["reason"], "head_training_loss_still_improving")

    def test_diagnostic_uses_distinct_episodes_and_all_available_strata(self):
        rows = [{"episode_id": f"episode-{i}", "source_policy": source, "stage": stage}
                for i, source in enumerate(["official", "stock", "teacher"] * 4)
                for stage in ("early", "middle", "late")]
        first = improve.diagnostic_indices(rows, count=10)
        self.assertEqual(first, improve.diagnostic_indices(rows, count=10))
        selected = [rows[index] for index in first]
        self.assertEqual(len({row["episode_id"] for row in selected}), 10)
        self.assertEqual({row["stage"] for row in selected}, {"early", "middle", "late"})


if __name__ == "__main__":
    unittest.main()
