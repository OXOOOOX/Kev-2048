"""Exercise teacher partitioning and exact stage allocation without collection."""

from pathlib import Path
import unittest

from kev2048_release import round10_data as data


class Round10DataTests(unittest.TestCase):
    def test_teacher_tasks_use_only_the_two_new_partitions(self):
        out = Path("round10-data")
        plan = dict(teacher_dir="qualified-teacher", teacher_depth=3, cap=5000, perturb_probability=0,
                    train_reused_seeds=[1, 2], train_new_seeds=[3, 4], panel_seeds=[8], gameplay_seeds=[9])
        tasks = data._collection_tasks(out, plan, 200)
        self.assertEqual([(task[3], task[4], task[5], task[8]) for task in tasks],
                         [(3, "train", "teacher", 0), (4, "train", "teacher", 0), (8, "dev", "teacher", 0)])
        self.assertTrue(all(Path(task[2]).is_relative_to(out) for task in tasks))

    def test_exact_stage_quota_keeps_all_games_and_caps_every_game(self):
        candidates = {
            1: ({}, dict(early=[0, 5, 10], middle=[], late=[20, 25])),
            2: ({}, dict(early=[0], middle=[10, 15], late=[25, 30])),
            3: ({}, dict(early=[], middle=[0, 5], late=[15, 20, 25])),
        }
        self.assertIsNone(data._quota(candidates, dict(early=3, middle=3, late=4), 3))
        target = dict(early=3, middle=3, late=3)
        actual = data._quota(candidates, target, 3)
        self.assertEqual({stage: sum(actual[seed, stage] for seed in candidates) for stage in data.STAGES}, target)
        self.assertEqual([sum(actual[seed, stage] for stage in data.STAGES) for seed in candidates], [3, 3, 3])
