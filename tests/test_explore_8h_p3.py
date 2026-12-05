"""Unit tests for Phase 3 8-hour exploration: seed disjointness, SAFE_LABELs, and clean imports."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import unittest

from kev2048_release.head_capacity.explore_8h import GAMEPLAY_SCREEN_SEEDS, safe_trial_label
from kev2048_release.head_capacity.explore_8h_p3 import (
    CONFIRM_ARMS,
    CONFIRM_SEEDS,
    REPLICATION_CONFIGS,
    REP_TRIAL_ID,
    SECOND_TRAIN_SEED,
)


class TestExplore8hPhase3(unittest.TestCase):
    def test_no_direct_preparation_or_experiment_imports(self):
        src = Path("src/kev2048_release/head_capacity/explore_8h_p3.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertNotIn("preparation", mod)
                self.assertNotIn("experiment", mod)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("preparation", alias.name)
                    self.assertNotIn("experiment", alias.name)

    def test_confirm30_seeds_disjoint_from_screen_and_sealed_final_test(self):
        self.assertEqual(len(CONFIRM_SEEDS), 30)
        self.assertEqual(len(set(CONFIRM_SEEDS)), 30)
        self.assertEqual(set(CONFIRM_SEEDS) & set(GAMEPLAY_SCREEN_SEEDS), set())
        plan = json.loads(Path("runs/preparation-20261123/plan.json").read_text(encoding="utf-8"))
        final_test_seeds = set(plan["seeds"]["final_test"])
        self.assertEqual(len(final_test_seeds), 500)
        self.assertEqual(set(CONFIRM_SEEDS) & final_test_seeds, set())

    def test_labels_and_second_seed_distinct(self):
        self.assertEqual(SECOND_TRAIN_SEED, 96730101)
        safe_re = re.compile(r"^[\w -]{1,80}$")
        self.assertRegex(REP_TRIAL_ID, safe_re)
        for k, cfg in REPLICATION_CONFIGS.items():
            self.assertIn(k, CONFIRM_ARMS)
            self.assertRegex(safe_trial_label(cfg["arm"], REP_TRIAL_ID, SECOND_TRAIN_SEED), safe_re)
            self.assertRegex(f"confirm30_{k}", safe_re)


if __name__ == "__main__":
    unittest.main()
