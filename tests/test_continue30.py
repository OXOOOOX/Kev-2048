"""Targeted unit tests for continue30 fixed-endpoint continuation invariants."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

from kev2048_release import round21_lora_fit as fit
from kev2048_release.artifacts import identity
from kev2048_release.head_capacity.continue30 import (
    NEW_UPDATES_PER_ARM,
    PARENT_GLOBAL_STEP,
    TARGET_GLOBAL_STEP,
    _rng_state_summary,
)
from kev2048_release.head_capacity.decisions import lr_multiplier
from kev2048_release.head_capacity.watch import make_trial_label


class TestContinue30Invariants(unittest.TestCase):
    def test_no_direct_preparation_or_experiment_imports(self):
        src = Path("src/kev2048_release/head_capacity/continue30.py").read_text(encoding="utf-8")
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

    def test_continuous_global_lr_schedule_18751_to_37500(self):
        m_last = lr_multiplier(PARENT_GLOBAL_STEP)
        m_first_new = lr_multiplier(PARENT_GLOBAL_STEP + 1)
        m_final = lr_multiplier(TARGET_GLOBAL_STEP)
        self.assertEqual(TARGET_GLOBAL_STEP - PARENT_GLOBAL_STEP, NEW_UPDATES_PER_ARM)
        self.assertLess(m_first_new, m_last)
        self.assertAlmostEqual(2e-5 * m_final, 3.6514837167e-6, places=10)
        self.assertAlmostEqual(2e-6 * m_final, 3.6514837167e-7, places=11)

    def test_epoch16_order_matches_plan(self):
        seq16 = fit.order(20000, 96730100, 16)
        self.assertEqual(
            identity(seq16),
            "7596ede22e53bf34b9b36d17c01faa3dacba101c027d484ca7dde71981b9dd0a",
        )
        self.assertEqual(
            seq16[:16],
            [7800, 2094, 9353, 5191, 10010, 12126, 498, 4318, 13137, 15351, 14388, 17981, 3753, 7563, 17892, 1477],
        )

    def test_trial_label_safe_for_workbench(self):
        import re

        safe_label = re.compile(r"^[\w -]{1,80}$")
        for arm in ("H0", "U1"):
            lbl = make_trial_label(arm, 20000, 96730100)
            self.assertRegex(lbl, safe_label)

    def test_rng_fingerprint_deterministic(self):
        import random
        import numpy as np
        import torch

        py = random.getstate()
        np_s = np.random.get_state()
        cpu = torch.random.get_rng_state()
        a = _rng_state_summary(py, np_s, cpu, None)
        b = _rng_state_summary(py, np_s, cpu, None)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
