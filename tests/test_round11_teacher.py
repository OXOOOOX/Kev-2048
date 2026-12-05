from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kev2048_release import round11_teacher as extension
from kev2048_release.data import write


class ThirtyOpeningTests(unittest.TestCase):
    def test_the_fresh_cohort_requires_the_twenty_ordered_pairs(self):
        def episodes(arm):
            return [dict(seed=seed, score=100, max_tile=256 if arm == extension.ARMS[1] else 128,
                         turn=90, stop="terminal") for seed in extension.NEW_SEEDS]

        rows = {arm: episodes(arm) for arm in extension.ARMS}
        report = extension._cohort(rows, extension.NEW_SEEDS)
        self.assertEqual(report["paired"]["thresholds"]["256"]["candidate_only"], 20)
        rows[extension.ARMS[1]][0]["seed"] = extension.OLD_SEEDS[0]
        with self.assertRaisesRegex(ValueError, "paired opening"):
            extension._cohort(rows, extension.NEW_SEEDS)

    def test_missing_episode_in_a_published_run_does_not_restart_the_engine(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, out = root / "previous", root / "extension"
            (source / "gameplay").mkdir(parents=True)
            games = out / "gameplay"
            games.mkdir(parents=True)
            config = {k: str(root / k) for k in ("base", "official", "preparation")}
            source_config = dict(config=config, baseline=str(root / "mixed"), checkpoints={})
            write(source / "gameplay" / "resolved-config.json", source_config)
            resolved = dict(identity="locked", candidates=list(extension.ARMS), seeds=extension.NEW_SEEDS)
            write(games / "resolved-config.json", resolved)
            write(games / "inference-plan.json", {"identity": "locked"})
            write(games / "result.json", {"status": "completed"})
            incomplete = {extension.ARMS[0]: [{}] * 20, extension.ARMS[1]: [{}] * 19}
            with (patch.object(extension, "_inputs", return_value=(resolved, {}, {}, [], {})),
                  patch.object(extension.scale, "_validate_protocol"),
                  patch.object(extension.gameplay, "collect_results", return_value=incomplete),
                  patch.object(extension.scale, "_load_engine") as load):
                with self.assertRaisesRegex(ValueError, "missing one or more episodes"):
                    extension.run(source, out)
                load.assert_not_called()
