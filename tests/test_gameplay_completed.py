import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from kev2048_release import gameplay_completed
from kev2048_release.data import digest
from kev2048_release.gameplay_metrics import summarize


class CompletedGameplayTests(unittest.TestCase):
    def test_persisted_roundtrip_and_tampering(self):
        results = {arm: [dict(seed=s, score=100+s, max_tile=256, turn=20, stop="terminal")
                         for s in range(100)]
                   for arm in ("official", "candidate-a", "candidate-b")}
        resolved = dict(identity="run", seeds=list(range(100)), checkpoints=dict.fromkeys(results))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            hashes = {}
            for arm, rows in results.items():
                for row in rows:
                    path = out / arm / str(row["seed"]) / "result.json"
                    path.parent.mkdir(parents=True)
                    path.write_text(json.dumps(row), encoding="utf-8")
                    hashes[str(path.relative_to(out))] = digest(path)
            protocol = dict(identity="run")
            report = dict(identity="run", results=results, inference=protocol,
                          episode_result_sha256=hashes, summary=summarize(results),
                          total_completed_games=300, final_test_seeds_used=0)
            persisted = json.loads(json.dumps(report))
            original = copy.deepcopy(persisted)
            gameplay_completed.validate(out, resolved, protocol, results, persisted)
            self.assertEqual(persisted, original)
            for field, value in (("summary", {}), ("episode_result_sha256", {}),
                                 ("identity", "other"), ("final_test_seeds_used", 1)):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    gameplay_completed.validate(out, resolved, protocol,
                                                results, dict(persisted, **{field: value}))
            for incomplete in ({"official": results["official"]},
                               dict(results, official=results["official"][:-1])):
                with self.assertRaises(ValueError):
                    gameplay_completed.validate(out, resolved, protocol, incomplete, persisted)

    def test_unfinished_resume_and_new_run_delegate_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "result.json").write_text('{"status":"budget_stopped"}', encoding="utf-8")
            with patch.object(gameplay_completed.gameplay, "run", return_value={"sentinel": 1}) as runner:
                self.assertEqual(gameplay_completed.run("config", out, True, 30), {"sentinel": 1})
                runner.assert_called_once_with("config", out.resolve(), True, 30)
            with patch.object(gameplay_completed.gameplay, "run", return_value={"sentinel": 2}) as runner:
                self.assertEqual(gameplay_completed.run("config", out, False, 40), {"sentinel": 2})
                runner.assert_called_once_with("config", out.resolve(), False, 40)


if __name__ == "__main__":
    unittest.main()
