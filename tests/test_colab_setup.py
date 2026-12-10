import ast
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from kev2048_release.head_capacity import rl_v3_fork_guardrail
import make_colab_bundle


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _create_fake_repo(root: Path) -> None:
    prep = root / "runs/preparation-20261123"
    prep.mkdir(parents=True, exist_ok=True)
    plan_file = prep / "plan.json"
    plan_file.write_text(json.dumps({"seeds": {"final_test": [1, 2, 3]}}), encoding="utf-8")
    (prep / "plan-lock.json").write_text(
        json.dumps({"plan_sha256": _sha256(plan_file)}),
        encoding="utf-8",
    )

    ckpt = root / make_colab_bundle.DEFAULT_INIT_CKPT
    ckpt.mkdir(parents=True, exist_ok=True)
    for fname in ("head.pt", "adapter_model.safetensors", "adapter_config.json", "tokenizer.json", "tokenizer_config.json"):
        (ckpt / fname).write_bytes(f"fake-{fname}".encode("utf-8"))

    res = root / make_colab_bundle.DEFAULT_RESERVOIR
    res.parent.mkdir(parents=True, exist_ok=True)
    res.write_text('{"seed": 1}\n', encoding="utf-8")

    champ_dir = root / make_colab_bundle.DEFAULT_CHAMP_REP150 / "moves"
    champ_dir.mkdir(parents=True, exist_ok=True)
    (champ_dir.parent / "episodes.jsonl").write_text('{"arm_label": "V3_iter-003"}\n', encoding="utf-8")
    (champ_dir / "seed_1.jsonl").write_text('{"step": 0}\n', encoding="utf-8")

    for hist_dir in make_colab_bundle.HISTORICAL_REP150_DIRS:
        d = root / hist_dir
        d.mkdir(parents=True, exist_ok=True)
        (d / "episodes.jsonl").write_text('{"seed": 1}\n', encoding="utf-8")


class ColabSetupTests(unittest.TestCase):
    def test_make_colab_bundle_roundtrip_and_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            _create_fake_repo(root)

            out_tar = root / ".local/test-bundle.tar.gz"
            info = make_colab_bundle.build_bundle(root=root, out=out_tar)
            self.assertTrue(out_tar.is_file())
            sha_file = Path(info["sha256_file"])
            self.assertTrue(sha_file.is_file())
            raw_sha = sha_file.read_bytes()
            self.assertNotIn(b"\r", raw_sha)
            self.assertTrue(raw_sha.endswith(b"\n"))

            verified = make_colab_bundle.verify_bundle(out_tar)
            self.assertTrue(verified["verified"])
            self.assertEqual(verified["file_count"], info["file_count"])
            self.assertEqual(verified["archive_sha256"], info["archive_sha256"])

            # Tampered archive fails verification against companion .sha256
            out_tar.write_bytes(out_tar.read_bytes() + b"corrupt")
            with self.assertRaises(ValueError):
                make_colab_bundle.verify_bundle(out_tar)

            # plan-lock mismatch fails build_bundle
            (root / "runs/preparation-20261123/plan.json").write_text('{"tampered": true}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "plan-lock"):
                make_colab_bundle.build_bundle(root=root, out=root / ".local/fail.tar.gz")

            # final_test path is refused
            _create_fake_repo(root)
            with self.assertRaisesRegex(ValueError, "final_test"):
                make_colab_bundle.build_bundle(
                    root=root,
                    out=root / ".local/fail2.tar.gz",
                    reservoir="runs/final_test_leak.jsonl",
                )

    def test_colab_notebook_structure_syntax_and_flags(self):
        nb_path = ROOT / "colab/kev2048_colab_train.ipynb"
        self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
        raw = nb_path.read_text(encoding="utf-8")
        nb = json.loads(raw)

        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 8)
        self.assertEqual(nb.get("metadata", {}).get("accelerator"), "GPU")

        # No local host paths leaked in notebook
        for bad in ("/Users/", "C:\\\\Users\\\\", "C:/Users/"):
            self.assertNotIn(bad, raw)

        # Verified V31_iter-003 hashes and pinned kev revision
        self.assertIn("eea18c1d45532e5c7f1d93d6259988fb6865561423b80aadf4e1ff9d2a7c97a9", raw)
        self.assertIn("a6aa552f8821291012e511a47458f5aa71516265936fe836f1c0945ba9535c2e", raw)
        self.assertIn("65b1e763943ace53fd3a4aae00d8d08dbd849772", raw)

        parser = rl_v3_fork_guardrail.build_arg_parser()
        valid_flags = {opt for action in parser._actions for opt in action.option_strings if opt.startswith("--")}

        code_sources: list[str] = []
        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell.get("source", []))
            code_sources.append(src)
            tree = ast.parse(src, filename=f"cell_{idx}")
            # Verify all CLI flags passed to rl_v3_fork_guardrail lists exist in parser
            for node in ast.walk(tree):
                if isinstance(node, ast.List):
                    str_vals = [
                        elt.value for elt in node.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    ]
                    if "kev2048_release.head_capacity.rl_v3_fork_guardrail" in str_vals:
                        for s in str_vals:
                            if s.startswith("--"):
                                self.assertIn(s, valid_flags, f"Unknown rl_v3_fork_guardrail flag in cell {idx}: {s}")

        combined = "\n".join(code_sources)
        self.assertIn('"V3_iter-003"', combined)
        self.assertIn("rsync", combined)
        self.assertNotIn("--amp-bf16", combined)


if __name__ == "__main__":
    unittest.main()
