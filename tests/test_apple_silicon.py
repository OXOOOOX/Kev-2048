import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "workbench"))

import torch

from kev2048_release import artifacts, device as device_mod, feature_cache, native
from kev2048_release.assets import FILES
from kev2048_release.cli import cli_parser
from kev2048_release.data import digest, write
from kev2048_release.teacher import REVISION, library_info
import bench_training
import build_teacher
import live as workbench_live
import play_models


class AppleSiliconTests(unittest.TestCase):
    def tearDown(self):
        torch.use_deterministic_algorithms(True, warn_only=False)

    def test_device_normalization_and_availability_guards(self):
        self.assertEqual(device_mod.normalize_device("mps"), "mps")
        with self.assertRaises(ValueError):
            device_mod.normalize_device("tpu")

        with patch.object(device_mod, "is_available", side_effect=lambda d: d == "cpu"):
            self.assertEqual(device_mod.default_accelerator(), "cpu")
            self.assertEqual(device_mod.require_available("cpu"), "cpu")
            with self.assertRaisesRegex(RuntimeError, "Apple Silicon MPS unavailable"):
                device_mod.require_available("mps")
            with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                device_mod.require_available("cuda")

        with patch.object(device_mod, "is_available", side_effect=lambda d: d in ("cpu", "mps")):
            self.assertEqual(device_mod.default_accelerator(), "mps")
            self.assertEqual(device_mod.require_available("mps"), "mps")

    def test_sync_and_empty_cache_dispatch(self):
        with patch.object(torch.mps, "synchronize") as sync_mock, \
             patch.object(torch.mps, "empty_cache") as cache_mock:
            device_mod.sync("cpu")
            device_mod.empty_cache("cpu")
            sync_mock.assert_not_called()
            cache_mock.assert_not_called()

            device_mod.sync("mps")
            device_mod.empty_cache("mps")
            sync_mock.assert_called_once()
            cache_mock.assert_called_once()

    def test_configure_runtime_and_identity_separation(self):
        with patch.object(torch.mps, "manual_seed") as seed_mock, \
             patch.object(torch.mps, "recommended_max_memory", return_value=16 * 1024**3, create=True), \
             patch.object(device_mod, "is_available", side_effect=lambda d: d in ("cpu", "mps")):
            cfg = device_mod.configure_runtime("mps", threads=2, seed=1234)
            self.assertEqual(cfg, {"device": "mps", "deterministic": True, "deterministic_warn_only": True})
            seed_mock.assert_called_with(1234)
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())

            mps_id = device_mod.runtime_identity("mps")
            self.assertEqual(mps_id["device"], "mps")
            self.assertTrue(mps_id["deterministic_warn_only"])
            self.assertEqual(mps_id["mps_recommended_max_bytes"], 16 * 1024**3)

        cpu_cfg = device_mod.configure_runtime("cpu", threads=2, seed=1234)
        self.assertEqual(cpu_cfg, {"device": "cpu", "deterministic": True, "deterministic_warn_only": False})
        cpu_id = device_mod.runtime_identity("cpu")
        self.assertNotEqual(feature_cache._json_digest(mps_id), feature_cache._json_digest(cpu_id))
        self.assertIsInstance(device_mod.rss_bytes(), (int, type(None)))

    def test_resolve_inference_backend_and_cli_options(self):
        with patch.object(device_mod, "mlx_available", return_value=False):
            self.assertEqual(device_mod.resolve_inference_backend("mps", "auto"), "torch")
            with self.assertRaisesRegex(RuntimeError, "mlx-lm"):
                device_mod.resolve_inference_backend("mps", "mlx")
        with patch.object(device_mod, "mlx_available", return_value=True):
            self.assertEqual(device_mod.resolve_inference_backend("mps", "auto"), "mlx")
            self.assertEqual(device_mod.resolve_inference_backend("mps", "mlx"), "mlx")
            self.assertEqual(device_mod.resolve_inference_backend("cpu", "auto"), "torch")
            with self.assertRaisesRegex(RuntimeError, "--device mps"):
                device_mod.resolve_inference_backend("cpu", "mlx")

        parser = cli_parser()
        train_args = parser.parse_args(
            ["train", "--base", "b", "--checkpoint", "c", "--out", "o", "--device", "mps"]
        )
        self.assertEqual(train_args.device, "mps")
        play_args = parser.parse_args(
            ["play", "--base", "b", "--checkpoint", "c", "--out", "o", "--device", "mps", "--backend", "mlx", "--seed", "1"]
        )
        self.assertEqual((play_args.device, play_args.backend), ("mps", "mlx"))

    def test_local_model_mlx_offline_and_official_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "qwen-base"
            ckpt = root / "official-kev"
            base.mkdir()
            ckpt.mkdir()
            (base / "config.json").write_text("{}", encoding="utf-8")
            for name in FILES:
                (ckpt / name).write_text("{}", encoding="utf-8")
            torch.save(
                {"base": "qwen", "weights": "lora", "head_dim": 256, "head": {"w": torch.tensor([1.0])}},
                ckpt / "head.pt",
            )

            class FakeHead(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.w = torch.nn.Parameter(torch.zeros(1))
                    self.temperature = 0.7

                def forward(self, q, k):
                    return torch.zeros(k.shape[0])

            fake_mlx_instance = types.SimpleNamespace(
                head=FakeHead(),
                eval_called=False,
            )
            fake_mlx_instance.eval = lambda: setattr(fake_mlx_instance, "eval_called", True) or fake_mlx_instance
            fake_mlx_instance.probs = lambda rec: [torch.tensor([0.5, 0.5])]

            fake_kev_model = types.SimpleNamespace(
                load_tokenizer=MagicMock(return_value="TOK"),
                pad_id=MagicMock(return_value=0),
            )
            fake_kev_mlx = types.SimpleNamespace(
                load_base=MagicMock(return_value="MLX_LM"),
                merge_lora=MagicMock(return_value=1),
                MLXDecisionModel=MagicMock(return_value=fake_mlx_instance),
            )

            fake_meta = types.SimpleNamespace(weights="lora", head_dim=256, head={"w": torch.tensor([2.0])})
            fake_ck = types.SimpleNamespace(meta=fake_meta)

            with patch.object(device_mod, "is_available", return_value=True), \
                 patch.object(device_mod, "mlx_available", return_value=True), \
                 patch.object(native, "Checkpoint", return_value=fake_ck), \
                 patch.dict(sys.modules, {"kev.model": fake_kev_model, "kev.mlx_model": fake_kev_mlx}):
                tok, model, meta = native.local_model(base, ckpt, "mps", backend="mlx")

            self.assertEqual(tok, "TOK")
            self.assertEqual(meta.weights, fake_meta.weights)
            self.assertEqual(meta.head_dim, fake_meta.head_dim)
            fake_kev_mlx.load_base.assert_called_once_with(str(base.resolve()))
            fake_kev_mlx.merge_lora.assert_called_once_with("MLX_LM", str(ckpt.resolve()), 1.0)
            self.assertEqual(model.head.temperature, 1.0)
            self.assertFalse(model.head.training)
            self.assertTrue(model.eval_called)

            # official_features must work on MLXDecisionModel (which has no .training attribute)
            def fake_probs(_rec):
                q = torch.ones(4)
                k = torch.ones(2, 4)
                _ = model.head(q, k)
                return [torch.tensor([0.5, 0.5])]

            model.probs = fake_probs
            with patch.object(native, "record", return_value={"id": 1}):
                feats = artifacts.official_features(tok, model, [{"board": [], "valid_moves": ["up", "down"]}])
            self.assertEqual(len(feats), 1)
            self.assertEqual(feats[0][0].shape, (4,))
            self.assertEqual(feats[0][1].shape, (2, 4))

    def test_teacher_library_info_and_macos_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy_dir = root / "win"
            legacy_dir.mkdir()
            (legacy_dir / "teacher.dll").write_bytes(b"win-dll")
            write(legacy_dir / "manifest.json", {"dll_sha256": digest(legacy_dir / "teacher.dll")})
            lib_path, sha = library_info(legacy_dir)
            self.assertEqual(lib_path, (legacy_dir / "teacher.dll").resolve())
            self.assertEqual(sha, digest(legacy_dir / "teacher.dll"))

            mac_dir = root / "mac"
            mac_dir.mkdir()
            (mac_dir / "libteacher.dylib").write_bytes(b"mac-dylib")
            write(
                mac_dir / "manifest.json",
                {"library": "libteacher.dylib", "library_sha256": digest(mac_dir / "libteacher.dylib")},
            )
            lib_path, sha = library_info(mac_dir)
            self.assertEqual(lib_path, (mac_dir / "libteacher.dylib").resolve())

            for bad_name in ("../evil.dylib", "sub/libteacher.dylib", "teacher.txt", "."):
                with self.assertRaises(ValueError):
                    library_info(mac_dir, {"library": bad_name, "library_sha256": "abc"})

            source = root / "src-2048"
            source.mkdir()
            for fname in ("2048.cpp", "2048.h", "config.h", "platdefs.h", "LICENSE"):
                (source / fname).write_text("stub", encoding="utf-8")
            out = root / "build-mac"

            def fake_check_output(cmd, **kwargs):
                if "rev-parse" in cmd:
                    return REVISION + "\n"
                return ""

            def fake_run(cmd, cwd=None, **kwargs):
                (Path(cwd) / "libteacher.dylib").write_bytes(b"compiled-dylib")
                return subprocess.CompletedProcess(cmd, 0, stdout=b"ok\n", stderr=b"")

            with patch.object(build_teacher.sys, "platform", "darwin"), \
                 patch.object(build_teacher.shutil, "which", return_value="/usr/bin/clang++"), \
                 patch.object(build_teacher.subprocess, "check_output", side_effect=fake_check_output), \
                 patch.object(build_teacher.subprocess, "run", side_effect=fake_run) as run_mock:
                manifest = build_teacher.build(source, out)

            self.assertEqual(manifest["platform"], "darwin")
            self.assertEqual(manifest["library"], "libteacher.dylib")
            self.assertEqual(manifest["compiler"], "clang++")
            self.assertNotIn("dll_sha256", manifest)
            cmd = run_mock.call_args.args[0]
            self.assertIn("-dynamiclib", cmd)
            self.assertIn("-ffp-contract=off", cmd)
            self.assertIn("-std=c++17", cmd)

    def test_bench_training_mps_and_workbench_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "bench-mps"
            args = types.SimpleNamespace(
                preset="smoke",
                base=root / "base",
                checkpoint=root / "ckpt",
                data=root / "data",
                out=out,
                threads=2,
                repeats=1,
                accelerator="mps",
                dry_run=False,
            )

            cmds = list(bench_training.plan(args, accelerator="mps"))
            self.assertEqual([t["device"] for t, _ in cmds], ["cpu", "mps"])

            def fake_runner(argv, **kwargs):
                run_out = Path(argv[argv.index("--out") + 1])
                dev = argv[argv.index("--device") + 1]
                run_out.mkdir(parents=True, exist_ok=True)
                write(
                    run_out / "result.json",
                    {
                        "preset": "smoke",
                        "device": dev,
                        "dtype": "fp32",
                        "train": 8,
                        "dev": 8,
                        "fixture_manifest": {"train": {"sha256": "a"}, "dev": {"sha256": "b"}},
                        "initialization": "substitute_local_checkpoint",
                        "initial_head_sha256": "c" * 64,
                        "timing": {phase: 0.1 for phase in bench_training.PHASES},
                    },
                )
                return subprocess.CompletedProcess(argv, 0)

            ticks = iter([0.0, 2.0, 2.0, 3.0])
            rc = bench_training.benchmark(args, runner=fake_runner, clock=lambda: next(ticks))
            self.assertEqual(rc, 0)
            report = json.loads((out / "benchmark.json").read_text(encoding="utf-8"))
            self.assertEqual(report["accelerator"], "mps")
            self.assertAlmostEqual(report["wall_speedup_cpu_over_mps"], 2.0)

            metrics = workbench_live.safe_metrics({"wall_speedup_cpu_over_mps": 2.0})
            self.assertEqual(metrics["wall_speedup_cpu_over_mps"], 2.0)
            timings = workbench_live.safe_timing({"median_wall_seconds": {"cpu": 2.0, "mps": 1.0}})
            self.assertEqual(timings["mps_median_wall_seconds"], 1.0)

            # Workbench teacher_setup accepts libteacher.dylib manifests
            prep = root / "prep"
            tdir = root / "teacher-mac"
            prep.mkdir()
            tdir.mkdir()
            (tdir / "libteacher.dylib").write_bytes(b"dylib")
            write(tdir / "manifest.json", {"library": "libteacher.dylib", "library_sha256": digest(tdir / "libteacher.dylib")})
            write(prep / "calibration.json", {
                "passed": True,
                "selected_depth": 3,
                "teacher_manifest_sha256": "m" * 64,
                "depths": [{"depth": 3, "passed": True, "completed": 100, "successes": 96}],
            })
            fake_plan = {
                "teacher_dir": str(tdir),
                "teacher_manifest_sha256": "m" * 64,
                "teacher_games": 100,
                "teacher_required_successes": 95,
            }
            with patch.object(play_models, "load_plan", return_value=fake_plan):
                found = play_models.teacher_setup(root, prep)
            self.assertEqual(found, (tdir, 3))


if __name__ == "__main__":
    unittest.main()
