import importlib
import json
import math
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

from kev2048_release import artifacts, assets, device as device_mod, feature_cache, native
from kev2048_release.assets import BASE_DIGEST, FILES, ORIGINAL_DIGESTS, base_weight_path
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

            # Linux .so teacher build & library_info support
            linux_dir = root / "linux"
            linux_dir.mkdir()
            (linux_dir / "libteacher.so").write_bytes(b"linux-so")
            write(
                linux_dir / "manifest.json",
                {"library": "libteacher.so", "library_sha256": digest(linux_dir / "libteacher.so")},
            )
            lib_path, _ = library_info(linux_dir)
            self.assertEqual(lib_path, (linux_dir / "libteacher.so").resolve())

            out_linux = root / "build-linux"

            def fake_run_linux(cmd, cwd=None, **kwargs):
                (Path(cwd) / "libteacher.so").write_bytes(b"compiled-so")
                return subprocess.CompletedProcess(cmd, 0, stdout=b"ok\n", stderr=b"")

            with patch.object(build_teacher.sys, "platform", "linux"), \
                 patch.object(build_teacher.shutil, "which", return_value="/usr/bin/g++"), \
                 patch.object(build_teacher.subprocess, "check_output", side_effect=fake_check_output), \
                 patch.object(build_teacher.subprocess, "run", side_effect=fake_run_linux) as linux_run_mock:
                linux_manifest = build_teacher.build(source, out_linux)

            self.assertEqual(linux_manifest["platform"], "linux")
            self.assertEqual(linux_manifest["library"], "libteacher.so")
            self.assertEqual(linux_manifest["compiler"], "g++")
            self.assertNotIn("dll_sha256", linux_manifest)
            linux_cmd = linux_run_mock.call_args.args[0]
            self.assertIn("-shared", linux_cmd)
            self.assertIn("-ffp-contract=off", linux_cmd)
            self.assertIn("-std=c++17", linux_cmd)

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

    def test_single_shard_base_weight_compatibility_across_assets_and_workbench(self):
        import argparse

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "qwen-base"
            ckpt = root / "official-kev"
            base.mkdir()
            ckpt.mkdir()

            shard_bytes = b"fake-qwen-base-weights"
            shard = base / "model.safetensors-00001-of-00001.safetensors"
            shard.write_bytes(shard_bytes)
            shard_sha = digest(shard)
            self.assertEqual(base_weight_path(base), shard)

            legacy = base / "model.safetensors"
            legacy.write_bytes(b"legacy-weights")
            self.assertEqual(base_weight_path(base), legacy)
            legacy.unlink()

            empty_dir = root / "empty-base"
            empty_dir.mkdir()
            with self.assertRaises(FileNotFoundError):
                base_weight_path(empty_dir)

            # assets.fetch accepts model.safetensors-00001-of-00001.safetensors
            (ckpt / "head.pt").write_bytes(b"head")
            for name in FILES:
                (ckpt / name).write_bytes(name.encode("utf-8"))
            fake_orig = {name: digest(ckpt / name) for name in ("head.pt", "adapter_model.safetensors", "tokenizer.json")}

            def fake_snapshot(repo_id, **kwargs):
                return kwargs["local_dir"]

            with patch.object(assets, "BASE_DIGEST", shard_sha), \
                 patch.object(assets, "ORIGINAL_DIGESTS", fake_orig), \
                 patch.dict(sys.modules, {"huggingface_hub": types.SimpleNamespace(snapshot_download=fake_snapshot)}):
                fetched = assets.fetch(root)
            self.assertEqual(fetched["base"], str(base))

            # workbench/play_models.py verify_pins + ModelLibrary._assets_present / _lora_base_present
            for name, content in (("config.json", b"cfg"), ("tokenizer.json", b"tok"), ("tokenizer_config.json", b"tcfg")):
                (base / name).write_bytes(content)
            base_pins = {
                "model.safetensors": shard_sha,
                "config.json": digest(base / "config.json"),
                "tokenizer.json": digest(base / "tokenizer.json"),
                "tokenizer_config.json": digest(base / "tokenizer_config.json"),
            }
            play_models.verify_pins(base, base_pins)
            with patch.dict(play_models.BASE_PINS, base_pins, clear=True):
                lib = play_models.ModelLibrary(
                    argparse.Namespace(base=base, checkpoint=ckpt, device="cpu", teacher_preparation=None),
                    root / "runs",
                )
                self.assertTrue(lib._assets_present())
                self.assertTrue(lib._lora_base_present())

            # workbench/live.py verify_live_console_pins accepts single-shard filename
            ckpt_pins = {name: digest(ckpt / name) for name in FILES}
            self.assertIsNone(workbench_live.verify_live_console_pins(base, ckpt, base_pins, ckpt_pins))
            self.assertIn("model.safetensors", workbench_live.verify_live_console_pins(empty_dir, ckpt, base_pins, ckpt_pins))

    def test_v3_fork_guardrail_lora_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            run_dir = runs / "p15-rl-v3-fork-guardrail-20261204"
            ckpt = run_dir / "checkpoints" / "iter-004"
            ckpt.mkdir(parents=True)
            (run_dir / "audit.json").write_text(json.dumps({"passed": True, "final_test_seeds_used": 0}), encoding="utf-8")
            (ckpt / "head.pt").write_bytes(b"v3-head")
            (ckpt / "adapter_model.safetensors").write_bytes(b"v3-adapter")
            for name, content in (("adapter_config.json", b"ac"), ("tokenizer.json", b"tj"), ("tokenizer_config.json", b"tc")):
                (ckpt / name).write_bytes(content)
            hashes = {name: digest(ckpt / name) for name in ("head.pt", *FILES)}
            (run_dir / "checkpoints" / "manifest.json").write_text(
                json.dumps({"checkpoints": {"iter-004": {"hashes": hashes}}}),
                encoding="utf-8",
            )
            (run_dir / "rep150-summary.json").write_text(
                json.dumps({
                    "stats": {"V3_iter-004": {"n_games": 150, "mean_score": 4100.0}},
                    "cohorts": {"fresh50": {"n": 50, "cand_mean": 4200.0}},
                }),
                encoding="utf-8",
            )
            fake_ckpt_pins = {
                "adapter_config.json": hashes["adapter_config.json"],
                "tokenizer.json": hashes["tokenizer.json"],
                "tokenizer_config.json": hashes["tokenizer_config.json"],
            }
            with patch.dict(play_models.CHECKPOINT_PINS, fake_ckpt_pins):
                found = play_models.lora_candidate_models(runs)
            self.assertIn("v3-fork-guardrail-iter4", found)
            spec = found["v3-fork-guardrail-iter4"]
            self.assertEqual(spec["prompt_mode"], "native")
            self.assertEqual(spec["evaluation"]["latest"]["games"], 150)
            self.assertAlmostEqual(spec["evaluation"]["latest"]["mean_score"], 4100.0)

    def test_head_capacity_mps_helpers_and_cli_defaults(self):
        from kev2048_release.head_capacity import (
            continue30,
            online_rl_grpo,
            rl_grpo_v2,
            rl_replication_150,
            rl_v3_fork_guardrail,
        )

        # Device memory & RNG helpers
        device_mod.reset_peak_memory_stats("cpu")
        self.assertEqual(device_mod.peak_memory_gb("cpu"), 0.0)
        with patch.object(device_mod, "is_available", side_effect=lambda d: d in ("cpu", "mps")), \
             patch.object(torch.mps, "current_allocated_memory", return_value=2 * 1024**3, create=True), \
             patch.object(torch.mps, "driver_allocated_memory", return_value=3 * 1024**3, create=True):
            self.assertAlmostEqual(device_mod.peak_memory_gb("mps"), 3.0)
        rng_state = device_mod.get_rng_state()
        device_mod.set_rng_state(rng_state)

        with patch.object(device_mod, "is_available", side_effect=lambda d: d in ("cpu", "mps")), \
             patch.object(torch.mps, "recommended_max_memory", return_value=24 * 1024**3, create=True):
            self.assertEqual(rl_grpo_v2._critic_device("mps"), torch.device("mps"))
            env = continue30._collect_environment(device="mps")
            self.assertEqual(env["device"], "mps")
            self.assertIsNone(env["cuda_version"])
            self.assertFalse(env["numeric_settings"]["tf32_matmul"])

        self.assertTrue(device_mod.is_oom_error(RuntimeError("MPS backend out of memory")))
        self.assertTrue(device_mod.is_oom_error(RuntimeError("CUDA out of memory")))
        self.assertFalse(device_mod.is_oom_error(RuntimeError("boom")))

        from kev2048_release.artifacts import load_plan_seeds

        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            plan_obj = {
                "teacher_dir": "C:\\\\foreign\\\\teacher-build-v2",
                "teacher_manifest_sha256": "0" * 64,
                "implementation_sha256": {"game.py": "1" * 64},
                "seeds": {"final_test": [1, 2, 3]},
            }
            write(pdir / "plan.json", plan_obj)
            write(pdir / "plan-lock.json", {"plan_sha256": digest(pdir / "plan.json")})
            loaded = load_plan_seeds(pdir)
            self.assertEqual(loaded["seeds"]["final_test"], [1, 2, 3])
            write(pdir / "plan.json", {**plan_obj, "seeds": {"final_test": [1, 2, 4]}})
            with self.assertRaises(ValueError):
                load_plan_seeds(pdir)

        for mod in (online_rl_grpo, rl_grpo_v2, rl_replication_150, rl_v3_fork_guardrail):
            default_args = mod.build_arg_parser().parse_args(["--out", "runs/tmp"])
            self.assertEqual(default_args.device, "cuda")
            self.assertTrue(default_args.teacher_dir.endswith("teacher-build-v2"))
            self.assertFalse(default_args.amp_bf16)
            if mod is not rl_replication_150:
                self.assertEqual(default_args.grad_checkpointing, "auto")
            mps_args = mod.build_arg_parser().parse_args(
                ["--out", "runs/tmp", "--device", "mps", "--teacher-dir", ".cache/teacher-build-mac"]
            )
            self.assertEqual(mps_args.device, "mps")
            self.assertEqual(mps_args.teacher_dir, ".cache/teacher-build-mac")

    def test_apple_silicon_autocast_grad_ckpt_single_pass_and_workbench_mlx(self):
        import argparse
        import contextlib
        from kev2048_release import native
        from kev2048_release.game import Game

        self.assertIsInstance(device_mod.autocast_context("cpu", amp_bf16=False), contextlib.nullcontext)
        with self.assertRaises(ValueError):
            device_mod.autocast_context("cpu", amp_bf16=True)
        ctx = device_mod.autocast_context("mps", amp_bf16=True)
        self.assertEqual(ctx.fast_dtype, torch.bfloat16)

        self.assertTrue(device_mod.should_use_grad_checkpointing("cuda", "on", 8))
        self.assertFalse(device_mod.should_use_grad_checkpointing("cuda", "off", 16))
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertTrue(device_mod.should_use_grad_checkpointing("cuda", "auto", 8))
            self.assertEqual(device_mod.max_safe_microbatch("cuda", gradient_checkpointing=False), 16)
        with patch.object(torch.cuda, "is_available", return_value=True):
            for mem_bytes in (16 * 1024**3, int(15.5 * 1024**3)):
                with patch.object(torch.cuda, "get_device_properties", return_value=types.SimpleNamespace(total_memory=mem_bytes)):
                    self.assertFalse(device_mod.should_use_grad_checkpointing("cuda", "auto", 8))
                    self.assertTrue(device_mod.should_use_grad_checkpointing("cuda", "auto", 16))
                    self.assertEqual(device_mod.max_safe_microbatch("cuda", gradient_checkpointing=False), 8)
                    self.assertEqual(device_mod.max_safe_microbatch("cuda", gradient_checkpointing=True), 16)
            for mem_bytes in (8 * 1024**3, 12 * 1024**3):
                with patch.object(torch.cuda, "get_device_properties", return_value=types.SimpleNamespace(total_memory=mem_bytes)):
                    self.assertTrue(device_mod.should_use_grad_checkpointing("cuda", "auto", 8))
            for vram_gib in (24, 40):
                with patch.object(torch.cuda, "get_device_properties", return_value=types.SimpleNamespace(total_memory=vram_gib * 1024**3)):
                    self.assertFalse(device_mod.should_use_grad_checkpointing("cuda", "auto", 8))
                    self.assertFalse(device_mod.should_use_grad_checkpointing("cuda", "auto", 16))
                    self.assertTrue(device_mod.should_use_grad_checkpointing("cuda", "auto", 32))
                    self.assertEqual(device_mod.max_safe_microbatch("cuda", gradient_checkpointing=False), 16)
        self.assertTrue(device_mod.should_use_grad_checkpointing("mps", "on", 4))
        self.assertFalse(device_mod.should_use_grad_checkpointing("mps", "off", 16))
        with patch.object(torch.mps, "recommended_max_memory", return_value=24 * 1024**3, create=True):
            self.assertFalse(device_mod.should_use_grad_checkpointing("mps", "auto", 8))
            self.assertTrue(device_mod.should_use_grad_checkpointing("mps", "auto", 16))
        with patch.object(torch.mps, "recommended_max_memory", return_value=8 * 1024**3, create=True):
            self.assertTrue(device_mod.should_use_grad_checkpointing("mps", "auto", 8))

        self.assertEqual(device_mod.max_safe_microbatch("mps", gradient_checkpointing=False), 8)
        self.assertEqual(device_mod.max_safe_microbatch("mps", gradient_checkpointing=True), 16)

        # Single-pass helper uses _rows_hidden directly instead of 2-pass probs()
        class FakeSinglePassModel:
            def encode(self, tok, rec):
                return {
                    "ids": [1, 2, 3, 4],
                    "seg": [0, 1, 1, 1],
                    "pos": [0, 1, 2, 3],
                    "decide_idx": [3],
                    "opt_idx": [[1, 2]],
                }

            def _rows_hidden(self, layouts):
                self.last_layouts = layouts
                return [torch.zeros((len(layouts[0][0]), 4), dtype=torch.float32)]

            def head(self, h_d, h_k):
                return torch.tensor([0.0, math.log(3.0)], dtype=torch.float32)

        fake_m = FakeSinglePassModel()
        p = native._single_board_probs(None, fake_m, {"board": [[2, 0, 0, 0]] * 4, "valid_moves": ["up", "left"]})
        self.assertEqual(len(fake_m.last_layouts), 1)
        self.assertAlmostEqual(float(p[0]), 0.25, places=5)
        self.assertAlmostEqual(float(p[1]), 0.75, places=5)

        # Workbench ModelLibrary MLX LoRA dispatch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "qwen-base"
            ckpt = root / "official-kev"
            runs = root / "runs"
            run_dir = runs / "p15-rl-v3-fork-guardrail-20261204"
            v3_ckpt = run_dir / "checkpoints" / "iter-004"
            for d in (base, ckpt, v3_ckpt):
                d.mkdir(parents=True)

            (base / "model.safetensors-00001-of-00001.safetensors").write_bytes(b"base")
            for name, content in (("config.json", b"cfg"), ("tokenizer.json", b"tok"), ("tokenizer_config.json", b"tcfg")):
                (base / name).write_bytes(content)
            for name in ("head.pt", *FILES):
                (ckpt / name).write_bytes(name.encode("utf-8"))

            (run_dir / "audit.json").write_text(json.dumps({"passed": True, "final_test_seeds_used": 0}), encoding="utf-8")
            torch.save(
                {"base": str(base), "weights": "lora", "head_dim": 256, "temperature": 1.0, "head": {}, "extra": {}},
                v3_ckpt / "head.pt",
            )
            (v3_ckpt / "adapter_model.safetensors").write_bytes(b"v3-adapter")
            for name, content in (("adapter_config.json", b"ac"), ("tokenizer.json", b"tj"), ("tokenizer_config.json", b"tc")):
                (v3_ckpt / name).write_bytes(content)
            hashes = {name: digest(v3_ckpt / name) for name in ("head.pt", *FILES)}
            (run_dir / "checkpoints" / "manifest.json").write_text(
                json.dumps({"checkpoints": {"iter-004": {"hashes": hashes}}}),
                encoding="utf-8",
            )
            (run_dir / "rep150-summary.json").write_text(
                json.dumps({"stats": {"V3_iter-004": {"n_games": 150, "mean_score": 4821.52}}, "cohorts": {}}),
                encoding="utf-8",
            )

            base_pins = {
                "model.safetensors": digest(base / "model.safetensors-00001-of-00001.safetensors"),
                "config.json": digest(base / "config.json"),
                "tokenizer.json": digest(base / "tokenizer.json"),
                "tokenizer_config.json": digest(base / "tokenizer_config.json"),
            }
            fake_ckpt_pins = {
                "adapter_config.json": hashes["adapter_config.json"],
                "tokenizer.json": hashes["tokenizer.json"],
                "tokenizer_config.json": hashes["tokenizer_config.json"],
            }

            class FakeMLXModel:
                def probs(self, enc):
                    n = len(enc["valid_moves"])
                    return [torch.full((n,), 1.0 / n, dtype=torch.float32)]

            def fake_local_model(b, p, dev, *, backend="torch"):
                self.assertEqual(backend, "mlx")
                return "tok", FakeMLXModel(), None

            with patch.dict(play_models.BASE_PINS, base_pins, clear=True), \
                 patch.dict(play_models.CHECKPOINT_PINS, fake_ckpt_pins):
                lib = play_models.ModelLibrary(
                    argparse.Namespace(base=base, checkpoint=ckpt, device="mps", backend="auto", teacher_preparation=None),
                    runs,
                )
                with patch.object(device_mod, "resolve_inference_backend", return_value="mlx"), \
                     patch.object(native, "configure"), \
                     patch.object(native, "local_model", side_effect=fake_local_model), \
                     patch.object(native, "record", side_effect=lambda t, m, r: r):
                    decide_fn = lib.load(["v3-fork-guardrail-iter4"])
                    res = decide_fn([("v3-fork-guardrail-iter4", Game.seeded(202618))])
                self.assertIn("v3-fork-guardrail-iter4", lib.mlx_lora_models)
                self.assertAlmostEqual(sum(res["v3-fork-guardrail-iter4"]["probabilities"].values()), 1.0, places=5)

    def test_rl_trainers_force_fp32_for_greedy_val_and_blind_eval(self):
        import ast

        targets = [
            ("head_capacity/rl_v3_fork_guardrail.py", "run_v3", {"_evaluate_greedy_seeds": 3, "_run_v3_rep150": 1}),
            ("head_capacity/rl_grpo_v2.py", "run_p1_rl_v2", {"_evaluate_greedy_seeds": 3, "_run_150_replication": 1}),
            ("head_capacity/online_rl_grpo.py", "run_online_rl", {"_evaluate_greedy_cohort": 4}),
        ]
        src_root = Path(__file__).resolve().parents[1] / "src" / "kev2048_release"
        for rel_path, fn_name, expected_counts in targets:
            tree = ast.parse((src_root / rel_path).read_text(encoding="utf-8"))
            fn_node = next(
                node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == fn_name
            )
            seen = {name: 0 for name in expected_counts}
            for node in ast.walk(fn_node):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in expected_counts:
                    seen[node.func.id] += 1
                    amp_kw = next((kw for kw in node.keywords if kw.arg == "amp_bf16"), None)
                    self.assertIsNotNone(amp_kw, f"{rel_path}:{fn_name} call to {node.func.id} missing amp_bf16 keyword")
                    self.assertIsInstance(amp_kw.value, ast.Constant, f"{rel_path}:{fn_name} {node.func.id} amp_bf16 must be literal False")
                    self.assertIs(amp_kw.value.value, False, f"{rel_path}:{fn_name} {node.func.id} must force amp_bf16=False")
            self.assertEqual(seen, expected_counts, f"Unexpected eval call counts in {rel_path}:{fn_name}")


if __name__ == "__main__":
    unittest.main()
