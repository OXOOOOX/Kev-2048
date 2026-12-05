"""Stage a verified official arm before invoking the existing gameplay runner."""

import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time

from . import gameplay
from .data import digest, write
from .gameplay_episode import Episode
from .preparation import Budget, ROOT, identity


PROVENANCE = "baseline-reuse.json"
ARM = "official"


def read_object(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def gate_environment(protocol):
    return {key: protocol["encoder"][key] for key in ("runtime", "kev_source")}


def baseline_identity(resolved):
    config = resolved["config"]
    return identity({
        "seeds": resolved["seeds"],
        "screening_seeds": resolved["screening_seeds"],
        "settings": {key: config[key] for key in (
            "schema_version", "device", "threads", "requested_batch_size",
            "feature_lru_size", "seed_group_size",
        )},
        "protocol": {key: resolved[key] for key in (
            "schema_version", "cap", "target_tile", "dtype", "temperature", "inference_policy",
        )},
        "frozen_files": resolved["frozen_files"],
        "official_files": resolved["checkpoint_files"][ARM],
        "implementation": resolved["implementation_sha256"],
        "runtime": resolved["runtime"],
    })


def encoder_environment(config):
    """Read the environment recorded by the gate without loading model weights."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from . import native
    import torch

    if not torch.cuda.is_available():
        return None
    gpu = torch.cuda.get_device_properties(config["device"])
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True, capture_output=True, text=True, timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return None
    if not driver or getattr(gpu, "uuid", None) is None:
        return None
    # The remaining thread and precision settings are set by native.configure.
    runtime = dict(
        device=config["device"], platform=platform.platform(), processor=platform.processor(),
        torch=torch.__version__, threads=config["threads"], interop_threads=1,
        deterministic=True, matmul_precision="highest", gpu=gpu.name,
        compute_capability=[gpu.major, gpu.minor], gpu_uuid=str(gpu.uuid),
        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), driver=sorted(set(driver)),
        matmul_tf32=False, cudnn_tf32=False,
        attention_kernels={name: getattr(torch.backends.cuda, name)() for name in (
            "flash_sdp_enabled", "math_sdp_enabled", "mem_efficient_sdp_enabled", "cudnn_sdp_enabled",
        )},
        cuda_env={name: os.environ.get(name) for name in (
            "CUBLAS_WORKSPACE_CONFIG", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "NVIDIA_TF32_OVERRIDE",
        )},
    )
    return dict(runtime=runtime, kev_source=[
        digest(inspect.getfile(obj)) for obj in (native.Checkpoint, native.to_record, native.rows_of)
    ])


def source_runs(out, baseline_from):
    if baseline_from is not None:
        return [baseline_from.resolve()]
    sources = []
    for parent in dict.fromkeys((out.parent, (ROOT / "runs").resolve())):
        if not parent.is_dir():
            continue
        for path in sorted(parent.iterdir()):
            if path.name.startswith(".") or not (path / "resolved-config.json").is_file():
                continue
            try:
                resolved = read_object(path / "resolved-config.json")
                status = read_object(path / "result.json").get("status")
            except (OSError, ValueError):
                continue
            if status == "completed" and "inference_policy" in resolved and "checkpoint_files" in resolved:
                sources.append(path.resolve())
    return list(dict.fromkeys(sources))


def read_source(source, signature):
    """Return a sealed, compatible report, or None for a different protocol."""
    old = read_object(source / "resolved-config.json")
    try:
        compatible = baseline_identity(old) == signature
    except (KeyError, TypeError):
        return None
    if not compatible:
        return None
    report_path = source / "result.json"
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    if not isinstance(report, dict) or report.get("status") != "completed":
        raise ValueError("The source evaluation must be completed before importing its baseline")
    plan = read_object(source / "inference-plan.json")
    if (old.get("identity") != identity({key: value for key, value in old.items() if key != "identity"})
            or report.get("identity") != old["identity"] or plan.get("identity") != old["identity"]
            or report.get("inference") != plan or report.get("total_completed_games") != 3 * len(old["seeds"])
            or report.get("final_test_seeds_used") != 0 or old.get("final_test_seeds_used") != 0
            or plan.get("mode") != "official_prefix_single" or plan.get("selected_batch_size") != 1
            or plan.get("requested_batch_size") != old["config"]["requested_batch_size"]
            or plan.get("shared_frozen_encoder") is not True):
        raise ValueError("Source report and inference plan do not match the sealed evaluation")
    encoder = plan["encoder"]
    if encoder["packages"] != old["runtime"]["packages"]:
        raise ValueError("Source encoder packages do not match the sealed evaluation")
    environment = gate_environment(plan)
    if (source / PROVENANCE).is_file() and read_provenance(source)["environment"] != environment:
        raise ValueError("Source baseline provenance does not match its inference gate")
    return old, report, environment, hashlib.sha256(report_bytes).hexdigest()


def stage_official(source, previous, target, stage, deadline):
    old, report, environment, report_sha = previous
    seeds = target["seeds"]
    records = report["results"][ARM]
    by_seed = {row["seed"]: row for row in records}
    if len(records) != len(seeds) or set(by_seed) != set(seeds):
        raise ValueError("Source report does not contain one official result per reserved seed")
    hashes = {key.replace("\\", "/"): value for key, value in report["episode_result_sha256"].items()}
    old_metadata = gameplay.episode_metadata(old, ARM)
    new_metadata = gameplay.episode_metadata(target, ARM)
    moves = {}
    with tempfile.TemporaryDirectory(prefix="baseline-", dir=stage) as folder:
        copied = Path(folder) / ARM
        for seed in seeds:
            gameplay.check_deadline(deadline)
            relative = Path(ARM) / str(seed)
            episode = copied / str(seed)
            episode.mkdir(parents=True)
            for name in ("identity.json", "result.json", "moves.jsonl"):
                shutil.copyfile(source / relative / name, episode / name)
            result_path = episode / "result.json"
            if digest(result_path) != hashes.get((relative / "result.json").as_posix()):
                raise ValueError(f"Official result checksum mismatch for seed {seed}")
            checked = Episode(episode, seed, old_metadata, cap=target["cap"]).completed
            if checked != by_seed[seed]:
                raise ValueError(f"Official report does not match the trajectory for seed {seed}")
            moves[str(seed)] = checked["moves_sha256"]
            identity_path = episode / "identity.json"
            write(identity_path, dict(read_object(identity_path), metadata=new_metadata))
            write(result_path, dict(checked, **new_metadata))
        copied.rename(stage / ARM)
    proof = dict(
        schema_version=1, identity=target["identity"], arm=ARM, reused_games=len(seeds),
        baseline_sha256=baseline_identity(target), source_run=str(source), source_identity=old["identity"],
        source_report_sha256=report_sha, environment=environment, moves_sha256=moves,
    )
    write(stage / PROVENANCE, proof)
    return proof


def initialize(config, out, sources, explicit, limit):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gameplay-", dir=out.parent) as directory:
        stage = Path(directory) / "run"
        stage.mkdir()
        with Budget(Path(config["preparation"]), "gameplay_baseline_reuse", limit) as budget:
            resolved, _, _ = gameplay.resolve_inputs(config, stage, resume=False)
            signature = baseline_identity(resolved)
            environment = None
            checked_environment = False
            errors = []
            for source in sources:
                gameplay.check_deadline(budget.deadline)
                try:
                    previous = read_source(source, signature)
                    if previous is None:
                        if explicit:
                            raise ValueError("Reserved seeds, official assets, runtime or settings differ")
                        continue
                    if not checked_environment:
                        environment = encoder_environment(config)
                        checked_environment = True
                    if environment != previous[2]:
                        if explicit:
                            raise ValueError("The CUDA environment or Kev encoder differs")
                        continue
                    proof = stage_official(source, previous, resolved, stage, budget.deadline)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    if explicit:
                        raise ValueError(f"Cannot reuse the official baseline from {source}: {error}") from error
                    errors.append(f"{source.name}: {error}")
                    continue
                gameplay.Events(stage).emit("baseline_reused", games=proof["reused_games"],
                    total=len(resolved["seeds"])*len(resolved["checkpoints"]), reused_games=proof["reused_games"])
                break
            else:
                if errors:
                    raise ValueError("No usable official baseline. " + "; ".join(errors))
            remaining = math.floor(budget.deadline-time.time())
            if remaining < 1:
                raise gameplay.BudgetStop("Gameplay budget expired while checking the baseline")
            if out.exists():
                raise FileExistsError(f"Gameplay output directory already exists: {out}")
            # Publish only after everything validates. Failure leaves the source and target untouched.
            stage.rename(out)
    return remaining


def read_provenance(out):
    proof = read_object(out / PROVENANCE)
    resolved = read_object(out / "resolved-config.json")
    moves = proof.get("moves_sha256")
    if (proof.get("schema_version") != 1 or proof.get("identity") != resolved["identity"]
            or proof.get("arm") != ARM or proof.get("reused_games") != len(resolved["seeds"])
            or proof.get("baseline_sha256") != baseline_identity(resolved)
            or not isinstance(proof.get("environment"), dict)
            or not isinstance(moves, dict) or set(moves) != {str(seed) for seed in resolved["seeds"]}):
        raise ValueError("Invalid official baseline provenance")
    for seed, sha in moves.items():
        result = read_object(out / ARM / seed / "result.json")
        if result.get("moves_sha256") != sha or not (out / ARM / seed / "moves.jsonl").is_file():
            raise ValueError(f"Imported official trajectory no longer matches provenance for seed {seed}")
    return proof


def run(config_path, out, resume=False, seconds=None, *, baseline_from=None, fresh_baseline=False):
    out = out.resolve()
    proof = None
    if resume:
        if (out / PROVENANCE).is_file():
            proof = read_provenance(out)
            saved_plan = out / "inference-plan.json"
            environment = (gate_environment(read_object(saved_plan)) if saved_plan.is_file()
                           else encoder_environment(gameplay.load_config(config_path)))
            if environment != proof["environment"]:
                raise ValueError("Imported baseline and candidate evaluation environments differ")
    elif not fresh_baseline:
        if out.exists():
            raise FileExistsError(f"Gameplay output directory already exists: {out}")
        sources = source_runs(out, baseline_from)
        if sources:
            config = gameplay.load_config(config_path)
            limit = config["max_runtime_seconds"] if seconds is None else seconds
            if type(limit) is not int or limit < 1:
                raise ValueError("Runtime seconds must be a positive integer")
            seconds = initialize(config, out, sources, baseline_from is not None, limit)
            resume = True
            if (out / PROVENANCE).is_file():
                proof = read_provenance(out)
    from .gameplay_completed import run as run_verified
    result = run_verified(config_path, out, resume, seconds)
    if proof is not None:
        if result.get("status") == "completed" and gate_environment(result["inference"]) != proof["environment"]:
            raise ValueError("Imported baseline does not match the completed comparison's inference gate")
        return dict(result, baseline_reused_games=proof["reused_games"])
    return result
