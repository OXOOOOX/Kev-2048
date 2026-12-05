"""One new head on the same 30 openings, reusing the sealed teacher-head games."""

from pathlib import Path

from . import experiment, gameplay, gameplay_baseline, improve, improve_gameplay, round7_games as scale
from .assets import FILES
from .data import digest, read
from .gameplay_episode import Episode
from .preparation import RunLock, identity, load_plan
from .staged_gameplay import canonical, read_object


ARM = "onpolicy-4000-kl0"
CONTROL = "teacher-4000-kl0"
OLD_SEEDS = list(range(2711239100, 2711239110))
NEW_SEEDS = list(range(2711239110, 2711239130))
SEEDS = OLD_SEEDS + NEW_SEEDS


def _self_identity(value):
    return identity({key: item for key, item in value.items() if key != "identity"})


def references(training):
    """Audit only the reused teacher arm; never load or rerun either old model."""
    old_root = Path(training["baseline_run"]).resolve()
    new_root = Path(training["reference_gameplay_run"]).resolve()
    archive = read_object(old_root / "result.json")
    old_training = read_object(old_root / "resolved-config.json")
    extension = read_object(new_root / "result.json")
    proof = read_object(new_root / "verification.json")
    files = {}
    if (archive.get("status") != "completed" or archive["final_test_seeds_used"] != 0
            or old_training["identity"] != _self_identity(old_training)
            or archive["identity"] != old_training["identity"] or old_training["config"] != training["config"]
            or extension.get("status") != "completed" or extension["final_test_seeds_used"] != 0):
        raise ValueError("Expected the completed teacher training and thirty-game extension")
    for path in (old_root / "result.json", new_root / "result.json", new_root / "verification.json"):
        scale._pin(files, path)
    scale._pin(files, old_root / "resolved-config.json", archive["artifacts"]["resolved-config.json"])
    scale._pin(files, new_root / "result.json", proof["evidence_sha256"]["result.json"])
    rows, result_hashes, old, reference = [], {}, None, None
    for root, seeds in ((old_root, OLD_SEEDS), (new_root, NEW_SEEDS)):
        folder = root / "gameplay"
        resolved = read_object(folder / "resolved-config.json")
        report = read_object(folder / "result.json")
        protocol = read_object(folder / "inference-plan.json")
        if (resolved["identity"] != _self_identity(resolved) or resolved["seeds"] != seeds
                or report.get("status") != "completed" or report["identity"] != resolved["identity"]
                or report["inference"] != protocol or resolved["final_test_seeds_used"] != 0
                or report["final_test_seeds_used"] != 0 or resolved["cap"] != 5000
                or resolved["target_tile"] != 2048 or resolved["dtype"] != "fp32" or resolved["temperature"] != 1.0):
            raise ValueError("Reused control gameplay has inconsistent identity, seeds or protocol")
        if old is None:
            old, reference = resolved, protocol
        elif (resolved["source_gameplay_identity"] != old["identity"]
              or resolved["checkpoint_files"][CONTROL] != old["checkpoint_files"][CONTROL]
              or resolved["checkpoints"][CONTROL] != old["checkpoints"][CONTROL]):
            raise ValueError("Both reused batches must use the identical teacher checkpoint")
        scale._validate_protocol(protocol, resolved, reference)
        for name in ("resolved-config.json", "result.json", "inference-plan.json"):
            expected = (archive["artifacts"]["gameplay/" + name] if root == old_root
                        else proof["evidence_sha256"].get("gameplay/" + name))
            scale._pin(files, folder / name, expected)
        if digest(folder / "result.json") != extension[
                "initial_gameplay_sha256" if root == old_root else "new_gameplay_sha256"]:
            raise ValueError("The reused batch differs from the sealed thirty-game result")
        expected_rows = report["results"][CONTROL]
        if [row["seed"] for row in expected_rows] != seeds:
            raise ValueError("Reference requires the exact ordered paired seeds")
        for seed, expected_row in zip(seeds, expected_rows, strict=True):
            path = folder / CONTROL / str(seed)
            for name in ("identity.json", "result.json", "moves.jsonl"):
                expected = archive["artifacts"][f"gameplay/{CONTROL}/{seed}/{name}"] if root == old_root else None
                scale._pin(files, path / name, expected)
            scale._pin(files, path / "result.json", report["episode_sha256"][CONTROL][str(seed)])
            checked = Episode(path, seed, gameplay.episode_metadata(resolved, CONTROL), cap=5000).completed
            if checked != expected_row:
                raise ValueError("Reference teacher result differs from its complete seeded replay")
            rows.append(checked)
            result_hashes[str(seed)] = digest(path / "result.json")
    for name, sha in old["checkpoint_files"][CONTROL].items():
        scale._pin(files, Path(old["checkpoints"][CONTROL]) / name, sha)
    return old_training, old, reference, rows, files, result_hashes


def _resolve_inputs(out, training, candidate, game_dir):
    if (training["identity"] != _self_identity(training) or training["arm"] != ARM
            or training["game_seeds"] != SEEDS or candidate["id"] != ARM
            or read_object(out / "resolved-config.json") != training):
        raise ValueError("Candidate and fixed thirty seeds must match the locked Round 12 identity")
    prior, old, reference, reused, files, reused_hashes = references(training)
    config = training["config"]
    settings = improve_gameplay._settings(config, old["config"])
    plan = load_plan(Path(config["preparation"]))
    if (len(set(plan["seeds"]["final_test"])) != 500 or set(SEEDS).intersection(
            seed for group in plan["seeds"].values() for seed in group)
            or identity(plan["seeds"]["final_test"]) != old["final_seed_list_sha256"]):
        raise ValueError("Round 12 gameplay seeds overlap a reserved pool")
    snapshot, frozen = experiment.frozen_identity(Path(settings["base"]), Path(settings["official"]))
    frozen["checkpoint/head.pt"] = digest(Path(settings["official"]) / "head.pt")
    if frozen != prior["frozen_files"]:
        raise ValueError("The official initialization or frozen encoder changed")
    official = {name: frozen["checkpoint/" + name] for name in ("head.pt", *FILES)}
    checkpoint, predictions, hashes = improve_gameplay._candidate_files(out, candidate, official)
    trial_path = Path(candidate["trial_result"]).resolve()
    if (not trial_path.is_relative_to(out) or any(path.is_relative_to(game_dir)
            for path in (checkpoint, predictions, trial_path))):
        raise ValueError("Gameplay must be separate from its training artifacts")
    scale._pin(files, trial_path, candidate["trial_result_sha256"])
    trial = read_object(trial_path)
    if (candidate["training_kind"] != "head" or candidate["train_rows"] != 4000
            or trial["status"] != "completed" or trial["identity"] != training["identity"]
            or trial["arm"] != ARM
            or trial["train_rows"] != 4000 or trial["dev_rows"] != 2000
            or trial["best_epoch"] != candidate["best_epoch"] or trial["checkpoint_files"] != hashes
            or trial["hyperparameters"] != training["training_recipe"]
            or trial["hyperparameters"] != prior["training_recipe"]
            or trial["initial_head_sha256"] != prior["initial_head_sha256"]
            or trial["artifacts"]["dev-predictions.json"] != candidate["predictions_sha256"]):
        raise ValueError("Candidate training recipe, selected epoch or checkpoint evidence differs")
    for name, sha in hashes.items():
        scale._pin(files, checkpoint / name, sha)
    scale._pin(files, predictions, candidate["predictions_sha256"])
    scale._pin(files, trial_path.parent / "history.json", trial["artifacts"]["history.json"])
    scale._pin(files, out / "resolved-config.json")
    for name, sha in training.get("implementation_sha256", {}).items():
        scale._pin(files, Path(__file__).with_name(name), sha)
    manifest = out / "candidate.json"
    if manifest.is_file():
        if read_object(manifest) != dict(identity=training["identity"], candidate=candidate, final_test_seeds_used=0):
            raise ValueError("Published candidate manifest differs from the supplied selection")
        scale._pin(files, manifest)
    dev = Path(config["data"]) / "dev.jsonl"
    for path in (Path(config["preparation"]) / "plan.json", Path(config["preparation"]) / "plan-lock.json", dev):
        scale._pin(files, path, old["inputs_sha256"].get(str(path.resolve())))
    boards = read(dev)
    indices = sorted(set(experiment.stratified_indices(boards, 32) + experiment.stratified_indices(boards, 128)))
    if len(boards) != 2000 or indices != reference["probe_indices"] or identity([boards[i] for i in indices]) != reference["probe_sha256"]:
        raise ValueError("Expected the original locked 128-probe FP32 comparison")
    for name in ("round12_games.py", "round7_games.py", "improve_gameplay.py", "staged_gameplay.py",
                 "gameplay.py", "gameplay_episode.py", "gameplay_baseline.py", "gameplay_metrics.py",
                 "experiment.py", "feature_cache.py", "native.py", "game.py", "preparation.py", "data.py"):
        path = Path(__file__).with_name(name).resolve()
        scale._pin(files, path, old["inputs_sha256"].get(str(path)))
    resolved = dict(schema_version=1, config=settings, seeds=SEEDS, screening_seeds=SEEDS,
                    candidates=[ARM], checkpoints={ARM: str(checkpoint)}, checkpoint_files={ARM: hashes},
                    predictions={ARM: str(predictions)}, candidate=candidate, training_identity=training["identity"],
                    trial_arm_label=trial["arm"], reference_arm=CONTROL, reference_episode_sha256=reused_hashes,
                    reference_environment=gameplay_baseline.gate_environment(reference), inputs_sha256=files,
                    cap=5000, target_tile=2048, dtype="fp32", temperature=1.0,
                    final_seed_list_sha256=old["final_seed_list_sha256"], final_test_seeds_used=0,
                    fresh_games=30, reference_games_reused=30, adaptive_screening=False)
    resolved["identity"] = identity(resolved)
    lock = game_dir / "resolved-config.json"
    if not lock.exists() and any(p.name not in {"run.lock", "status.json", "progress.jsonl"} for p in game_dir.iterdir()):
        raise ValueError("Gameplay files exist without a locked identity")
    improve.lock_json(lock, resolved)
    return resolved, snapshot, reference, boards, reused


def _conversion(rows, lower, upper):
    eligible = [row for row in rows if row["max_tile"] >= lower]
    successes = [row for row in eligible if row["max_tile"] >= upper]
    return dict(eligible_games=len(eligible), successes=len(successes), failures=len(eligible)-len(successes),
                rate=len(successes)/len(eligible) if eligible else None,
                eligible_seeds=[row["seed"] for row in eligible], success_seeds=[row["seed"] for row in successes])


def cohort(reference, candidate, seeds):
    groups = {CONTROL: reference, ARM: candidate}
    if any([row["seed"] for row in rows] != seeds for rows in groups.values()):
        raise ValueError("Both arms must contain every requested seed in order")
    metrics = {arm: dict(scale._observations(rows), n64=sum(row["max_tile"] >= 64 for row in rows),
                        conversions={f"{lo}-to-{hi}": _conversion(rows, lo, hi) for lo, hi in ((64, 128), (128, 256))})
               for arm, rows in groups.items()}
    paired = scale._paired(reference, candidate)
    paired["scores"] = [dict(seed=a["seed"], reference=a["score"], candidate=b["score"], difference=b["score"]-a["score"])
                        for a, b in zip(reference, candidate, strict=True)]
    paired["common_eligible_conversions"] = {}
    for low, high in ((64, 128), (128, 256)):
        pairs = [(a, b) for a, b in zip(reference, candidate, strict=True) if min(a["max_tile"], b["max_tile"]) >= low]
        paired["common_eligible_conversions"][f"{low}-to-{high}"] = dict(
            eligible_games=len(pairs), seeds=[a["seed"] for a, _ in pairs],
            reference_successes=sum(a["max_tile"] >= high for a, _ in pairs),
            candidate_successes=sum(b["max_tile"] >= high for _, b in pairs),
            candidate_only=sum(a["max_tile"] < high <= b["max_tile"] for a, b in pairs),
            reference_only=sum(b["max_tile"] < high <= a["max_tile"] for a, b in pairs))
    return dict(seeds=seeds, games_per_arm=len(seeds), metrics=metrics, paired=paired,
                weighting="Each seed has equal weight; conditional conversions report their own and common eligible denominators.")


def _report(game_dir, resolved, reference, rows, protocol):
    candidate = rows[ARM]
    batches = {name: cohort(reference[begin:end], candidate[begin:end], SEEDS[begin:end])
               for name, begin, end in (("initial_10", 0, 10), ("additional_20", 10, 30), ("all_30", 0, 30))}
    return dict(status="completed", stage="fixed_paired_30", identity=resolved["identity"],
                candidate_id=ARM, reference_id=CONTROL, inference=protocol, **batches,
                results={CONTROL: reference, ARM: candidate},
                episode_sha256={ARM: {str(seed): digest(game_dir / ARM / str(seed) / "result.json") for seed in SEEDS}},
                reference_episode_sha256=resolved["reference_episode_sha256"], fresh_games=30,
                newly_evaluated_games=30, reference_games_reused=30, total_completed_games=60,
                gameplay_dev_seeds_used=30, final_test_seeds_used=0,
                randomness="Each policy replays Game.seeded(seed) independently. Openings match; actions can change later empty cells, random-number consumption and spawn locations.",
                interpretation="Fixed development openings already used for model development; not a new independent test.")


def run(out, resolved, candidate, deadline):
    """Caller owns native.configure and the persistent computation budget."""
    out = Path(out).resolve()
    protected = [Path(resolved[key]).resolve() for key in ("baseline_run", "reference_gameplay_run")]
    protected += [Path(resolved["config"][key]).resolve() for key in ("base", "checkpoint", "preparation", "data")]
    if any(out.is_relative_to(path) or path.is_relative_to(out) for path in protected):
        raise ValueError("Round 12 output overlaps protected evidence or assets")
    game_dir = out / "gameplay"
    game_dir.mkdir(parents=True, exist_ok=True)
    with RunLock(game_dir):
        saved = improve.read_json(game_dir / "result.json")
        completed = saved is not None
        events = gameplay.Events(game_dir)
        rows = {ARM: []}
        try:
            if completed and saved.get("status") != "completed":
                raise ValueError("Unexpected saved gameplay result status")
            gameplay.check_deadline(deadline)
            locked, snapshot, reference, boards, reused = _resolve_inputs(out, resolved, candidate, game_dir)
            started = scale._started_seeds(game_dir, locked)
            protocol = improve.read_json(game_dir / "inference-plan.json")
            if protocol:
                scale._validate_protocol(protocol, locked, reference)
            elif any(started.values()) or completed:
                raise ValueError("Existing gameplay is missing its inference protocol")
            rows = gameplay.collect_results(game_dir, locked)
            if len(rows[ARM]) != len(SEEDS):
                if completed:
                    raise ValueError("Completed gameplay is missing one or more candidate episodes")
                engine, protocol = scale._load_engine(game_dir, locked, reference, boards, events, deadline)
                scale._play_stage(game_dir, locked, [ARM], rows, len(SEEDS), engine, events, deadline)
                rows = gameplay.collect_results(game_dir, locked)
            gameplay.check_deadline(deadline)
            scale._verify_inputs(locked, snapshot)
            report = _report(game_dir, locked, reused, rows, protocol)
            if completed:
                if saved != canonical(report):
                    raise ValueError("Completed gameplay report differs from its verified episodes")
            else:
                improve.lock_json(game_dir / "result.json", report)
                events.emit("completed", status="completed", games=30, reused_games=30, total_games=60)
            return report
        except gameplay.BudgetStop as error:
            if not completed:
                events.emit("budget_stop", status="stopped", games=len(rows[ARM]))
            return dict(status="verification_budget_stopped" if completed else "budget_stopped", complete=False,
                        reason=str(error), candidate_games=len(rows[ARM]), resume_required=True, final_test_seeds_used=0)
        except BaseException as error:
            if not completed:
                events.emit("error", status="error", error_type=type(error).__name__, message=str(error)[:500])
            raise
