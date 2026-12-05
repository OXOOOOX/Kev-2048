"""Pair the 4k retest with the sealed first run and development references."""

from pathlib import Path

from . import experiment, gameplay, gameplay_baseline, improve, improve_gameplay, round7_games as scale
from .data import digest, read, write
from .feature_cache import frozen_inputs
from .gameplay_episode import Episode
from .preparation import RunLock, identity
from .staged_gameplay import canonical, read_object


ARM = "scale-4000-retest"
ORIGINAL = "scale-4000"
TRAIN_ROWS = 4000


def _unlocked_identity(record):
    return identity({key: value for key, value in record.items() if key != "identity"})


def _original_games(config, source, settings, old, reference_protocol, files):
    report_path = source / "result.json"
    report = read_object(report_path)
    scale._pin(files, report_path)
    artifacts = report["artifacts"]

    def sealed(name):
        path = source / name
        if not path.resolve().is_relative_to(source):
            raise ValueError(f"Original 4k evidence escapes its source directory: {name}")
        scale._pin(files, path, artifacts[name])
        return path

    source_lock = read_object(sealed("resolved-config.json"))
    game_lock = read_object(sealed("gameplay/resolved-config.json"))
    protocol = read_object(sealed("gameplay/inference-plan.json"))
    original = read_object(sealed("gameplay/result.json"))
    first_stage = read_object(sealed("gameplay/stage-10.json"))
    seeds = old["seeds"][:10]
    candidate = original["candidates"][ORIGINAL]
    if (report.get("status") != "completed" or report.get("final_test_seeds_used") != 0
            or source_lock["config"] != config or source_lock["identity"] != _unlocked_identity(source_lock)
            or report["identity"] != source_lock["identity"] or game_lock["training_identity"] != report["identity"]
            or game_lock["identity"] != _unlocked_identity(game_lock) or original.get("identity") != game_lock["identity"]
            or game_lock["config"] != settings or game_lock["reference_identity"] != old["identity"]
            or game_lock["seeds"] != old["seeds"] or game_lock["final_seed_list_sha256"] != old["final_seed_list_sha256"]
            or any(game_lock[key] != old[key] for key in ("cap", "target_tile", "dtype", "temperature"))
            or game_lock["rules"] != scale.GATES or original.get("status") != "completed"
            or original.get("final_test_seeds_used") != 0 or original.get("inference") != protocol
            or candidate.get("candidate_games") != 10 or candidate.get("stage") != "screened_out_10"
            or first_stage["identity"] != game_lock["identity"] or first_stage["seeds"] != seeds
            or first_stage["candidate_episode_sha256"][ORIGINAL] != candidate["candidate_episode_sha256"]):
        raise ValueError("Original 4k must be the completed paired first-ten comparison from round 7")
    scale._validate_protocol(protocol, game_lock, reference_protocol)
    for name, expected in game_lock["checkpoint_files"][ORIGINAL].items():
        checkpoint = Path(game_lock["checkpoints"][ORIGINAL]).resolve() / name
        if not checkpoint.is_relative_to(source):
            raise ValueError("Original 4k checkpoint must belong to the round 7 source")
        scale._pin(files, sealed(checkpoint.relative_to(source).as_posix()), expected)

    arm_prefix = f"gameplay/{ORIGINAL}"
    arm_dir = source / arm_prefix
    if {path.name for path in arm_dir.iterdir()} != {str(seed) for seed in seeds}:
        raise ValueError("Original 4k evidence must cover exactly the same first ten development seeds")
    rows = []
    for seed in seeds:
        prefix = f"{arm_prefix}/{seed}"
        result_path = sealed(f"{prefix}/result.json")
        sealed(f"{prefix}/identity.json")
        sealed(f"{prefix}/moves.jsonl")
        if digest(result_path) != candidate["candidate_episode_sha256"][str(seed)]:
            raise ValueError("Original 4k episode digest differs from the stage decision")
        rows.append(Episode(result_path.parent, seed, gameplay.episode_metadata(game_lock, ORIGINAL),
                            cap=game_lock["cap"]).completed)
    metrics = scale._observations(rows)
    if (rows != original["results"][ORIGINAL] or metrics != candidate["metrics"]
            or metrics != first_stage["metrics"][ORIGINAL]
            or scale._stage_decision(10, metrics) != first_stage["decisions"][ORIGINAL]
            or first_stage["decisions"][ORIGINAL]["promote"]):
        raise ValueError("Original 4k results differ from its replayed episodes")
    return rows


def _resolve_inputs(config, source, training_out, candidate, out, deadline):
    training_path, candidate_path = (training_out / name for name in ("resolved-config.json", "candidate.json"))
    training = read_object(training_path)
    if (training.get("identity") != _unlocked_identity(training)
            or read_object(candidate_path) != dict(identity=training["identity"], candidate=candidate, final_test_seeds_used=0)
            or candidate["id"] != ARM or candidate["train_rows"] != TRAIN_ROWS or candidate["training_kind"] != "head"):
        raise ValueError("4k retest candidate differs from the locked training evidence")

    settings, old, protocol, references, files = scale._reference_inputs(config, deadline)
    references[ORIGINAL] = _original_games(config, source, settings, old, protocol, files)
    checkpoint, predictions, checkpoint_files = improve_gameplay._candidate_files(
        training_out, candidate, old["checkpoint_files"]["official"])
    trial = Path(candidate["trial_result"]).resolve()
    if (not trial.is_relative_to(training_out) or out.is_relative_to(checkpoint)
            or any(path.is_relative_to(out) for path in (checkpoint, predictions, trial))):
        raise ValueError("4k retest gameplay artifacts must be separate from the training evidence")
    scale._pin(files, trial, candidate["trial_result_sha256"])
    scale._pin(files, predictions, candidate["predictions_sha256"])
    for name, expected in checkpoint_files.items():
        scale._pin(files, checkpoint / name, expected)

    initial_training = Path(old["config"]["experiment"]) / "resolved-config.json"
    dev = Path(config["data"]).resolve() / "dev.jsonl"
    scale._pin(files, dev, read_object(initial_training)["data_files"]["dev.jsonl"])
    for path in (initial_training, training_path, candidate_path):
        scale._pin(files, path)
    scale._pin(files, Path(config["preparation"]) / "plan.json", old["plan_sha256"])
    boards = read(dev)
    indices = sorted(set(experiment.stratified_indices(boards, 32) + experiment.stratified_indices(boards, 128)))
    if (len(boards) != 2000 or indices != protocol["probe_indices"]
            or identity([boards[i] for i in indices]) != protocol["probe_sha256"]):
        raise ValueError("4k retest must use the original-order development probes")

    for name in set(old["implementation_sha256"]) | {"round8_games.py", "round7_games.py", "round7_growth.py",
            "improve_gameplay.py", "staged_gameplay.py", "gameplay_baseline.py", "gameplay_completed.py", "preparation.py"}:
        scale._pin(files, Path(__file__).with_name(name))
    resolved = {key: old[key] for key in ("seeds", "screening_seeds", "final_seed_list_sha256", "cap",
                                         "target_tile", "dtype", "temperature")}
    resolved.update(schema_version=1, config=settings, training_identity=training["identity"], sizes=[TRAIN_ROWS],
                    candidates=[ARM], checkpoints={ARM: str(checkpoint)}, checkpoint_files={ARM: checkpoint_files},
                    predictions={ARM: str(predictions)}, reference_environment=gameplay_baseline.gate_environment(protocol),
                    reference_identity=old["identity"], original_source=str(source), inputs_sha256=files,
                    original_reference_coverage=10, rules=scale.GATES, milestones=list(scale.STAGES), final_test_seeds_used=0)
    resolved["identity"] = identity(resolved)
    lock = out / "resolved-config.json"
    if not lock.is_file() and any(path.name not in {"run.lock", "status.json", "progress.jsonl"} for path in out.iterdir()):
        raise ValueError("4k retest gameplay evidence exists without a resolved identity")
    improve.lock_json(lock, resolved)
    snapshot = frozen_inputs(Path(settings["base"]), Path(settings["official"]))
    return resolved, snapshot, references, protocol, boards


def _original_comparison(old_rows, new_rows, source):
    baseline = old_rows[:10]
    candidate = new_rows[:10]
    paired = scale._paired(baseline, candidate)
    pairs = list(zip(baseline, candidate, strict=True))
    for tile in scale.THRESHOLDS:
        paired["thresholds"][str(tile)].update(
            candidate_only_seeds=[right["seed"] for left, right in pairs if left["max_tile"] < tile <= right["max_tile"]],
            reference_only_seeds=[left["seed"] for left, right in pairs if right["max_tile"] < tile <= left["max_tile"]])
    return dict(paired, original_id=ORIGINAL, candidate_id=ARM, source_run=str(source), reference_coverage=10,
                seeds=[row["seed"] for row in baseline],
                scores=[dict(seed=left["seed"], original=left["score"], retest=right["score"],
                             difference=right["score"] - left["score"]) for left, right in pairs])


def run(config, source_run, training_out, candidate, out, deadline, resume=False):
    """Evaluate only the retest head. The caller owns CUDA setup and the budget."""
    source, training_out, out = (Path(path).resolve() for path in (source_run, training_out, out))
    inputs = (source, *(Path(config[name]).resolve() for name in ("reference_run", "b18_run", "base", "checkpoint", "preparation")))
    if (training_out.is_relative_to(out) or any(out.is_relative_to(path) or path.is_relative_to(out) for path in inputs)):
        raise ValueError("4k retest gameplay requires a separate output directory")
    if resume:
        if not out.is_dir():
            raise ValueError("Resume requires an initialized 4k retest gameplay directory")
    else:
        out.mkdir(parents=True, exist_ok=False)
    with RunLock(out):
        return _run_locked(config, source, training_out, candidate, out, deadline)


def _run_locked(config, source, training_out, candidate, out, deadline):
    target = out / "result.json"
    prior = improve.read_json(target)
    completed = bool(prior and prior["status"] == "completed")
    events = gameplay.Events(out)
    engine = protocol = None
    rows = {}
    try:
        resolved, snapshot, references, old_protocol, boards = _resolve_inputs(config, source, training_out, candidate, out, deadline)
        gameplay.check_deadline(deadline)
        rows = gameplay.collect_results(out, resolved)
        reports, pending = scale._restore_stages(out, resolved, references, rows, completed=completed)
        protocol_path = out / "inference-plan.json"
        if protocol_path.is_file():
            protocol = read_object(protocol_path)
            scale._validate_protocol(protocol, resolved, old_protocol)
        elif reports or scale._started_seeds(out, resolved)[ARM]:
            raise ValueError("4k retest episodes exist without a sealed inference protocol")
        for count in scale.STAGES[len(reports):]:
            if not pending:
                break
            if len(rows[ARM]) < count:
                if engine is None:
                    engine, protocol = scale._load_engine(out, resolved, old_protocol, boards, events, deadline)
                scale._play_stage(out, resolved, pending, rows, count, engine, events, deadline)
                rows = gameplay.collect_results(out, resolved)
            gameplay.check_deadline(deadline)
            stage = scale._stage_report(out, resolved, references, rows, pending, count)
            improve.lock_json(out / f"stage-{count}.json", stage)
            reports[count] = stage
            pending = [ARM] if stage["decisions"][ARM]["promote"] else []
            events.emit("scale_stage_completed", development_stage=count, games=len(rows[ARM]), advanced=pending,
                        vectors=stage["vectors"])
        scale._verify_inputs(resolved, snapshot)
        gameplay.check_deadline(deadline)
        report = scale._report(resolved, references, rows, reports, protocol)
        report.update(stage=report["candidates"][ARM]["stage"],
                      reference_coverage={arm: dict(available=len(records), paired=len(report["results"][arm]))
                                          for arm, records in references.items()},
                      original_4k_comparison=_original_comparison(references[ORIGINAL], rows[ARM], source))
        if completed:
            if prior != canonical(report):
                raise ValueError("Completed 4k retest gameplay differs from replayed evidence")
        else:
            write(target, report)
            events.emit("completed", status="completed", stage=report["stage"], games=report["candidate_games"],
                        total=report["candidate_games"], reference_games_reused=report["reference_games_reused"])
        return report
    except gameplay.BudgetStop as error:
        games = len(rows.get(ARM, []))
        if not completed:
            events.emit("budget_stop", status="stopped", games=games)
        return dict(status="verification_budget_stopped" if completed else "budget_stopped", complete=False,
                    reason=str(error), candidate_games=games, resume_required=True, final_test_seeds_used=0)
    except BaseException as error:
        if not completed:
            events.emit("error", status="error", error_type=type(error).__name__, message=str(error)[:500])
        raise
