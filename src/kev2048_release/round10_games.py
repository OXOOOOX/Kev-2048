"""Paired fresh development games for the mixed and teacher-only 4k KL=0 heads."""

from pathlib import Path

from . import experiment, gameplay, gameplay_baseline, improve, improve_gameplay, round7_games as scale
from .assets import FILES
from .data import digest, read, write
from .preparation import RunLock, identity, load_plan
from .round7_scale import PATHS
from .round9_games import ARM as CONTROL, TRAIN_ROWS, TRAIN_SEED
from .staged_gameplay import canonical, read_object


ARM = "teacher-4000-kl0"
ARMS = (CONTROL, ARM)
SEEDS = tuple(range(2711239100, 2711239110))
COUNT = len(SEEDS)


def _identity(record):
    return identity({key: value for key, value in record.items() if key != "identity"})


def _control(config, source, files):
    path = source / "result.json"
    report = read_object(path)
    scale._pin(files, path)

    def sealed(name):
        path = source / name
        if not path.resolve().is_relative_to(source):
            raise ValueError(f"Mixed 4k evidence escapes its archived run: {name}")
        scale._pin(files, path, report["artifacts"][name])
        return read_object(path)

    control = sealed("resolved-config.json")
    manifest = sealed("candidate.json")
    archived_game = sealed("gameplay/resolved-config.json")
    reference = sealed("gameplay/inference-plan.json")
    settings = improve_gameplay._settings(config, archived_game["config"])
    record = manifest["candidate"]
    if (report["status"] != "completed" or report["arm"] != CONTROL or report["final_test_seeds_used"] != 0
            or control["config"] != config or control["identity"] != _identity(control)
            or report["identity"] != control["identity"] or manifest["identity"] != control["identity"]
            or manifest["final_test_seeds_used"] != 0 or record["id"] != CONTROL
            or archived_game["identity"] != _identity(archived_game)
            or archived_game["training_identity"] != control["identity"] or archived_game["candidates"] != [CONTROL]
            or archived_game["checkpoint_files"][CONTROL] != record["checkpoint_files"]
            or archived_game["checkpoints"][CONTROL] != record["checkpoint"]
            or archived_game["predictions"][CONTROL] != record["predictions"]
            or archived_game["dtype"] != "fp32" or archived_game["temperature"] != 1.0
            or archived_game["reference_environment"] != gameplay_baseline.gate_environment(reference)):
        raise ValueError("The mixed 4k control must be the archived round 9 KL=0 head and FP32 protocol")
    scale._validate_protocol(reference, archived_game, reference)
    return report, control, record, settings, archived_game, reference


def _checkpoint(record, arm, root, run_id, official_files, files, out):
    if record["id"] != arm or record["train_rows"] != TRAIN_ROWS or record["training_kind"] != "head":
        raise ValueError(f"Expected the completed 4k head-only checkpoint for {arm}")
    checkpoint, predictions, hashes = improve_gameplay._candidate_files(root, record, official_files)
    trial_path = Path(record["trial_result"]).resolve()
    if (not trial_path.is_relative_to(root) or out.is_relative_to(checkpoint)
            or any(path.is_relative_to(out) for path in (checkpoint, predictions, trial_path))):
        raise ValueError("Blind gameplay output must be separate from both training artifacts")
    scale._pin(files, trial_path, record["trial_result_sha256"])
    trial = read_object(trial_path)
    if (trial["status"] != "completed" or trial["identity"] != run_id or trial["arm"] != arm
            or trial["train_rows"] != TRAIN_ROWS or trial["dev_rows"] != 2000
            or trial["best_epoch"] != record["best_epoch"] or trial["checkpoint_files"] != hashes
            or trial["artifacts"]["dev-predictions.json"] != record["predictions_sha256"]):
        raise ValueError(f"Frozen checkpoint or trial result differs from its published record for {arm}")
    for name, expected in hashes.items():
        scale._pin(files, checkpoint / name, expected)
    scale._pin(files, predictions, record["predictions_sha256"])
    scale._pin(files, trial_path.parent / "history.json", trial["artifacts"]["history.json"])
    return str(checkpoint), str(predictions), hashes, trial


def _resolve_inputs(config, source, training_out, candidate, out):
    files = {}
    archived_report, control, control_record, settings, archived_game, reference = _control(config, source, files)
    prep = Path(config["preparation"]).resolve()
    plan = load_plan(prep)
    gameplay.development_seeds(plan)
    final = plan["seeds"]["final_test"]
    reserved = {seed for group in plan["seeds"].values() for seed in group}
    seeds = list(SEEDS)
    if (set(seeds).intersection(reserved | set(archived_game["seeds"])) or len(set(final)) != 500
            or archived_game["final_seed_list_sha256"] != identity(final) or archived_game["final_test_seeds_used"] != 0
            or archived_game["cap"] != plan["cap"] or archived_game["target_tile"] != plan["target_tile"]):
        raise ValueError("Blind seeds or stopping rules conflict with the archived preparation plan")
    training_path, candidate_path = (training_out / name for name in ("resolved-config.json", "candidate.json"))
    training = read_object(training_path)
    if (training["identity"] != _identity(training) or training["config"] != config or training["game_seeds"] != seeds
            or Path(training["baseline_run"]).resolve() != source or training["baseline_identity"] != control["identity"]
            or read_object(candidate_path) != dict(identity=training["identity"], candidate=candidate, final_test_seeds_used=0)):
        raise ValueError("The teacher head and ten blind seeds must match their locked training evidence")
    for path in (training_path, candidate_path):
        scale._pin(files, path)

    official = Path(settings["official"])
    snapshot, frozen = experiment.frozen_identity(Path(settings["base"]), official)
    frozen["checkpoint/head.pt"] = digest(official / "head.pt")
    if frozen != control["frozen_files"]:
        raise ValueError("Both blind-test heads require the archived frozen encoder and official initialization")
    official_files = {name: frozen[f"checkpoint/{name}"] for name in ("head.pt", *FILES)}
    for name, expected in official_files.items():
        scale._pin(files, official / name, expected)
    locked_before_control = set(files)
    mixed_path, mixed_predictions, mixed_hashes, mixed = _checkpoint(
        control_record, CONTROL, source, control["identity"], official_files, files, out)
    for path in set(files).difference(locked_before_control):
        relative = Path(path).relative_to(source).as_posix()
        if archived_report["artifacts"][relative] != files[path]:
            raise ValueError(f"Mixed 4k training artifact changed: {relative}")
    teacher_path, teacher_predictions, teacher_hashes, teacher = _checkpoint(
        candidate, ARM, training_out, training["identity"], official_files, files, out)
    recipe = control["training_recipe"]
    if (recipe != mixed["hyperparameters"] or recipe != teacher["hyperparameters"]
            or recipe["seed"] != TRAIN_SEED or recipe["kl_weight"] != 0.0
            or control["initial_head_sha256"] != mixed["initial_head_sha256"]
            or mixed["initial_head_sha256"] != teacher["initial_head_sha256"]):
        raise ValueError("The two 4k heads must share the second-seed KL=0 recipe and initial pointer weights")

    dev = Path(config["data"]).resolve() / "dev.jsonl"
    for path in (prep / "plan.json", prep / "plan-lock.json", dev):
        scale._pin(files, path, archived_game["inputs_sha256"].get(str(path)))
    boards = read(dev)
    indices = sorted(set(experiment.stratified_indices(boards, 32) + experiment.stratified_indices(boards, 128)))
    if len(boards) != 2000 or indices != reference["probe_indices"] or identity([boards[i] for i in indices]) != reference["probe_sha256"]:
        raise ValueError("Blind gameplay requires the original ordered FP32 probability probes")
    for name in ("round10_games.py", "round9_games.py", "round7_games.py", "gameplay.py", "gameplay_baseline.py",
                 "gameplay_metrics.py", "gameplay_episode.py", "experiment.py", "native.py", "game.py", "preparation.py",
                 "staged_gameplay.py", "improve_gameplay.py"):
        scale._pin(files, Path(__file__).with_name(name))
    resolved = {key: archived_game[key] for key in ("cap", "target_tile", "dtype", "temperature", "final_seed_list_sha256")}
    resolved.update(schema_version=1, config=settings, seeds=seeds, screening_seeds=seeds, candidates=list(ARMS),
                    checkpoints={CONTROL: mixed_path, ARM: teacher_path}, checkpoint_files={CONTROL: mixed_hashes, ARM: teacher_hashes},
                    predictions={CONTROL: mixed_predictions, ARM: teacher_predictions}, training_identity=training["identity"],
                    baseline=str(source), baseline_training_identity=control["identity"],
                    reference_environment=archived_game["reference_environment"], inputs_sha256=files,
                    fresh_games=len(ARMS) * COUNT, final_test_seeds_used=0)
    resolved["identity"] = identity(resolved)
    lock = out / "resolved-config.json"
    if not lock.is_file() and any(path.name not in {"run.lock", "status.json", "progress.jsonl"} for path in out.iterdir()):
        raise ValueError("Blind gameplay evidence exists without a resolved identity")
    improve.lock_json(lock, resolved)
    return resolved, snapshot, reference, boards


def _report(out, resolved, rows, protocol):
    seeds = resolved["seeds"]
    if any([row["seed"] for row in rows[arm]] != seeds for arm in ARMS):
        raise ValueError("Both heads must complete every one of the ten fresh seeds")
    paired = scale._paired(rows[CONTROL], rows[ARM])
    pairs = list(zip(rows[CONTROL], rows[ARM], strict=True))
    for tile in scale.THRESHOLDS:
        paired["thresholds"][str(tile)].update(
            candidate_only_seeds=[right["seed"] for left, right in pairs if left["max_tile"] < tile <= right["max_tile"]],
            reference_only_seeds=[left["seed"] for left, right in pairs if right["max_tile"] < tile <= left["max_tile"]])
    paired["scores"] = [dict(seed=left["seed"], reference=left["score"], candidate=right["score"],
                             difference=right["score"] - left["score"]) for left, right in pairs]
    return dict(status="completed", stage="fixed_blind_10", complete=True, identity=resolved["identity"], seeds=seeds,
                candidate_id=ARM, reference_id=CONTROL, reference_source=resolved["baseline"],
                reference_training_identity=resolved["baseline_training_identity"], inference=protocol, results=rows,
                metrics={arm: scale._observations(games) for arm, games in rows.items()}, paired=paired,
                episode_sha256={arm: {str(seed): digest(out / arm / str(seed) / "result.json") for seed in seeds}
                                for arm in ARMS},
                fresh_games=len(ARMS) * COUNT, newly_evaluated_games=len(ARMS) * COUNT, candidate_games=COUNT,
                total_completed_games=len(ARMS) * COUNT, reference_games_reused=0, gameplay_dev_seeds_used=COUNT,
                final_test_seeds_used=0)


def run(config, baseline, training_out, candidate, out, deadline):
    """Run or resume ten paired fresh games. The caller owns GPU setup and the budget."""
    source, training_out, out = (Path(path).resolve() for path in (baseline, training_out, out))
    protected = (source, *(Path(config[key]).resolve() for key in PATHS))
    if training_out.is_relative_to(out) or any(out.is_relative_to(path) or path.is_relative_to(out) for path in protected):
        raise ValueError("Blind gameplay requires an output directory separate from both input runs")
    out.mkdir(parents=True, exist_ok=True)
    with RunLock(out):
        return _run_locked(config, source, training_out, candidate, out, deadline)


def _run_locked(config, source, training_out, candidate, out, deadline):
    target = out / "result.json"
    previous = improve.read_json(target)
    completed = previous is not None
    events = gameplay.Events(out)
    rows = {arm: [] for arm in ARMS}
    try:
        if completed and previous["status"] != "completed":
            raise ValueError("Unexpected saved blind gameplay result status")
        gameplay.check_deadline(deadline)
        resolved, snapshot, reference, boards = _resolve_inputs(config, source, training_out, candidate, out)
        started = scale._started_seeds(out, resolved)
        rows = gameplay.collect_results(out, resolved)
        protocol = improve.read_json(out / "inference-plan.json")
        if protocol is not None:
            scale._validate_protocol(protocol, resolved, reference)
        elif any(started.values()) or completed:
            raise ValueError("Blind gameplay episodes require a sealed inference protocol")
        if any(len(games) != COUNT for games in rows.values()):
            if completed:
                raise ValueError("Completed blind gameplay is missing one or more of its twenty fresh episodes")
            engine, protocol = scale._load_engine(out, resolved, reference, boards, events, deadline)
            scale._play_stage(out, resolved, list(ARMS), rows, COUNT, engine, events, deadline)
            rows = gameplay.collect_results(out, resolved)
        gameplay.check_deadline(deadline)
        scale._verify_inputs(resolved, snapshot)
        report = _report(out, resolved, rows, protocol)
        if completed:
            if previous != canonical(report):
                raise ValueError("Completed blind gameplay result differs from replayed episodes")
        else:
            write(target, report)
            events.emit("completed", status="completed", stage=report["stage"], games=report["fresh_games"],
                        total=report["fresh_games"], reference_games_reused=0)
        return report
    except gameplay.BudgetStop as error:
        games = sum(len(records) for records in rows.values())
        if not completed:
            events.emit("budget_stop", status="stopped", games=games)
        return dict(status="verification_budget_stopped" if completed else "budget_stopped", complete=False,
                    reason=str(error), fresh_games=games, candidate_games=len(rows[ARM]), resume_required=True,
                    final_test_seeds_used=0)
    except BaseException as error:
        if not completed:
            events.emit("error", status="error", error_type=type(error).__name__, message=str(error)[:500])
        raise
