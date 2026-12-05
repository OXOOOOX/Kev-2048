"""A fixed ten-game comparison for the matched 4k KL ablation."""

from pathlib import Path

from . import experiment, gameplay, gameplay_baseline, improve, improve_gameplay, round7_games as scale
from .assets import FILES
from .data import digest, read, write
from .gameplay_episode import Episode
from .preparation import RunLock, identity, load_plan
from .round7_scale import PATHS
from .round8_games import ARM as BASELINE
from .staged_gameplay import canonical, read_object


ARM = "scale-4000-kl0"
COUNT = 10
TRAIN_ROWS = 4000
TRAIN_SEED = 96730100


def _identity(record):
    return identity({key: value for key, value in record.items() if key != "identity"})


def _baseline(config, source, seeds, plan, files):
    root_result = source / "result.json"
    report = read_object(root_result)
    scale._pin(files, root_result)

    def sealed(name):
        path = source / name
        if not path.resolve().is_relative_to(source):
            raise ValueError(f"KL .15 evidence escapes its archived run: {name}")
        scale._pin(files, path, report["artifacts"][name])
        return path

    training = read_object(sealed("resolved-config.json"))
    trial = read_object(sealed("training/result.json"))
    old = read_object(sealed("gameplay/resolved-config.json"))
    protocol = read_object(sealed("gameplay/inference-plan.json"))
    games = read_object(sealed("gameplay/result.json"))
    stage = read_object(sealed("gameplay/stage-10.json"))
    recipe = training["training_recipe"]
    old_arm = games["candidates"][BASELINE]
    settings = improve_gameplay._settings(config, old["config"])
    if (report["status"] != "completed" or report["candidate_games"] != COUNT or report["final_test_seeds_used"] != 0
            or training["identity"] != _identity(training) or report["identity"] != training["identity"]
            or training["config"] != config or training["training_size"] != TRAIN_ROWS
            or recipe["seed"] != TRAIN_SEED or recipe["kl_weight"] != .15 or trial != report["training"]
            or trial["identity"] != training["identity"] or trial["hyperparameters"] != recipe
            or old["identity"] != _identity(old) or old["training_identity"] != training["identity"]
            or old["candidates"] != [BASELINE] or old["sizes"] != [TRAIN_ROWS]
            or old["seeds"][:COUNT] != seeds or old["final_seed_list_sha256"] != identity(plan["seeds"]["final_test"])
            or old["final_test_seeds_used"] != 0 or old["cap"] != plan["cap"] or old["target_tile"] != plan["target_tile"]
            or old["dtype"] != "fp32" or old["temperature"] != 1.0
            or old["reference_environment"] != gameplay_baseline.gate_environment(protocol)
            or games["status"] != "completed" or games["identity"] != old["identity"] or games["inference"] != protocol
            or games["candidate_games"] != COUNT or games["final_test_seeds_used"] != 0 or old_arm["candidate_games"] != COUNT
            or stage["identity"] != old["identity"] or stage["seeds"] != seeds
            or stage["candidate_episode_sha256"][BASELINE] != old_arm["candidate_episode_sha256"]):
        raise ValueError("Expected the sealed second-seed 4k KL .15 comparison on the first ten development seeds")
    scale._validate_protocol(protocol, old, protocol)
    checkpoint = source / "training" / "checkpoint"
    if Path(old["checkpoints"][BASELINE]).resolve() != checkpoint or old["checkpoint_files"][BASELINE] != trial["checkpoint_files"]:
        raise ValueError("Archived KL .15 checkpoint does not match the gameplay identity")
    for name, expected in trial["checkpoint_files"].items():
        rel = f"training/checkpoint/{name}"
        if expected != report["artifacts"][rel]:
            raise ValueError("Archived KL .15 checkpoint digest differs between reports")
        sealed(rel)

    arm_path = source / "gameplay" / BASELINE
    if {path.name for path in arm_path.iterdir()} != {str(seed) for seed in seeds}:
        raise ValueError("The KL .15 source must contain exactly the sealed ten gameplay episodes")
    rows = []
    for seed in seeds:
        prefix = f"gameplay/{BASELINE}/{seed}"
        result = sealed(f"{prefix}/result.json")
        sealed(f"{prefix}/identity.json")
        sealed(f"{prefix}/moves.jsonl")
        if old_arm["candidate_episode_sha256"][str(seed)] != report["artifacts"][f"{prefix}/result.json"]:
            raise ValueError("Archived KL .15 episode differs from the sealed ten-game stage")
        rows.append(Episode(result.parent, seed, gameplay.episode_metadata(old, BASELINE), cap=old["cap"]).completed)
    metrics = scale._observations(rows)
    if rows != games["results"][BASELINE] or metrics != old_arm["metrics"] or metrics != stage["metrics"][BASELINE]:
        raise ValueError("Archived KL .15 report differs from its replayed games")
    return settings, training, trial, old, protocol, rows


def _resolve_inputs(config, source, training_out, candidate, out):
    prep_plan = Path(config["preparation"]) / "plan.json"
    plan = load_plan(prep_plan.parent)
    seeds = gameplay.development_seeds(plan)[:COUNT]
    files = {}
    settings, baseline, old_trial, archived, protocol, reference = _baseline(config, source, seeds, plan, files)
    training_file, candidate_file = (training_out / name for name in ("resolved-config.json", "candidate.json"))
    training = read_object(training_file)
    recipe = dict(baseline["training_recipe"], kl_weight=0.0)
    if (training["identity"] != _identity(training) or training["config"] != config
            or Path(training["baseline_run"]).resolve() != source or training["baseline_identity"] != baseline["identity"]
            or training["baseline_recipe"] != baseline["training_recipe"] or training["training_recipe"] != recipe
            or training["game_seeds"] != seeds
            or read_object(candidate_file) != dict(identity=training["identity"], candidate=candidate, final_test_seeds_used=0)
            or candidate["id"] != ARM or candidate["training_kind"] != "head" or candidate["train_rows"] != TRAIN_ROWS):
        raise ValueError("The candidate must belong to the locked 4k single-change KL trial and ten fixed seeds")

    snapshot, frozen = experiment.frozen_identity(Path(settings["base"]), Path(settings["official"]))
    official = Path(settings["official"])
    frozen["checkpoint/head.pt"] = digest(official / "head.pt")
    if frozen != baseline["frozen_files"]:
        raise ValueError("The frozen encoder or initial head differs from the archived KL .15 trial")
    official_files = {name: frozen[f"checkpoint/{name}"] for name in ("head.pt", *FILES)}
    checkpoint, predictions, hashes = improve_gameplay._candidate_files(training_out, candidate, official_files)
    trial_path = Path(candidate["trial_result"]).resolve()
    if (not trial_path.is_relative_to(training_out) or out.is_relative_to(checkpoint)
            or any(path.is_relative_to(out) for path in (checkpoint, predictions, trial_path))):
        raise ValueError("Gameplay output must be separate from the KL=0 training artifacts")
    trial = read_object(trial_path)
    if (trial["identity"] != training["identity"] or trial["hyperparameters"] != recipe
            or trial["initial_head_sha256"] != old_trial["initial_head_sha256"]
            or trial["best_epoch"] != candidate["best_epoch"] or trial["checkpoint_files"] != hashes
            or trial["artifacts"]["dev-predictions.json"] != candidate["predictions_sha256"]):
        raise ValueError("The completed KL=0 training report does not match the paired experiment")
    scale._pin(files, trial_path, candidate["trial_result_sha256"])
    scale._pin(files, predictions, candidate["predictions_sha256"])
    for name in hashes:
        scale._pin(files, checkpoint / name, hashes[name])
        scale._pin(files, official / name, official_files[name])
    for path in (training_file, candidate_file):
        scale._pin(files, path)

    dev = Path(config["data"]).resolve() / "dev.jsonl"
    for path in (prep_plan, dev):
        scale._pin(files, path, archived["inputs_sha256"][str(path.resolve())])
    boards = read(dev)
    indices = sorted(set(experiment.stratified_indices(boards, 32) + experiment.stratified_indices(boards, 128)))
    if len(boards) != 2000 or indices != protocol["probe_indices"] or identity([boards[i] for i in indices]) != protocol["probe_sha256"]:
        raise ValueError("The KL=0 candidate must use the archived original-order development probes")
    for name in ("round9_games.py", "round7_games.py", "gameplay.py", "gameplay_baseline.py", "gameplay_metrics.py",
                 "gameplay_episode.py", "experiment.py", "native.py", "game.py", "staged_gameplay.py", "improve_gameplay.py"):
        scale._pin(files, Path(__file__).with_name(name))
    resolved = {key: archived[key] for key in ("cap", "target_tile", "dtype", "temperature", "final_seed_list_sha256")}
    resolved.update(schema_version=1, config=settings, seeds=seeds, screening_seeds=seeds, final_test_seeds_used=0,
                    candidates=[ARM], checkpoints={ARM: str(checkpoint)}, checkpoint_files={ARM: hashes},
                    predictions={ARM: str(predictions)}, training_identity=training["identity"],
                    reference_environment=archived["reference_environment"], baseline=str(source),
                    baseline_gameplay_identity=archived["identity"], inputs_sha256=files)
    resolved["identity"] = identity(resolved)
    lock = out / "resolved-config.json"
    if not lock.is_file() and any(path.name not in {"run.lock", "status.json", "progress.jsonl"} for path in out.iterdir()):
        raise ValueError("KL gameplay evidence exists without a resolved identity")
    improve.lock_json(lock, resolved)
    return resolved, snapshot, reference, protocol, boards


def _report(out, resolved, reference, rows, protocol):
    seeds = resolved["seeds"]
    if len(rows) != COUNT or [row["seed"] for row in rows] != seeds:
        raise ValueError("The KL comparison must cover all ten authorized seeds")
    paired = scale._paired(reference, rows)
    pairs = list(zip(reference, rows, strict=True))
    for tile in scale.THRESHOLDS:
        paired["thresholds"][str(tile)].update(
            candidate_only_seeds=[right["seed"] for left, right in pairs if left["max_tile"] < tile <= right["max_tile"]],
            reference_only_seeds=[left["seed"] for left, right in pairs if right["max_tile"] < tile <= left["max_tile"]])
    paired["scores"] = [dict(seed=left["seed"], reference=left["score"], candidate=right["score"],
                             difference=right["score"] - left["score"]) for left, right in pairs]
    results = {BASELINE: reference, ARM: rows}
    return dict(status="completed", stage="fixed_10", complete=True, identity=resolved["identity"], seeds=seeds,
                candidate_id=ARM, reference_id=BASELINE, reference_source=resolved["baseline"],
                reference_identity=resolved["baseline_gameplay_identity"], inference=protocol, results=results,
                metrics={arm: scale._observations(games) for arm, games in results.items()}, paired=paired,
                candidate_episode_sha256={str(seed): digest(out / ARM / str(seed) / "result.json") for seed in seeds},
                candidate_games=COUNT, newly_evaluated_games=COUNT, reference_games_reused=COUNT,
                total_completed_games=2 * COUNT, gameplay_dev_seeds_used=COUNT, final_test_seeds_used=0)


def run(config, baseline, training_out, candidate, out, deadline):
    """Run or resume exactly ten KL=0 games. The caller owns CUDA and the budget."""
    source, training_out, out = (Path(path).resolve() for path in (baseline, training_out, out))
    protected = (source, *(Path(config[key]).resolve() for key in PATHS))
    if training_out.is_relative_to(out) or any(out.is_relative_to(path) or path.is_relative_to(out) for path in protected):
        raise ValueError("KL gameplay requires an output directory separate from its input evidence")
    out.mkdir(parents=True, exist_ok=True)
    with RunLock(out):
        return _run_locked(config, source, training_out, candidate, out, deadline)


def _run_locked(config, source, training_out, candidate, out, deadline):
    target = out / "result.json"
    previous = improve.read_json(target)
    completed = previous is not None
    events = gameplay.Events(out)
    rows = {ARM: []}
    try:
        if completed and previous["status"] != "completed":
            raise ValueError("Unexpected saved KL gameplay result status")
        gameplay.check_deadline(deadline)
        resolved, snapshot, reference, old_protocol, boards = _resolve_inputs(config, source, training_out, candidate, out)
        started = scale._started_seeds(out, resolved)[ARM]
        rows = gameplay.collect_results(out, resolved)
        protocol_path = out / "inference-plan.json"
        protocol = improve.read_json(protocol_path)
        if protocol is not None:
            scale._validate_protocol(protocol, resolved, old_protocol)
        elif started or completed:
            raise ValueError("KL gameplay episodes require a sealed inference protocol")
        if len(rows[ARM]) != COUNT:
            if completed:
                raise ValueError("Completed KL gameplay is missing one or more of its ten authorized episodes")
            engine, protocol = scale._load_engine(out, resolved, old_protocol, boards, events, deadline)
            scale._play_stage(out, resolved, [ARM], rows, COUNT, engine, events, deadline)
            rows = gameplay.collect_results(out, resolved)
        gameplay.check_deadline(deadline)
        scale._verify_inputs(resolved, snapshot)
        report = _report(out, resolved, reference, rows[ARM], protocol)
        if completed:
            if previous != canonical(report):
                raise ValueError("Completed KL gameplay result differs from replayed episodes")
        else:
            write(target, report)
            events.emit("completed", status="completed", stage="fixed_10", games=COUNT, total=COUNT,
                        reference_games_reused=COUNT)
        return report
    except gameplay.BudgetStop as error:
        games = len(rows[ARM])
        if not completed:
            events.emit("budget_stop", status="stopped", games=games)
        return dict(status="verification_budget_stopped" if completed else "budget_stopped", complete=False,
                    reason=str(error), candidate_games=games, resume_required=True, final_test_seeds_used=0)
    except BaseException as error:
        if not completed:
            events.emit("error", status="error", error_type=type(error).__name__, message=str(error)[:500])
        raise
