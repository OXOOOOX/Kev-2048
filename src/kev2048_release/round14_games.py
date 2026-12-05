"""Evaluate the restored teacher-128 mix against both sealed Round 13 arms."""

from pathlib import Path

from . import experiment, gameplay, gameplay_baseline, improve, improve_gameplay
from . import round7_games as scale
from . import round10_games, round12_games, round13_fresh
from .assets import FILES
from .data import digest, read
from .preparation import RunLock, identity, load_plan
from .staged_gameplay import read_object


ARM = "keep-teacher-128-4000-kl0"
REFERENCES = round13_fresh.ARMS
SEEDS = round13_fresh.SEEDS


def references(fresh_run):
    """Replay the two archived arms and return their checked rows and source hashes."""
    root = Path(fresh_run).resolve()
    folder = root / "gameplay"
    summary = read_object(root / "result.json")
    proof = read_object(root / "verification.json")
    locked = read_object(folder / "resolved-config.json")
    protocol = read_object(folder / "inference-plan.json")
    report = read_object(folder / "result.json")
    if (summary["status"] != "completed" or summary["stage"] != "paired_30"
            or summary["fresh_games"] != 60 or summary["reused_games"] != 0
            or report["status"] != "completed" or report["stage"] != "paired_30"
            or report["fresh_games"] != 60 or report["reused_games"] != 0
            or report["inference"] != protocol or report["all_fresh"]["seeds"] != SEEDS
            or (report["reference_id"], report["candidate_id"]) != REFERENCES
            or locked["identity"] != round10_games._identity(locked)
            or locked["seeds"] != SEEDS or locked["candidates"] != list(REFERENCES)
            or (locked["cap"], locked["target_tile"], locked["dtype"], locked["temperature"])
            != (5000, 2048, "fp32", 1.)
            or any(obj["identity"] != locked["identity"] for obj in (summary, report, proof))
            or any(obj["final_test_seeds_used"] != 0 for obj in (summary, report, locked, proof))
            or proof["status"] != "verified" or proof["replayed_episodes"] != 60
            or proof["shared_openings"] != 30 or proof["seed_pool"] != SEEDS):
        raise ValueError("Only the sealed Round 13 paired thirty-opening archive can be reused")

    files = {}
    scale._pin(files, root / "verification.json")
    scale._pin(files, root / "result.json", proof["files_sha256"]["result.json"])
    for name in ("plan.json", "gameplay/resolved-config.json", "gameplay/inference-plan.json",
                 "gameplay/screen-10.json", "gameplay/result.json"):
        scale._pin(files, root / name, summary["files"][name])
        scale._pin(files, root / name, proof["files_sha256"][name])
    plan = read_object(root / "plan.json")
    if plan["seeds"] != SEEDS or plan["checkpoint_files"] != locked["checkpoint_files"]:
        raise ValueError("Reused runs differ from the registered openings or heads")
    if locked["reference_environment"] != gameplay_baseline.gate_environment(protocol):
        raise ValueError("The archived reference environment differs from the sealed inference protocol")
    scale._validate_protocol(protocol, locked, protocol)
    started = scale._started_seeds(folder, locked)
    if any(seeds != set(SEEDS) for seeds in started.values()):
        raise ValueError("The archived arms must contain exactly the thirty authorized seeds")

    rows = gameplay.collect_results(folder, locked)
    if rows != report["results"] or round12_games.cohort(*(rows[arm] for arm in REFERENCES), SEEDS) != report["all_fresh"]:
        raise ValueError("Archived gameplay results do not match the seeded replay")
    for arm in REFERENCES:
        if sum(row["turn"] for row in rows[arm]) != proof["replayed_steps"][arm]:
            raise ValueError(f"Archived trajectory count differs for {arm}")
        for row in rows[arm]:
            path = folder / arm / str(row["seed"])
            scale._pin(files, path / "identity.json")
            scale._pin(files, path / "moves.jsonl", row["moves_sha256"])
            scale._pin(files, path / "result.json", report["episode_sha256"][arm][str(row["seed"])])
        for name, sha in locked["checkpoint_files"][arm].items():
            scale._pin(files, Path(locked["checkpoints"][arm]) / name, sha)
    for path, sha in locked["inputs_sha256"].items():
        scale._pin(files, Path(path), sha)
    return locked, protocol, rows, files, report["episode_sha256"], plan


def _resolve_inputs(out, training, candidate, folder):
    if (training["identity"] != round10_games._identity(training) or training["arm"] != ARM
            or training["game_seeds"] != SEEDS or read_object(out / "resolved-config.json") != training):
        raise ValueError("The candidate must match the locked Round 14 training configuration")
    source = Path(training["fresh_run"]).resolve()
    archive, protocol, rows, files, episode_hashes, archived_plan = references(source)
    reference_dirs = [Path(training[key]).resolve() for key in ("baseline_run", "onpolicy_run")]
    if reference_dirs != [Path(path).resolve() for path in archived_plan["source_runs"]]:
        raise ValueError("The reused references differ from the locked training sources")
    config = training["config"]
    settings = improve_gameplay._settings(config, archive["config"])
    prep = Path(config["preparation"]).resolve()
    plan = load_plan(prep)
    final = plan["seeds"]["final_test"]
    if (len(set(final)) != 500 or set(SEEDS).intersection(seed for group in plan["seeds"].values() for seed in group)
            or identity(final) != archive["final_seed_list_sha256"]):
        raise ValueError("A locked development or final-test seed pool changed")
    snapshot, frozen = experiment.frozen_identity(Path(settings["base"]), Path(settings["official"]))
    frozen["checkpoint/head.pt"] = digest(Path(settings["official"]) / "head.pt")
    if frozen != training["frozen_files"]:
        raise ValueError("The official initial head or shared encoder assets changed")
    for root in reference_dirs:
        previous = read_object(root / "resolved-config.json")
        if (previous["training_recipe"] != training["training_recipe"]
                or previous["initial_head_sha256"] != training["initial_head_sha256"]
                or previous["frozen_files"] != frozen):
            raise ValueError("Both reference heads must share the locked training recipe and initialization")

    official = {name: frozen["checkpoint/" + name] for name in ("head.pt", *FILES)}
    checkpoint, predictions, hashes, trial = round10_games._checkpoint(
        candidate, ARM, out, training["identity"], official, files, folder
    )
    if (trial["hyperparameters"] != training["training_recipe"]
            or trial["initial_head_sha256"] != training["initial_head_sha256"]
            or trial["final_test_seeds_used"] != 0):
        raise ValueError("The candidate trial differs from the locked training recipe")
    scale._pin(files, out / "resolved-config.json")
    scale._pin(files, Path(__file__))
    published = out / "candidate.json"
    if published.is_file():
        expected = dict(identity=training["identity"], candidate=candidate, final_test_seeds_used=0)
        if read_object(published) != expected:
            raise ValueError("Candidate selection differs from the published checkpoint manifest")
        scale._pin(files, published)
    dev_path = Path(config["data"]) / "dev.jsonl"
    scale._pin(files, dev_path)
    boards = read(dev_path)
    indices = sorted(set(experiment.stratified_indices(boards, 32) + experiment.stratified_indices(boards, 128)))
    if (len(boards) != 2000 or indices != protocol["probe_indices"]
            or identity([boards[i] for i in indices]) != protocol["probe_sha256"]):
        raise ValueError("The archived single-board parity probes changed")

    locked = dict(
        schema_version=1, config=settings, seeds=SEEDS, screening_seeds=SEEDS, candidates=[ARM],
        checkpoints={ARM: checkpoint}, checkpoint_files={ARM: hashes}, predictions={ARM: predictions},
        candidate=candidate, training_identity=training["identity"], reference_run=str(source),
        reference_identity=archive["identity"], reference_arms=list(REFERENCES), reference_episode_sha256=episode_hashes,
        reference_environment=archive["reference_environment"], inputs_sha256=files,
        cap=archive["cap"], target_tile=archive["target_tile"], dtype=archive["dtype"], temperature=archive["temperature"],
        final_seed_list_sha256=archive["final_seed_list_sha256"], final_test_seeds_used=0,
        fresh_games=30, reference_games_reused=60, adaptive_screening=False,
    )
    locked["identity"] = identity(locked)
    path = folder / "resolved-config.json"
    if not path.is_file() and any(p.name not in {"run.lock", "status.json", "progress.jsonl"} for p in folder.iterdir()):
        raise ValueError("Gameplay evidence lacks its locked configuration")
    improve.lock_json(path, locked)
    return locked, snapshot, protocol, boards, rows


def _comparisons(reference, fresh):
    result = {}
    for arm in REFERENCES:
        batches = {}
        for name, begin, end in (("initial_10", 0, 10), ("additional_20", 10, 30), ("all_30", 0, 30)):
            batch = round12_games.cohort(reference[arm][begin:end], fresh[begin:end], SEEDS[begin:end])
            baseline, candidate = batch["metrics"].values()
            batch["metrics"] = {arm: baseline, ARM: candidate}
            batches[name] = batch
        result[arm] = batches
    return result


def _report(folder, locked, protocol, reference, fresh):
    comparisons = _comparisons(reference, fresh)
    metrics = {arm: comparisons[arm]["all_30"]["metrics"][arm] for arm in REFERENCES}
    metrics[ARM] = comparisons[REFERENCES[0]]["all_30"]["metrics"][ARM]
    hashes = {str(seed): digest(folder / ARM / str(seed) / "result.json") for seed in SEEDS}
    return dict(
        status="completed", stage="fixed_paired_30", identity=locked["identity"], seeds=SEEDS,
        reference_ids=list(REFERENCES), candidate_id=ARM, inference=protocol, metrics=metrics,
        comparisons=comparisons, results={**reference, ARM: fresh}, episode_sha256={ARM: hashes},
        reference_episode_sha256=locked["reference_episode_sha256"], candidate_games=30, fresh_games=30,
        reused_games=60, reference_games_reused=60, total_completed_games=90,
        gameplay_dev_seeds_used=30, final_test_seeds_used=0,
        randomness="Each policy independently uses the same opening seed and can visit different later states.",
        interpretation="Paired comparison on the Round 13 development openings.",
    )


def run(out, resolved, candidate, deadline):
    """Play or resume only the new candidate. The caller configures CUDA and owns the budget."""
    out = Path(out).resolve()
    protected = [Path(resolved[key]).resolve() for key in ("baseline_run", "onpolicy_run", "fresh_run")]
    protected += [Path(resolved["config"][key]).resolve() for key in ("base", "checkpoint", "preparation", "data")]
    if any(out.is_relative_to(path) or path.is_relative_to(out) for path in protected):
        raise ValueError("The Round 14 output must be separate from archived inputs")
    folder = out / "gameplay"
    folder.mkdir(parents=True, exist_ok=True)
    with RunLock(folder):
        previous = improve.read_json(folder / "result.json")
        events = gameplay.Events(folder)
        rows = {ARM: []}
        try:
            gameplay.check_deadline(deadline)
            locked, snapshot, reference_protocol, boards, reference = _resolve_inputs(out, resolved, candidate, folder)
            started = scale._started_seeds(folder, locked)
            protocol = improve.read_json(folder / "inference-plan.json")
            if protocol:
                scale._validate_protocol(protocol, locked, reference_protocol)
            elif previous or any(started.values()):
                raise ValueError("Saved games require their original single-board inference protocol")
            rows = gameplay.collect_results(folder, locked)
            if len(rows[ARM]) != len(SEEDS):
                if previous:
                    raise ValueError("A completed comparison is missing one or more new episodes")
                engine, protocol = scale._load_engine(folder, locked, reference_protocol, boards, events, deadline)
                scale._play_stage(folder, locked, [ARM], rows, len(SEEDS), engine, events, deadline)
                rows = gameplay.collect_results(folder, locked)
            gameplay.check_deadline(deadline)
            scale._verify_inputs(locked, snapshot)
            report = _report(folder, locked, protocol, reference, rows[ARM])
            improve.lock_json(folder / "result.json", report)
            if previous is None:
                events.emit("completed", status="completed", games=30, reused_games=60, total_games=90)
            return report
        except gameplay.BudgetStop as error:
            if previous is None:
                events.emit("budget_stop", status="stopped", games=len(rows[ARM]))
            return dict(status="verification_budget_stopped" if previous else "budget_stopped", reason=str(error),
                        candidate_games=len(rows[ARM]), resume_required=True, final_test_seeds_used=0)
        except BaseException as error:
            if previous is None:
                events.emit("error", status="error", error_type=type(error).__name__, message=str(error)[:500])
            raise
