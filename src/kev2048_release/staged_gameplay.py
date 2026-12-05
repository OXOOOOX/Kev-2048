"""Screen one new checkpoint against sealed development games, then expand on improvement."""

import json
import os
from pathlib import Path
import re
import time

from . import gameplay, gameplay_baseline, gameplay_completed
from .assets import FILES
from .data import digest, write
from .experiment import completed_trial
from .gameplay_episode import Episode
from .gameplay_metrics import aggregate, summarize
from .preparation import Budget, RunLock, identity, load_plan, stop_reason


def canonical(value):
    return json.loads(json.dumps(value, allow_nan=False))


def read_object(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object: " + str(path))
    return value


def load_config(path):
    config = read_object(path)
    keys = {"schema_version", "preparation", "reference_run", "experiment", "candidate_trial",
            "candidate_id", "base", "official", "device", "threads", "requested_batch_size",
            "feature_lru_size", "seed_group_size", "max_runtime_seconds"}
    if set(config) != keys or config["schema_version"] != 1 or config["device"] != "cuda":
        raise ValueError("Expected staged gameplay schema v1 and explicit CUDA")
    for name in ("preparation", "reference_run", "experiment", "base", "official"):
        config[name] = str(Path(config[name]).resolve())
    for name in ("candidate_trial", "candidate_id"):
        if not isinstance(config[name], str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", config[name]):
            raise ValueError("Expected a safe candidate/trial ID")
    for name in ("threads", "feature_lru_size", "seed_group_size", "max_runtime_seconds"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError("Expected positive integer: " + name)
    if (config["requested_batch_size"] != 8 or config["seed_group_size"] > 32
            or config["feature_lru_size"] < config["seed_group_size"]):
        raise ValueError("Invalid staged inference settings")
    return config


def select_rows(rows, seeds):
    # Validate the full source before selecting the fixed prefix; no duplicate
    # seed can disappear through a dictionary conversion.
    aggregate(rows)
    by_seed = {row["seed"]: row for row in rows}
    if len(seeds) != len(set(seeds)) or not set(seeds).issubset(by_seed):
        raise ValueError("Incomplete or duplicated comparison seed set")
    return [by_seed[seed] for seed in seeds]


def score_vector(rows):
    stats = aggregate(rows)
    return [stats["2048_count"], stats["1024_count"], stats["512_count"], stats["score_median"]]


def screening_decision(reference, candidate, seeds):
    if len(seeds) != 30 or not reference:
        raise ValueError("Screening requires exactly 30 fixed seeds and sealed references")
    candidate = select_rows(candidate, seeds)
    vectors = {arm: score_vector(select_rows(rows, seeds)) for arm, rows in reference.items()}
    strongest = max(vectors.values())
    current = score_vector(candidate)
    return dict(seeds=seeds, n=30, criterion=["reach_2048", "reach_1024", "reach_512", "score_median"],
                reference_vectors=vectors, candidate_vector=current, strongest_reference_vector=strongest,
                strongest_reference_arms=[arm for arm, vector in vectors.items() if vector == strongest],
                promote_to_100=current > strongest, equal_is_improvement=False,
                interpretation="Descriptive development screening, not statistical proof or final acceptance")


def resolve_inputs(config, out, resume):
    source = Path(config["reference_run"])
    old = read_object(source / "resolved-config.json")
    for key in ("preparation", "base", "official", "device", "threads", "requested_batch_size",
                "feature_lru_size", "seed_group_size"):
        if config[key] != old["config"][key]:
            raise ValueError("Reference evaluation settings differ: " + key)
    old, _, snapshot = gameplay.resolve_inputs(old["config"], source, resume=True)
    seeds = gameplay.development_seeds(load_plan(Path(config["preparation"])))
    if old["seeds"] != seeds or old["screening_seeds"] != seeds[:30]:
        raise ValueError("Reference seeds differ from the locked preparation plan")
    report = read_object(source / "result.json")
    protocol = read_object(source / "inference-plan.json")
    if (report.get("status") != "completed" or protocol["mode"] != "official_prefix_single"
            or protocol["selected_batch_size"] != 1):
        raise ValueError("Only a completed official-prefix reference evaluation is reusable")
    reference = gameplay.collect_results(source, old)
    gameplay_completed.validate(source, old, protocol, reference, report)
    if config["candidate_id"] in reference:
        raise ValueError("Candidate ID must not replace a reference arm")
    training = Path(config["experiment"])
    train_inputs = read_object(training / "resolved-config.json")
    trained = read_object(training / "result.json")
    previous_training = read_object(Path(old["config"]["experiment"]) / "resolved-config.json")
    if (train_inputs["identity"] != identity({k: v for k, v in train_inputs.items() if k != "identity"})
            or trained.get("status") != "completed" or trained["identity"] != train_inputs["identity"]
            or train_inputs["runtime"] != old["runtime"]
            or train_inputs["preparation_plan_sha256"] != old["plan_sha256"]
            or train_inputs["data_manifest_sha256"] != previous_training["data_manifest_sha256"]
            or any(train_inputs["config"][key] != config[key] for key in ("base", "preparation"))
            or train_inputs["config"]["checkpoint"] != config["official"]
            or train_inputs["files"] != dict(old["frozen_files"], **{"checkpoint/head.pt": old["checkpoint_files"]["official"]["head.pt"]})
            or train_inputs["training_scope"] != "pointer_head_only"):
        raise ValueError("Candidate training identity, initialization or environment differs")
    for name, sha in train_inputs["implementation_sha256"].items():
        if digest(Path(__file__).with_name(name)) != sha:
            raise ValueError("Candidate training implementation changed: " + name)
    trial_path = training / config["candidate_trial"]
    trial = completed_trial(trial_path, trained["identity"])
    selected = [t for t in trained["trials"] if t["trial"] == config["candidate_trial"]]
    if trial is None or selected != [trial]:
        raise ValueError("Candidate lacks its matching completed training evidence")
    checkpoint = trial_path / "checkpoint"
    finalists = [f for f in trained["finalists"] if f["trial"] == config["candidate_trial"]]
    if (len(finalists) != 1 or Path(finalists[0]["checkpoint"]).resolve() != checkpoint.resolve()
            or finalists[0]["best_epoch"] != trial["best_epoch"]):
        raise ValueError("Candidate must be the explicitly saved finalist checkpoint")
    checkpoint_files = {name: digest(checkpoint / name) for name in ("head.pt", *FILES)}
    if any(checkpoint_files[name] != old["checkpoint_files"]["official"][name] for name in FILES):
        raise ValueError("Candidate must share the exact official frozen encoder and tokenizer")
    paths = {"official": Path(config["official"]), config["candidate_id"]: checkpoint}
    source_files = {name: digest(source / name) for name in
                    ("resolved-config.json", "result.json", "inference-plan.json")}
    code_names = set(old["implementation_sha256"]) | set(train_inputs["implementation_sha256"]) | {
        "staged_gameplay.py", "gameplay_completed.py", "gameplay_baseline.py", "preparation.py"}
    resolved = dict(schema_version=1, config=config, seeds=seeds, screening_seeds=seeds[:30],
        final_test_seeds_used=0, final_seed_list_sha256=old["final_seed_list_sha256"],
        reference_identity=old["identity"], reference_files=source_files,
        reference_episode_hashes=report["episode_result_sha256"], reference_arms=list(reference),
        reference_checkpoints=old["checkpoints"], reference_checkpoint_files=old["checkpoint_files"],
        reference_environment=gameplay_baseline.gate_environment(protocol),
        candidate_training_identity=trained["identity"], candidate_training_rows=trained["train_rows"],
        candidate_training_files={name: digest(training / name) for name in ("resolved-config.json", "result.json")},
        candidate_trial_result_sha256=digest(trial_path / "result.json"),
        checkpoints={arm: str(path.resolve()) for arm, path in paths.items()},
        checkpoint_files={"official": old["checkpoint_files"]["official"], config["candidate_id"]: checkpoint_files},
        implementation_sha256={name: digest(Path(__file__).with_name(name)) for name in sorted(code_names)},
        runtime=old["runtime"], cap=5000, target_tile=2048, dtype="fp32", temperature=1.0,
        gate="strict_lexicographic_improvement_over_all_references_on_first_30")
    resolved["identity"] = identity(resolved)
    target = out / "resolved-config.json"
    if resume:
        if read_object(target) != resolved:
            raise ValueError("Staged evaluation inputs, source evidence or implementation changed")
    else:
        write(target, resolved)
    return resolved, paths, snapshot, reference, protocol


def collect_candidate(out, resolved):
    arm = resolved["config"]["candidate_id"]
    root = out / arm
    if root.exists() and any(p.is_dir() and p.name not in {str(s) for s in resolved["seeds"]} for p in root.iterdir()):
        raise ValueError("Unexpected candidate seed directory")
    rows = []
    for seed in resolved["seeds"]:
        path = root / str(seed)
        if (path / "result.json").exists():
            rows.append(Episode(path, seed, gameplay.episode_metadata(resolved, arm), cap=5000).completed)
    return rows


def verify_unchanged(resolved, reference, snapshot):
    from .feature_cache import frozen_inputs
    config = resolved["config"]
    if snapshot != frozen_inputs(Path(config["base"]), Path(config["official"])):
        raise ValueError("Frozen encoder changed during staged evaluation")
    for arm, folder in resolved["checkpoints"].items():
        for name, sha in resolved["checkpoint_files"][arm].items():
            if digest(Path(folder) / name) != sha:
                raise ValueError("Checkpoint changed during staged evaluation")
    for arm, folder in resolved["reference_checkpoints"].items():
        for name, sha in resolved["reference_checkpoint_files"][arm].items():
            if digest(Path(folder) / name) != sha:
                raise ValueError("Reference checkpoint changed during staged evaluation")
    for name, sha in resolved["implementation_sha256"].items():
        if digest(Path(__file__).with_name(name)) != sha:
            raise ValueError("Implementation changed during staged evaluation")
    training = Path(config["experiment"])
    for name, sha in resolved["candidate_training_files"].items():
        if digest(training / name) != sha:
            raise ValueError("Candidate training report changed")
    if digest(training / config["candidate_trial"] / "result.json") != resolved["candidate_trial_result_sha256"]:
        raise ValueError("Candidate trial report changed")
    source = Path(config["reference_run"])
    for name, sha in resolved["reference_files"].items():
        if digest(source / name) != sha:
            raise ValueError("Reference report changed")
    for relative, sha in resolved["reference_episode_hashes"].items():
        if digest(source / relative) != sha:
            raise ValueError("Reference episode result changed")
    for arm, rows in reference.items():
        for row in rows:
            if digest(source / arm / str(row["seed"]) / "moves.jsonl") != row["moves_sha256"]:
                raise ValueError("Reference trajectory changed")


def lock_screening(out, resolved, reference, rows):
    seeds = resolved["screening_seeds"]
    decision = screening_decision(reference, rows, seeds)
    arm = resolved["config"]["candidate_id"]
    decision.update(identity=resolved["identity"], candidate_arm=arm,
                    candidate_episode_sha256={str(s): digest(out / arm / str(s) / "result.json") for s in seeds})
    path = out / "screening-decision.json"
    if path.exists() and read_object(path) != decision:
        raise ValueError("Persisted screening decision or first-30 evidence changed")
    if not path.exists():
        write(path, decision)
    selected = {name: select_rows(records, seeds) for name, records in reference.items()}
    selected[arm] = select_rows(rows, seeds)
    summary = summarize(selected, baseline="official")
    if not (out / "screening-30.json").exists():
        write(out / "screening-30.json", summary)
    elif read_object(out / "screening-30.json") != canonical(summary):
        raise ValueError("Persisted screening summary changed")
    return decision


def validate_protocol(protocol, resolved, reference_protocol):
    if (protocol.get("identity") != resolved["identity"]
            or protocol.get("mode") != "official_prefix_single"
            or protocol.get("selected_batch_size") != 1 or protocol.get("requested_batch_size") != 8
            or protocol.get("shared_frozen_encoder") is not True
            or protocol.get("encoder") != reference_protocol["encoder"]
            or protocol.get("probe_sha256") != reference_protocol["probe_sha256"]
            or protocol.get("probe_indices") != reference_protocol["probe_indices"]):
        raise ValueError("Inference protocol differs from the sealed reference environment")


def make_report(out, resolved, reference, rows, protocol, decision):
    count = 100 if decision["promote_to_100"] else 30
    seeds = resolved["seeds"][:count]
    if len(rows) != count or {r["seed"] for r in rows} != set(seeds):
        raise ValueError("Candidate does not exactly cover the authorized stage")
    arm = resolved["config"]["candidate_id"]
    results = {name: select_rows(records, seeds) for name, records in reference.items()}
    results[arm] = select_rows(rows, seeds)
    return dict(status="completed", stage="full_100" if count == 100 else "screened_out_30",
        identity=resolved["identity"], candidate_games=count, newly_evaluated_games=count,
        reference_games_reused=count * len(reference), total_completed_games=count * len(results),
        gameplay_dev_seeds_used=count, final_test_seeds_used=0, screening_decision=decision,
        inference=protocol, reference_source=resolved["config"]["reference_run"],
        reference_source_files=resolved["reference_files"], results=results, summary=summarize(results),
        candidate_episode_sha256={str(s): digest(out / arm / str(s) / "result.json") for s in seeds},
        interpretation="Adaptive development comparison; no final test seeds used; reused arms have not been rerun")


def play_stage(out, resolved, seeds, rows, engine, events, deadline):
    arm = resolved["config"]["candidate_id"]
    config = resolved["config"]
    existing = {r["seed"] for r in rows}
    last_progress = time.monotonic()
    for offset in range(0, len(seeds), config["seed_group_size"]):
        active = []
        for seed in seeds[offset:offset+config["seed_group_size"]]:
            episode = Episode(out / arm / str(seed), seed, gameplay.episode_metadata(resolved, arm), cap=5000)
            if episode.completed is not None:
                continue
            if stop_reason(episode.game, 5000):
                if seed not in existing:
                    rows.append(episode.finish())
                    existing.add(seed)
            else:
                active.append((arm, episode))
        while active:
            gameplay.check_deadline(deadline)
            predictions = engine.predict(active)
            remaining = []
            for (name, episode), (action, probabilities, elapsed, hit) in zip(active, predictions, strict=True):
                episode.apply(action, probabilities, inference_seconds=elapsed, cache_hit=hit)
                if stop_reason(episode.game, 5000):
                    record = episode.finish()
                    rows.append(record)
                    existing.add(record["seed"])
                    events.emit("episode_completed", arm=name, seed=record["seed"], games=len(rows),
                        total=30 if seeds == resolved["screening_seeds"] else 100,
                        score=record["score"], max_tile=record["max_tile"], turns=record["turn"], stop=record["stop"])
                else:
                    remaining.append((name, episode))
            active = remaining
            if time.monotonic() - last_progress >= 20:
                events.emit("gameplay", games=len(rows), active_games=len(active), encoded_boards=engine.encoded,
                    active_turn_range=[min(e.game.turn for _, e in active), max(e.game.turn for _, e in active)] if active else [])
                last_progress = time.monotonic()


def run(config_path, out, resume=False, seconds=None):
    config = load_config(config_path)
    out = Path(out).resolve()
    if not resume:
        out.mkdir(parents=True, exist_ok=False)
    elif not (out / "resolved-config.json").is_file():
        raise ValueError("Resume requires an initialized staged evaluation")
    limit = config["max_runtime_seconds"] if seconds is None else seconds
    if type(limit) is not int or limit < 1:
        raise ValueError("Runtime seconds must be a positive integer")
    with RunLock(out), Budget(Path(config["preparation"]), "staged_gameplay_development", limit) as budget:
        events = gameplay.Events(out)
        rows = []
        target = out / "result.json"
        previous = read_object(target) if target.exists() else None
        completed_report = previous if previous and previous.get("status") == "completed" else None
        try:
            resolved, paths, snapshot, reference, old_protocol = resolve_inputs(config, out, resume)
            gameplay.check_deadline(budget.deadline)
            if gameplay_baseline.encoder_environment(config) != resolved["reference_environment"]:
                raise ValueError("CUDA/Kev environment differs from reused reference games")
            rows = collect_candidate(out, resolved)
            decision = None
            first = set(resolved["screening_seeds"])
            if completed_report is not None and (not first.issubset({r["seed"] for r in rows})
                    or not (out / "screening-decision.json").is_file()
                    or not (out / "screening-30.json").is_file()):
                raise ValueError("Completed staged evaluation is missing sealed screening evidence")
            if first.issubset({r["seed"] for r in rows}):
                decision = lock_screening(out, resolved, reference, rows)
            elif any(r["seed"] not in first for r in rows):
                raise ValueError("A later seed was evaluated before completing screening")
            later_started = any((out / config["candidate_id"] / str(s)).exists() for s in resolved["seeds"][30:])
            if later_started and (decision is None or not decision["promote_to_100"]):
                raise ValueError("A later seed was created without a successful screening gate")
            if completed_report is not None and len(rows) != (100 if decision["promote_to_100"] else 30):
                raise ValueError("Completed staged evaluation is missing authorized episodes")
            if decision is not None and (not decision["promote_to_100"] or len(rows) == 100):
                protocol = read_object(out / "inference-plan.json")
            else:
                os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
                from . import native
                from types import SimpleNamespace
                native.configure(SimpleNamespace(device="cuda", threads=config["threads"]))
                tok, model, heads, protocol = gameplay.load_models_and_gate(
                    config, resolved, paths, out, events, budget.deadline)
                validate_protocol(protocol, resolved, old_protocol)
                engine = gameplay.PolicyEngine(tok, model, {config["candidate_id"]: heads[config["candidate_id"]]},
                                               1, config["feature_lru_size"], budget.deadline)
                if decision is None:
                    play_stage(out, resolved, resolved["screening_seeds"], rows, engine, events, budget.deadline)
                    rows = collect_candidate(out, resolved)
                    decision = lock_screening(out, resolved, reference, rows)
                    events.emit("screening_completed", games=30, promote_to_100=decision["promote_to_100"],
                                candidate_vector=decision["candidate_vector"], threshold=decision["strongest_reference_vector"])
                if decision["promote_to_100"]:
                    play_stage(out, resolved, resolved["seeds"][30:], rows, engine, events, budget.deadline)
            validate_protocol(protocol, resolved, old_protocol)
            gameplay.check_deadline(budget.deadline)
            verify_unchanged(resolved, reference, snapshot)
            rows = collect_candidate(out, resolved)
            report = make_report(out, resolved, reference, rows, protocol, decision)
            if completed_report is not None:
                if completed_report != canonical(report):
                    raise ValueError("Completed staged report differs from verified episodes")
            else:
                write(target, report)
            events.emit("completed", status="completed", games=len(rows), stage=report["stage"],
                        reference_games_reused=report["reference_games_reused"], resumed=resume)
            return report
        except gameplay.BudgetStop as error:
            report = dict(status="verification_budget_stopped" if completed_report is not None else "budget_stopped",
                          resume_required=True, candidate_games=len(rows),
                          final_test_seeds_used=0, reason=str(error))
            if completed_report is None:
                write(target, report)
            events.emit("verification_budget_stop" if completed_report is not None else "budget_stop",
                        status="stopped", games=len(rows))
            return report
        except BaseException as error:
            events.emit("error", status="error", error_type=type(error).__name__, message=str(error)[:500])
            raise
