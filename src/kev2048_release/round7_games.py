"""Fixed-seed development games for the five matched training sizes."""

from copy import deepcopy
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from . import experiment, gameplay, gameplay_baseline, improve, improve_gameplay, staged_gameplay
from .data import digest, read, write
from .feature_cache import frozen_inputs
from .gameplay_metrics import aggregate, wilson95
from .preparation import RunLock, identity
from .round7_growth import B18, GATES, SIZES, STAGES, arm_id


REFERENCE_ARMS = ("official", "lr8e-5-kl003", "lr8e-5-kl015")
THRESHOLDS = (128, 256, 512, 1024, 2048)
VECTOR_FIELDS = tuple(f"n{tile}" for tile in THRESHOLDS) + ("score_median",)


def _observations(rows):
    scores = aggregate(rows)
    counts = {f"n{tile}": sum(row["max_tile"] >= tile for row in rows) for tile in THRESHOLDS}
    return dict(n=len(rows), **counts, score_median=scores["score_median"], score_mean=scores["score_mean"],
                thresholds={str(tile): wilson95(counts[f"n{tile}"], len(rows)) for tile in THRESHOLDS})


def _stage_decision(count, metrics):
    if metrics["n"] != count:
        raise ValueError("A gameplay decision requires the complete authorized prefix")
    rule = GATES[str(count)]
    pass_128 = metrics["n128"] >= rule["min_128"]
    pass_256 = metrics["n256"] >= rule["min_256"]
    passed = pass_128 and pass_256
    return dict(min_n128=rule["min_128"], min_n256=rule["min_256"], n128_passed=pass_128,
                n256_passed=pass_256, promote=passed if count < 100 else False,
                stage_target_met=passed if count == 100 else None)


def _paired(reference, candidate):
    pairs = list(zip(reference, candidate, strict=True))
    if not pairs or any(left["seed"] != right["seed"] for left, right in pairs):
        raise ValueError("Paired scale metrics require identical ordered seeds")
    tiles = {}
    for tile in THRESHOLDS:
        outcomes = [(left["max_tile"] >= tile, right["max_tile"] >= tile) for left, right in pairs]
        candidate_only = outcomes.count((False, True))
        reference_only = outcomes.count((True, False))
        tiles[str(tile)] = dict(candidate_only=candidate_only, reference_only=reference_only,
                                both=outcomes.count((True, True)), neither=outcomes.count((False, False)),
                                delta_count=candidate_only - reference_only)
    score_differences = [right["score"] - left["score"] for left, right in pairs]
    return dict(n=len(pairs), thresholds=tiles, score_median_difference=median(score_differences),
                score_wins=sum(value > 0 for value in score_differences),
                score_ties=sum(value == 0 for value in score_differences),
                score_losses=sum(value < 0 for value in score_differences))


def _pin(files, path, expected=None):
    path = Path(path).resolve()
    actual = digest(path)
    if (expected is not None and actual != expected) or (str(path) in files and files[str(path)] != actual):
        raise ValueError(f"Scale gameplay input changed: {path}")
    files[str(path)] = actual


def _reference_inputs(config, deadline):
    from .round6_b18 import EPOCH, SOURCE_SHA

    source = Path(config["reference_run"]).resolve()
    b18 = Path(config["b18_run"]).resolve()
    old = staged_gameplay.read_object(source / "resolved-config.json")
    settings = improve_gameplay._settings(config, old["config"])
    archived = staged_gameplay.read_object(b18 / "result.json")
    archived_games = staged_gameplay.read_object(b18 / "gameplay" / "result.json")
    selection = staged_gameplay.read_object(b18 / "selection.json")
    if (archived.get("status") != "completed" or archived.get("final_test_seeds_used") != 0
            or archived.get("candidate_games") != 30 or archived.get("gameplay") != archived_games
            or archived.get("identity") != selection.get("identity")
            or archived_games.get("status") != "completed" or archived_games.get("candidate_games") != 30
            or archived_games.get("stage") != "screened_out_30" or selection["candidate"]["id"] != B18
            or selection["candidate"]["best_epoch"] != EPOCH
            or selection["research_exception"]["source_state_sha256"] != SOURCE_SHA):
        raise ValueError("The completed, sealed 30-game B18 comparison is required")
    b18_artifacts = ("resolved-config.json", "export.json", "selection.json", "dev-predictions.json", "gameplay/result.json")
    if set(archived["artifacts"]) != set(b18_artifacts):
        raise ValueError("Archived B18 is missing sealed evidence")
    files = {}
    for name, expected in archived["artifacts"].items():
        _pin(files, b18 / name, expected)
    _pin(files, b18 / "result.json")

    # The prechecked completed report takes the old verifier's replay-only path.
    # That path also validates the original 100 episodes for each of the three reference arms.
    audited = improve_gameplay.run(config, b18, selection["candidate"], b18 / "gameplay",
                                   deadline, resume=True, quick=True)
    if audited["status"] == "verification_budget_stopped":
        raise gameplay.BudgetStop(audited["reason"])
    if staged_gameplay.canonical(audited) != archived_games:
        raise ValueError("Archived B18 report differs from its replayed evidence")
    for name, expected in audited["reference_source_files"].items():
        _pin(files, source / name, expected)
    protocol = staged_gameplay.read_object(source / "inference-plan.json")
    old_report = staged_gameplay.read_object(source / "result.json")
    old_rows = old_report["results"]
    b18_rows = archived_games["results"][B18]
    seeds = old["seeds"]
    if (set(old_rows) != set(REFERENCE_ARMS) or len(seeds) != 100
            or any([row["seed"] for row in rows] != seeds for rows in old_rows.values())
            or [row["seed"] for row in b18_rows] != seeds[:30]
            or [sum(row["max_tile"] >= tile for row in b18_rows[:10]) for tile in (128, 256)] != [9, 5]
            or [sum(row["max_tile"] >= tile for row in b18_rows) for tile in (128, 256)] != [26, 14]):
        raise ValueError("Reference results differ from the fixed paired seeds and locked B18 thresholds")

    for name in ("resolved-config.json", "inference-plan.json", "quick-screening-decision.json",
                 "screening-decision.json", "screening-30.json"):
        _pin(files, b18 / "gameplay" / name)
    for arm, expected in old["checkpoint_files"].items():
        for name, sha in expected.items():
            _pin(files, Path(old["checkpoints"][arm]) / name, sha)
    for name, sha in selection["candidate"]["checkpoint_files"].items():
        _pin(files, Path(selection["candidate"]["checkpoint"]) / name, sha)
    for root, arms in ((source, old_rows), (b18 / "gameplay", {B18: b18_rows})):
        for arm, rows in arms.items():
            for row in rows:
                directory = root / arm / str(row["seed"])
                if arm == B18:
                    sha = archived_games["candidate_episode_sha256"][str(row["seed"])]
                else:
                    name = str((directory / "result.json").relative_to(root))
                    sha = old_report["episode_result_sha256"][name]
                _pin(files, directory / "result.json", sha)
                _pin(files, directory / "identity.json")
                files[str((directory / "moves.jsonl").resolve())] = row["moves_sha256"]
    return settings, old, protocol, {**old_rows, B18: b18_rows}, files


def _resolve_inputs(config, training_out, candidates, out, deadline):
    if tuple(config["sizes"]) != SIZES or len(candidates) != len(SIZES):
        raise ValueError("Scale evaluation requires the predeclared five training sizes")
    training_file = training_out / "resolved-config.json"
    selection_file = training_out / "gameplay-candidates.json"
    training = staged_gameplay.read_object(training_file)
    manifest = staged_gameplay.read_object(selection_file)
    if (training.get("identity") != identity({key: value for key, value in training.items() if key != "identity"})
            or manifest != dict(identity=training["identity"], candidates=candidates, final_test_seeds_used=0)):
        raise ValueError("Scale gameplay candidates differ from the locked training plan")
    settings, old, protocol, references, files = _reference_inputs(config, deadline)
    previous_training = Path(old["config"]["experiment"]) / "resolved-config.json"
    old_training = staged_gameplay.read_object(previous_training)
    dev_path = Path(config["data"]).resolve() / "dev.jsonl"
    _pin(files, previous_training)
    _pin(files, dev_path, old_training["data_files"]["dev.jsonl"])
    _pin(files, Path(config["preparation"]) / "plan.json", old["plan_sha256"])
    _pin(files, training_file)
    _pin(files, selection_file)
    rows = read(dev_path)
    indices = sorted(set(experiment.stratified_indices(rows, 32) + experiment.stratified_indices(rows, 128)))
    if (len(rows) != 2000 or indices != protocol["probe_indices"]
            or identity([rows[i] for i in indices]) != protocol["probe_sha256"]):
        raise ValueError("Scale gameplay requires the same original-order development probes")

    checkpoints, checkpoint_files, predictions = {}, {}, {}
    for size, candidate in zip(SIZES, candidates, strict=True):
        arm = arm_id(size)
        if (candidate["id"] != arm or candidate["train_rows"] != size
                or candidate["training_kind"] != "head"):
            raise ValueError("Expected one head-only candidate for each predeclared training size")
        checkpoint, prediction, hashes = improve_gameplay._candidate_files(
            training_out, candidate, old["checkpoint_files"]["official"])
        if checkpoint.is_relative_to(out) or out.is_relative_to(checkpoint) or prediction.is_relative_to(out):
            raise ValueError("Scale gameplay output and trained candidate files must be separate")
        checkpoints[arm], checkpoint_files[arm], predictions[arm] = str(checkpoint), hashes, str(prediction)
        for name, expected in hashes.items():
            _pin(files, checkpoint / name, expected)
        _pin(files, prediction, candidate["predictions_sha256"])

    code = set(old["implementation_sha256"]) | {"round7_games.py", "round7_growth.py", "improve_gameplay.py", "staged_gameplay.py",
                                                   "gameplay_baseline.py", "gameplay_completed.py", "preparation.py"}
    for name in code:
        _pin(files, Path(__file__).with_name(name))
    snapshot = frozen_inputs(Path(settings["base"]), Path(settings["official"]))
    resolved = dict(schema_version=1, config=settings, seeds=old["seeds"], screening_seeds=old["screening_seeds"],
                    final_seed_list_sha256=old["final_seed_list_sha256"], final_test_seeds_used=0,
                    cap=old["cap"], target_tile=old["target_tile"], dtype=old["dtype"], temperature=old["temperature"],
                    candidates=list(checkpoints), sizes=list(SIZES), checkpoints=checkpoints,
                    checkpoint_files=checkpoint_files, predictions=predictions,
                    training_identity=training["identity"], reference_identity=old["identity"],
                    reference_run=str(Path(config["reference_run"]).resolve()), b18_run=str(Path(config["b18_run"]).resolve()),
                    reference_environment=gameplay_baseline.gate_environment(protocol), inputs_sha256=files,
                    rules=GATES, milestones=list(STAGES))
    resolved["identity"] = identity(resolved)
    lock = out / "resolved-config.json"
    if not lock.is_file() and any(path.name not in {"run.lock", "progress.jsonl", "status.json"} for path in out.iterdir()):
        raise ValueError("Scale gameplay evidence exists without a resolved identity")
    improve.lock_json(lock, resolved)
    return resolved, snapshot, references, protocol, rows


def _verify_inputs(resolved, snapshot):
    settings = resolved["config"]
    if snapshot != frozen_inputs(Path(settings["base"]), Path(settings["official"])):
        raise ValueError("The shared scale gameplay encoder changed during the run")
    for path, expected in resolved["inputs_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"Locked scale gameplay input changed: {path}")


def _validate_protocol(protocol, resolved, reference):
    arms = resolved["candidates"]
    if protocol.get("live_arms") != arms or any(set(protocol.get(key, {})) != set(arms)
            for key in ("official_reload", "training_predictions", "batch_parity")):
        raise ValueError("Scale inference protocol lacks one or more locked candidate heads")
    for arm in arms:
        per_arm_config = dict(resolved["config"], candidate_id=arm)
        improve_gameplay._validate_protocol(dict(protocol, live_arms=[arm]),
            dict(resolved, config=per_arm_config, training_kind="head"), reference)


def _load_engine(out, resolved, reference, rows, events, deadline):
    import torch
    from kev.checkpoint import read_meta
    from . import native

    config = resolved["config"]
    gameplay.check_deadline(deadline)
    if gameplay_baseline.encoder_environment(config) != resolved["reference_environment"]:
        raise ValueError("CUDA/Kev environment differs from the archived comparisons")
    events.emit("loading_model", arm="shared_scale_encoder")
    tok, model, official_meta = native.local_model(Path(config["base"]), Path(config["official"]), config["device"])
    original_head = model.head
    if (model.training or any(parameter.requires_grad for parameter in model.parameters())
            or original_head.temperature != 1.0):
        raise ValueError("Scale gameplay requires a frozen FP32 model at temperature 1")
    encoder = native._encoding_identity(tok, model, official_meta, config["device"])
    if encoder != reference["encoder"]:
        raise ValueError("Shared scale encoder differs from the original single-board protocol")

    indices = reference["probe_indices"]
    probes = [rows[i] for i in indices]
    features, batched = [], []
    for offset in range(0, len(probes), 8):
        gameplay.check_deadline(deadline)
        batch = probes[offset:offset + 8]
        features.extend(experiment.official_features(tok, model, batch))
        batched.extend(native.hidden(tok, model, batch))

    heads, training_checks, native_checks, batch_checks = {}, {}, {}, {}
    meta_keys = ("head_dim", "lora", "option_isolation", "special_embeddings", "weights_dtype", "weights")
    try:
        for arm, checkpoint in resolved["checkpoints"].items():
            gameplay.check_deadline(deadline)
            meta = read_meta(checkpoint)
            if (any(getattr(meta, key) != getattr(official_meta, key) for key in meta_keys)
                    or meta.temperature != 1.0 or not meta.head
                    or any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in meta.head.values())):
                raise ValueError(f"Invalid frozen head or shared encoder metadata for {arm}")
            head = deepcopy(original_head)
            head.load_state_dict(meta.head)
            heads[arm] = model.head = head
            expected = improve_gameplay._checked_predictions(resolved["predictions"][arm], rows, indices)
            with torch.no_grad():
                actual = [head(q, k).softmax(-1).cpu().tolist() for q, k in features]
                diagnostic = [head(q, k).softmax(-1).cpu().tolist() for q, k in batched]
            predictions = [dict(predicted=row["valid_moves"][max(range(len(p)), key=p.__getitem__)], probabilities=p)
                           for row, p in zip(probes, actual, strict=True)]
            training_checks[arm] = experiment.assert_prediction_parity(expected, predictions)
            native_checks[arm] = native.parity(tok, model, probes, features)
            batch_checks[arm] = gameplay.batch_gate(actual, diagnostic, probes)
    finally:
        model.head = original_head

    protocol = dict(identity=resolved["identity"], mode="official_prefix_single", selected_batch_size=1,
                    requested_batch_size=config["requested_batch_size"], probe_indices=indices, encoder=encoder,
                    probe_sha256=identity(probes), shared_frozen_encoder=True, live_arms=resolved["candidates"],
                    official_reload=native_checks, training_predictions=training_checks, batch_parity=batch_checks)
    _validate_protocol(protocol, resolved, reference)
    improve.lock_json(out / "inference-plan.json", protocol)
    events.emit("inference_gate", batch_size=1, mode=protocol["mode"], checks=batch_checks)
    return gameplay.PolicyEngine(tok, model, heads, 1, config["feature_lru_size"], deadline), protocol


def _stage_report(out, resolved, reference, rows, arms, count):
    seeds = resolved["seeds"][:count]
    eligible_reference = {arm: cert for arm, cert in reference.items() if len(cert) >= count}
    reused = {arm: staged_gameplay.select_rows(cert, seeds) for arm, cert in eligible_reference.items()}
    own = {arm: staged_gameplay.select_rows(rows[arm], seeds) for arm in arms}
    metrics = {arm: _observations(episodes) for arm, episodes in {**reused, **own}.items()}
    decisions = {arm: _stage_decision(count, metrics[arm]) for arm in arms}
    paired = {arm: {other: _paired(comparison, own[arm])
                   for other, comparison in {**reused, **own}.items() if other != arm} for arm in arms}
    return dict(identity=resolved["identity"], seeds=seeds, n=count, arms=arms, metrics=metrics,
                vector_fields=list(VECTOR_FIELDS), vectors={arm: [stats[field] for field in VECTOR_FIELDS]
                                                            for arm, stats in metrics.items()},
                decisions=decisions, paired=paired, reference_arms=list(reused),
                candidate_episode_sha256={arm: {str(seed): digest(out / arm / str(seed) / "result.json")
                                                for seed in seeds} for arm in arms})


def _started_seeds(out, resolved):
    arms = resolved["candidates"]
    if any(path.is_dir() and path.name not in arms for path in out.iterdir()):
        raise ValueError("Unexpected arm directory in scale gameplay")
    allowed = {str(seed): seed for seed in resolved["seeds"]}
    result = {arm: set() for arm in arms}
    for arm in arms:
        directory = out / arm
        if directory.exists():
            for path in directory.iterdir():
                if not path.is_dir() or path.name not in allowed:
                    raise ValueError("Unexpected candidate seed directory in scale gameplay")
                result[arm].add(allowed[path.name])
    return result


def _restore_stages(out, resolved, reference, rows, *, completed):
    arms = resolved["candidates"]
    ceilings = {arm: STAGES[0] for arm in arms}
    reports = {}
    existing = {count for count in STAGES if (out / f"stage-{count}.json").exists()}
    for count, next_count in zip(STAGES, (*STAGES[1:], None), strict=True):
        if not arms:
            break
        if count not in existing:
            if completed:
                raise ValueError("Completed scale gameplay is missing a sealed stage")
            break
        report = _stage_report(out, resolved, reference, rows, arms, count)
        if staged_gameplay.read_object(out / f"stage-{count}.json") != report:
            raise ValueError(f"Sealed scale gameplay stage {count} differs from its replayed episodes")
        reports[count] = report
        arms = [arm for arm in arms if report["decisions"][arm]["promote"]]
        ceilings.update({arm: next_count for arm in arms})
    if set(reports) != existing:
        raise ValueError("A later scale gameplay decision exists without an earlier promotion")
    if any(seeds.difference(resolved["seeds"][:ceilings[arm]])
           for arm, seeds in _started_seeds(out, resolved).items()):
        raise ValueError("A later scale gameplay seed was started without a sealed promotion")
    return reports, arms


def _play_stage(out, resolved, arms, rows, count, engine, events, deadline):
    target = count * len(arms) + sum(len(games) for arm, games in rows.items() if arm not in arms)
    for arm in arms:
        done = {row["seed"] for row in rows[arm]}
        pending = [seed for seed in resolved["seeds"][:count] if seed not in done]
        if not pending:
            continue
        run = dict(resolved, config=dict(resolved["config"], candidate_id=arm))
        other_completed = sum(len(games) for other, games in rows.items() if other != arm)

        def emit(phase, **fields):
            if phase in ("episode_completed", "gameplay"):
                fields.update(arm=arm, arm_games=fields["games"], games=other_completed + fields["games"],
                              total=target, development_stage=count)
            events.emit(phase, **fields)

        gameplay.check_deadline(deadline)
        staged_gameplay.play_stage(out, run, pending, rows[arm], engine, SimpleNamespace(emit=emit), deadline)


def _report(resolved, references, rows, reports, protocol):
    candidates, results = {}, {}
    for size, arm in zip(resolved["sizes"], resolved["candidates"], strict=True):
        count = len(rows[arm])
        stage = reports[count]
        candidates[arm] = dict(train_rows=size, candidate_games=count,
            stage="full_100" if count == 100 else f"screened_out_{count}", complete=True,
            vector=stage["vectors"][arm], metrics=stage["metrics"][arm], decision=stage["decisions"][arm],
            stage_target_met=stage["decisions"][arm]["stage_target_met"],
            candidate_episode_sha256=stage["candidate_episode_sha256"][arm])
        results[arm] = rows[arm]
    greatest = max(len(records) for records in results.values())
    reused = {arm: records[:greatest] for arm, records in references.items()}
    results = {**reused, **results}
    new_games = sum(item["candidate_games"] for item in candidates.values())
    reused_games = sum(len(records) for records in reused.values())
    return dict(status="completed", stage="scale_development_complete", complete=True,
                identity=resolved["identity"], inference=protocol, candidates=candidates, results=results,
                stages={str(count): report for count, report in reports.items()}, vector_fields=list(VECTOR_FIELDS),
                vectors={arm: item["vector"] for arm, item in candidates.items()},
                candidate_games=new_games, newly_evaluated_games=new_games, reference_games_reused=reused_games,
                total_completed_games=new_games + reused_games, gameplay_dev_seeds_used=greatest,
                final_test_seeds_used=0, target_arms=[arm for arm, item in candidates.items() if item["stage_target_met"]])


def run(config, training_out, candidates, out, deadline, resume=False):
    """Run the group in milestone order. The caller owns GPU configuration and the deadline."""
    training_out, out = Path(training_out).resolve(), Path(out).resolve()
    if training_out.is_relative_to(out) or any(
            out.is_relative_to(path) or path.is_relative_to(out) for path in
            (Path(config[name]).resolve() for name in ("reference_run", "b18_run", "base", "checkpoint", "preparation"))):
        raise ValueError("Scale gameplay needs a separate output directory")
    if resume:
        if not out.is_dir():
            raise ValueError("Resume requires an initialized scale gameplay directory")
    else:
        out.mkdir(parents=True, exist_ok=False)
    with RunLock(out):
        return _run_locked(config, training_out, candidates, out, deadline)


def _run_locked(config, training_out, candidates, out, deadline):
    result_path = out / "result.json"
    prior = improve.read_json(result_path)
    completed = bool(prior and prior["status"] == "completed")
    events = gameplay.Events(out)
    engine = protocol = None
    rows = {}
    try:
        resolved, snapshot, references, old_protocol, boards = _resolve_inputs(
            config, training_out, candidates, out, deadline)
        gameplay.check_deadline(deadline)
        rows = gameplay.collect_results(out, resolved)
        reports, pending = _restore_stages(out, resolved, references, rows, completed=completed)
        protocol_path = out / "inference-plan.json"
        if not protocol_path.is_file() and (reports or any(_started_seeds(out, resolved).values())):
            raise ValueError("Scale gameplay episodes exist without a sealed inference protocol")
        if protocol_path.is_file():
            protocol = staged_gameplay.read_object(protocol_path)
            _validate_protocol(protocol, resolved, old_protocol)
        for count in STAGES[len(reports):]:
            if not pending:
                break
            if any(len(rows[arm]) < count for arm in pending):
                if engine is None:
                    engine, protocol = _load_engine(out, resolved, old_protocol, boards, events, deadline)
                _play_stage(out, resolved, pending, rows, count, engine, events, deadline)
                rows = gameplay.collect_results(out, resolved)
            gameplay.check_deadline(deadline)
            stage = _stage_report(out, resolved, references, rows, pending, count)
            improve.lock_json(out / f"stage-{count}.json", stage)
            reports[count] = stage
            pending = [arm for arm in pending if stage["decisions"][arm]["promote"]]
            events.emit("scale_stage_completed", development_stage=count, games=sum(map(len, rows.values())),
                        advanced=pending, vectors=stage["vectors"])
        _verify_inputs(resolved, snapshot)
        gameplay.check_deadline(deadline)
        report = _report(resolved, references, rows, reports, protocol)
        if completed and prior != staged_gameplay.canonical(report):
            raise ValueError("Completed scale gameplay report differs from replayed evidence")
        if not completed:
            write(result_path, report)
            events.emit("completed", status="completed", stage=report["stage"], games=report["candidate_games"],
                        total=report["candidate_games"], reference_games_reused=report["reference_games_reused"])
        return report
    except gameplay.BudgetStop as error:
        status = "verification_budget_stopped" if completed else "budget_stopped"
        games = sum(map(len, rows.values()))
        if not completed:
            events.emit("budget_stop", status="stopped", games=games)
        return dict(status=status, complete=False, reason=str(error), candidate_games=games,
                    resume_required=True, final_test_seeds_used=0)
    except BaseException as error:
        if not completed:
            events.emit("error", status="error", error_type=type(error).__name__, message=str(error)[:500])
        raise
