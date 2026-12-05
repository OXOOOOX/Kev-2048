"""Evaluate the selected improvement with the sealed official and 2k comparisons."""

import json
import math
from pathlib import Path
import re
from types import SimpleNamespace

from . import gameplay, gameplay_baseline, gameplay_completed, staged_gameplay as staged
from .assets import FILES
from .data import digest, read, write
from .experiment import assert_prediction_parity, official_features, stratified_indices
from .feature_cache import frozen_inputs
from .game import flatten, legal
from .gameplay_metrics import summarize
from .preparation import RunLock, identity


_REFERENCE_FILES = ("resolved-config.json", "inference-plan.json", "result.json")
_TRAINING_FILES = ("resolved-config.json", "selection.json")
_MODEL_FILES = ("head.pt", *FILES)
_QUICK_REFERENCE = "lr8e-5-kl015"
_QUICK_DECISION_FILE = "quick-screening-decision.json"


def _hashes(folder, names):
    return {name: digest(folder / name) for name in names}


def _settings(config, old_config):
    expected = {"base": str(Path(config["base"]).resolve()),
                "preparation": str(Path(config["preparation"]).resolve()),
                "official": str(Path(config["checkpoint"]).resolve()),
                "device": config["device"], "threads": config["threads"]}
    if any(old_config[key] != value for key, value in expected.items()):
        raise ValueError("Reference evaluation settings differ from the improvement run")
    return {**expected, **{key: old_config[key] for key in
            ("requested_batch_size", "feature_lru_size", "seed_group_size")}}


def _training_selection(training_out, candidate, old, previous_training):
    train = staged.read_object(training_out / "resolved-config.json")
    selection = staged.read_object(training_out / "selection.json")
    if (train["identity"] != identity({k: v for k, v in train.items() if k != "identity"})
            or selection.get("identity") != train["identity"] or selection.get("candidate") != candidate
            or train["runtime"] != old["runtime"] or train["preparation_plan_sha256"] != old["plan_sha256"]
            or train["files"] != dict(old["frozen_files"], **{"checkpoint/head.pt": old["checkpoint_files"]["official"]["head.pt"]})
            or train["data_files"]["dev.jsonl"] != previous_training["data_files"]["dev.jsonl"]):
        raise ValueError("Selection, original weights or development data differ from the locked training inputs")
    for name, sha in train["implementation_sha256"].items():
        if digest(Path(__file__).with_name(name)) != sha:
            raise ValueError("Candidate training implementation changed: " + name)
    return train


def _candidate_files(training_out, candidate, official_files):
    checkpoint = Path(candidate["checkpoint"]).resolve()
    predictions = Path(candidate["predictions"]).resolve()
    if not all(path.is_relative_to(training_out) for path in (checkpoint, predictions)):
        raise ValueError("Candidate checkpoint and predictions must belong to the improvement run")
    files = _hashes(checkpoint, _MODEL_FILES)
    if files != candidate["checkpoint_files"] or digest(predictions) != candidate["predictions_sha256"]:
        raise ValueError("Selected candidate checkpoint or predictions changed")
    if candidate["training_kind"] == "head":
        unchanged = FILES
    elif candidate["training_kind"] == "lora":
        unchanged = ("tokenizer.json", "tokenizer_config.json")
        if files["adapter_model.safetensors"] == official_files["adapter_model.safetensors"]:
            raise ValueError("LoRA candidate did not change its adapter")
    else:
        raise ValueError("Unsupported improvement training kind")
    if any(files[name] != official_files[name] for name in unchanged):
        raise ValueError("Candidate changed required frozen assets or tokenizer")
    return checkpoint, predictions, files


def _quick_rule(screening_seeds):
    return dict(seeds=screening_seeds[:10], reference_arm=_QUICK_REFERENCE,
                candidate_512_count_max=0, median_score_ratio=[4, 5], paired_score_losses_min=8)


def _resolve_inputs(config, training_out, candidate, out, *, quick=False):
    source = Path(config["reference_run"]).resolve()
    old_config = staged.read_object(source / "resolved-config.json")["config"]
    settings = _settings(config, old_config)
    old, _, snapshot = gameplay.resolve_inputs(old_config, source, resume=True)
    report = staged.read_object(source / "result.json")
    protocol = staged.read_object(source / "inference-plan.json")
    if (report.get("status") != "completed" or protocol.get("mode") != "official_prefix_single"
            or protocol.get("selected_batch_size") != 1 or protocol.get("shared_frozen_encoder") is not True):
        raise ValueError("Reference games must be a completed official-prefix comparison")
    reference = gameplay.collect_results(source, old)
    gameplay_completed.validate(source, old, protocol, reference, report)
    arm = candidate["id"]
    if (not isinstance(arm, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", arm)
            or arm in reference):
        raise ValueError("Candidate needs a unique safe name")

    previous = staged.read_object(Path(old_config["experiment"]) / "resolved-config.json")
    train = _training_selection(training_out, candidate, old, previous)
    official_files = old["checkpoint_files"]["official"]
    checkpoint, predictions, model_files = _candidate_files(training_out, candidate, official_files)
    dev_path = Path(train["config"]["data"]).resolve() / "dev.jsonl"
    dev_hash = train["data_files"]["dev.jsonl"]
    if dev_hash != digest(dev_path) or dev_path.parent != Path(config["data"]).resolve():
        raise ValueError("Candidate's fixed development board file changed")
    rows = read(dev_path)
    indices = sorted(set(stratified_indices(rows, 32) + stratified_indices(rows, 128)))
    probes = [rows[i] for i in indices]
    if (len(rows) != 2000 or indices != protocol["probe_indices"]
            or identity(probes) != protocol["probe_sha256"]):
        raise ValueError("Candidate's native probes differ from the reference comparison")

    code = (set(old["implementation_sha256"]) | set(train["implementation_sha256"])
            | {"improve_gameplay.py", "staged_gameplay.py", "gameplay_baseline.py", "gameplay_completed.py",
               "preparation.py"})
    resolved = dict(schema_version=1, config=dict(settings, reference_run=str(source), candidate_id=arm),
        seeds=old["seeds"], screening_seeds=old["screening_seeds"], final_test_seeds_used=0,
        final_seed_list_sha256=old["final_seed_list_sha256"], plan_sha256=old["plan_sha256"],
        cap=old["cap"], target_tile=old["target_tile"], dtype=old["dtype"], temperature=old["temperature"],
        runtime=old["runtime"], reference_identity=old["identity"],
        reference_files=_hashes(source, _REFERENCE_FILES), reference_episode_hashes=report["episode_result_sha256"],
        reference_checkpoints=old["checkpoints"], reference_checkpoint_files=old["checkpoint_files"],
        reference_environment=gameplay_baseline.gate_environment(protocol),
        candidate_training=str(training_out), candidate_training_identity=train["identity"],
        candidate_training_files=_hashes(training_out, _TRAINING_FILES), training_kind=candidate["training_kind"],
        prediction_file=str(predictions), prediction_sha256=candidate["predictions_sha256"],
        board_file=str(dev_path), board_sha256=dev_hash, checkpoints={arm: str(checkpoint)},
        checkpoint_files={arm: model_files}, gate="strict_lexicographic_improvement_over_all_references_on_first_30",
        implementation_sha256=_hashes(Path(__file__).parent, sorted(code)))
    if quick:
        if _QUICK_REFERENCE not in reference:
            raise ValueError("Quick screening requires the original 2k/KL .15 reference")
        resolved["quick_screening"] = _quick_rule(resolved["screening_seeds"])
    resolved["identity"] = identity(resolved)
    path = out / "resolved-config.json"
    if path.exists():
        if staged.read_object(path) != resolved:
            raise ValueError("Improvement evaluation identity or locked source evidence changed")
    else:
        if any(child.name not in {"run.lock", "status.json", "progress.jsonl"} for child in out.iterdir()):
            raise ValueError("Evaluation evidence exists without its resolved identity")
        write(path, resolved)
    return resolved, snapshot, reference, protocol, rows


def _verify_unchanged(resolved, reference, snapshot):
    config = resolved["config"]
    if snapshot != frozen_inputs(Path(config["base"]), Path(config["official"])):
        raise ValueError("Original encoder changed during evaluation")
    source = Path(config["reference_run"])
    checks = [
        (source, resolved["reference_files"]),
        (source, resolved["reference_episode_hashes"]),
        (source, {f"{arm}/{row['seed']}/moves.jsonl": row["moves_sha256"]
                  for arm, rows in reference.items() for row in rows}),
        (Path(config["preparation"]), {"plan.json": resolved["plan_sha256"]}),
        (Path(resolved["candidate_training"]), resolved["candidate_training_files"]),
        (Path(__file__).parent, resolved["implementation_sha256"]),
    ]
    for scope in ("", "reference_"):
        checks.extend((Path(folder), resolved[f"{scope}checkpoint_files"][arm])
                      for arm, folder in resolved[f"{scope}checkpoints"].items())
    for folder, expected in checks:
        if _hashes(folder, expected) != expected:
            raise ValueError(f"Locked evaluation input changed: {folder}")
    for name in ("board", "prediction"):
        if digest(resolved[f"{name}_file"]) != resolved[f"{name}_sha256"]:
            raise ValueError(f"Locked candidate {name} file changed")


def _checked_predictions(path, rows, indices):
    predictions = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(predictions, list) or len(predictions) != len(rows):
        raise ValueError("Candidate predictions must cover the exact board development set")
    expected = []
    for i in indices:
        pred, row = predictions[i], rows[i]
        moves = row["valid_moves"]
        if moves != legal(flatten(row["board"])):
            raise ValueError("Illegal or reordered probe options")
        values = pred["probabilities"]
        if (not isinstance(values, list) or len(values) != len(moves)
                or not all(type(p) in (int, float) and math.isfinite(p) and 0 <= p <= 1 for p in values)
                or abs(sum(values) - 1) > 1e-5
                or pred["predicted"] != moves[max(range(len(moves)), key=values.__getitem__)]):
            raise ValueError("Invalid published prediction on a fixed probe")
        expected.append(dict(predicted=pred["predicted"], probabilities=values))
    return expected


def _validate_protocol(protocol, resolved, reference):
    arm = resolved["config"]["candidate_id"]
    if (protocol.get("identity") != resolved["identity"] or protocol.get("live_arms") != [arm]
            or protocol.get("mode") != "official_prefix_single" or protocol.get("selected_batch_size") != 1
            or protocol.get("requested_batch_size") != resolved["config"]["requested_batch_size"]
            or protocol.get("encoder") != reference["encoder"]
            or protocol.get("shared_frozen_encoder") is not (resolved["training_kind"] == "head")
            or protocol.get("probe_sha256") != reference["probe_sha256"]
            or protocol.get("probe_indices") != reference["probe_indices"]):
        raise ValueError("Candidate and reference inference protocols differ")
    count = len(reference["probe_indices"])
    native_check = protocol.get("official_reload", {}).get(arm, {})
    training_check = protocol.get("training_predictions", {}).get(arm, {})
    if (any(check.get("rows") != count or not 0 <= check.get("max_abs_probability_error", math.inf) <= 1e-5
            for check in (native_check, training_check)) or training_check.get("argmax_equal") is not True):
        raise ValueError("Candidate lacks validated native prediction parity")
    diagnostic = protocol.get("batch_parity", {}).get(arm, {})
    difference = diagnostic.get("max_abs_probability_error", math.inf)
    disagreements = diagnostic.get("argmax_disagreements", -1)
    if (diagnostic.get("rows") != count or not 0 <= difference <= 1
            or type(disagreements) is not int or not 0 <= disagreements <= count
            or diagnostic.get("passed") is not (difference <= 1e-5 and disagreements == 0)):
        raise ValueError("Candidate batch diagnostic is invalid")


def _load_candidate(out, resolved, reference, rows, events, deadline):
    import torch
    from . import native

    config = resolved["config"]
    arm = config["candidate_id"]
    gameplay.check_deadline(deadline)
    if gameplay_baseline.encoder_environment(config) != resolved["reference_environment"]:
        raise ValueError("CUDA/Kev environment differs from the reference comparison")
    indices = reference["probe_indices"]
    probes = [rows[i] for i in indices]
    expected = _checked_predictions(resolved["prediction_file"], rows, indices)
    events.emit("loading_model", arm=arm)
    tok, model, meta = native.local_model(Path(config["base"]), Path(resolved["checkpoints"][arm]), config["device"])
    if any(parameter.requires_grad for parameter in model.parameters()) or model.head.temperature != 1.0:
        raise ValueError("Candidate inference must use frozen parameters and temperature 1")

    features, batched = [], []
    for offset in range(0, len(probes), 8):
        gameplay.check_deadline(deadline)
        batch = probes[offset:offset+8]
        features.extend(official_features(tok, model, batch))
        batched.extend(native.hidden(tok, model, batch))
    with torch.no_grad():
        actual = [model.head(q, k).softmax(-1).cpu().tolist() for q, k in features]
        diagnostic = [model.head(q, k).softmax(-1).cpu().tolist() for q, k in batched]
    predictions = [dict(predicted=row["valid_moves"][max(range(len(p)), key=p.__getitem__)], probabilities=p)
                   for row, p in zip(probes, actual, strict=True)]
    training_check = assert_prediction_parity(expected, predictions)
    native_check = native.parity(tok, model, probes, features)
    protocol = dict(identity=resolved["identity"], mode="official_prefix_single", selected_batch_size=1,
        requested_batch_size=config["requested_batch_size"], probe_indices=indices, probe_sha256=identity(probes),
        shared_frozen_encoder=resolved["training_kind"] == "head", live_arms=[arm],
        encoder=native._encoding_identity(tok, model, meta, config["device"]),
        official_reload={arm: native_check}, training_predictions={arm: training_check},
        batch_parity={arm: gameplay.batch_gate(actual, diagnostic, probes)},
        fallback_reason="Use official prefix inputs so replay is independent of batch membership")
    _validate_protocol(protocol, resolved, reference)
    target = out / "inference-plan.json"
    if target.exists():
        if staged.read_object(target) != staged.canonical(protocol):
            raise ValueError("Candidate inference gate changed on resume")
    else:
        write(target, protocol)
    events.emit("inference_gate", batch_size=1, mode=protocol["mode"], checks=protocol["batch_parity"])
    engine = gameplay.PolicyEngine(tok, model, {arm: model.head}, 1, config["feature_lru_size"], deadline)
    return engine, protocol


def _screen(out, resolved, reference, rows, completed):
    first = set(resolved["screening_seeds"])
    first_done = first.issubset({row["seed"] for row in rows})
    gate, summary = (out / "screening-decision.json"), (out / "screening-30.json")
    sealed = gate.is_file() and summary.is_file()
    arm_dir = out / resolved["config"]["candidate_id"]
    later_started = any((arm_dir / str(seed)).exists() for seed in resolved["seeds"][30:])
    if completed and (not first_done or not sealed):
        raise ValueError("Completed evaluation is missing sealed screening evidence")
    if later_started and (not first_done or not sealed):
        raise ValueError("A later seed was started before a successful screening decision")
    if not first_done:
        if gate.exists() or summary.exists():
            raise ValueError("Screening decision exists without all first-30 episodes")
        return None
    decision = staged.lock_screening(out, resolved, reference, rows)
    if later_started and not decision["promote_to_100"]:
        raise ValueError("A later seed was started despite failing the screening decision")
    return decision


def _quick_decision(reference, rows, rule):
    seeds = rule["seeds"]
    if len(seeds) != 10 or rule["reference_arm"] not in reference:
        raise ValueError("Quick screening requires ten fixed seeds and the original 2k reference")
    candidate = staged.select_rows(rows, seeds)
    baseline = staged.select_rows(reference[rule["reference_arm"]], seeds)
    current = staged.score_vector(candidate)
    original = staged.score_vector(baseline)
    losses = sum(row["score"] < old["score"] for row, old in zip(candidate, baseline, strict=True))
    numerator, denominator = rule["median_score_ratio"]
    conditions = dict(no_512=current[2] <= rule["candidate_512_count_max"],
        median_strictly_below_threshold=current[3] * denominator < original[3] * numerator,
        paired_losses_at_least_minimum=losses >= rule["paired_score_losses_min"])
    return dict(rule=rule, candidate_512_count=current[2], candidate_median_score=current[3],
                reference_median_score=original[3], paired_score_losses=losses,
                stop_conditions=conditions, promote_to_30=not all(conditions.values()))


def _quick_screen(out, resolved, reference, rows, completed):
    rule = resolved["quick_screening"]
    seeds = rule["seeds"]
    arm = resolved["config"]["candidate_id"]
    arm_dir = out / arm
    path = out / _QUICK_DECISION_FILE
    first_done = set(seeds).issubset({row["seed"] for row in rows})
    later_started = (any((arm_dir / str(seed)).exists() for seed in resolved["seeds"][len(seeds):])
                     or any((out / name).exists() for name in ("screening-decision.json", "screening-30.json")))
    if completed and (not first_done or not path.is_file()):
        raise ValueError("Completed evaluation is missing sealed first-ten evidence")
    if later_started and (not first_done or not path.is_file()):
        raise ValueError("A later seed was started before a successful quick screening decision")
    if not first_done:
        if path.exists():
            raise ValueError("Quick screening decision exists without all first-ten episodes")
        return None

    decision = _quick_decision(reference, rows, rule)
    decision.update(identity=resolved["identity"], candidate_arm=arm,
                    candidate_episode_sha256={str(seed): digest(arm_dir / str(seed) / "result.json") for seed in seeds})
    if path.exists() and staged.read_object(path) != decision:
        raise ValueError("Persisted quick screening decision or first-ten evidence changed")
    if later_started and not decision["promote_to_30"]:
        raise ValueError("A later seed was started despite failing the quick screening decision")
    if not path.exists():
        write(path, decision)
    return decision


def _play_quick_stage(out, resolved, seeds, rows, engine, events, deadline, total):
    done = {row["seed"] for row in rows}

    def emit(phase, **fields):
        if phase in ("episode_completed", "gameplay"):
            fields["total"] = total
        events.emit(phase, **fields)

    pending = [seed for seed in seeds if seed not in done]
    staged.play_stage(out, resolved, pending, rows, engine, SimpleNamespace(emit=emit), deadline)


def _quick_stop_report(resolved, reference, rows, protocol, decision):
    seeds = decision["rule"]["seeds"]
    if len(rows) != len(seeds) or {row["seed"] for row in rows} != set(seeds):
        raise ValueError("Candidate does not exactly cover the authorized first-ten stage")
    arm = resolved["config"]["candidate_id"]
    results = {name: staged.select_rows(records, seeds) for name, records in reference.items()}
    results[arm] = staged.select_rows(rows, seeds)
    count = len(seeds)
    return dict(status="completed", stage="screened_out_10", identity=resolved["identity"],
        candidate_games=count, newly_evaluated_games=count, reference_games_reused=count * len(reference),
        total_completed_games=count * len(results), gameplay_dev_seeds_used=count, final_test_seeds_used=0,
        screening_decision=None, inference=protocol, reference_source=resolved["config"]["reference_run"],
        reference_source_files=resolved["reference_files"], results=results, summary=summarize(results),
        candidate_episode_sha256=decision["candidate_episode_sha256"],
        interpretation="Early rejection from ten paired development games. Reused arms were not rerun.")


def run(config, training_out, candidate, out, deadline, resume=False, *, quick=False):
    """Evaluate just the selected model; the caller owns the shared budget."""
    out, training_out = Path(out).resolve(), Path(training_out).resolve()
    if not resume:
        out.mkdir(parents=True, exist_ok=False)
    elif not out.is_dir():
        raise ValueError("Resume requires an initialized evaluation directory")
    with RunLock(out):
        return _run_locked(config, training_out, candidate, out, deadline, quick=quick)


def _run_locked(config, training_out, candidate, out, deadline, *, quick=False):
    events = gameplay.Events(out)
    target = out / "result.json"
    previous = staged.read_object(target) if target.exists() else {}
    completed = previous.get("status") == "completed"
    rows = []
    try:
        # Resolve before a first deadline check so a stop always leaves a locked identity.
        resolved, snapshot, reference, old_protocol, boards = _resolve_inputs(config, training_out, candidate, out, quick=quick)
        gameplay.check_deadline(deadline)
        rows = staged.collect_candidate(out, resolved)
        quick_decision = _quick_screen(out, resolved, reference, rows, completed) if quick else None
        rejected = quick_decision is not None and not quick_decision["promote_to_30"]
        decision = None
        if not quick or (quick_decision is not None and not rejected):
            decision = _screen(out, resolved, reference, rows, completed)
        expected_count = 10 if rejected else None
        if decision is not None:
            expected_count = 100 if decision["promote_to_100"] else 30
        finished = expected_count == len(rows)
        if completed and not finished:
            raise ValueError("Completed evaluation is missing authorized episodes")
        if finished:
            protocol = staged.read_object(out / "inference-plan.json")
        else:
            engine, protocol = _load_candidate(out, resolved, old_protocol, boards, events, deadline)
            if quick and quick_decision is None:
                seeds = resolved["quick_screening"]["seeds"]
                _play_quick_stage(out, resolved, seeds, rows, engine, events, deadline, 10)
                rows = staged.collect_candidate(out, resolved)
                quick_decision = _quick_screen(out, resolved, reference, rows, completed=False)
                if quick_decision is None:
                    raise ValueError("Quick screening ended without all first-ten episodes")
                rejected = not quick_decision["promote_to_30"]
                events.emit("quick_screening_completed", games=10, total=10, promote_to_30=not rejected)
            if not rejected:
                if decision is None:
                    seeds = resolved["screening_seeds"]
                    if quick:
                        _play_quick_stage(out, resolved, seeds[10:], rows, engine, events, deadline, 30)
                    else:
                        staged.play_stage(out, resolved, seeds, rows, engine, events, deadline)
                    rows = staged.collect_candidate(out, resolved)
                    decision = staged.lock_screening(out, resolved, reference, rows)
                    events.emit("screening_completed", games=30, promote_to_100=decision["promote_to_100"],
                                candidate_vector=decision["candidate_vector"], threshold=decision["strongest_reference_vector"])
                if decision["promote_to_100"]:
                    seeds = resolved["seeds"][30:]
                    if quick:
                        _play_quick_stage(out, resolved, seeds, rows, engine, events, deadline, 100)
                    else:
                        staged.play_stage(out, resolved, seeds, rows, engine, events, deadline)
                    rows = staged.collect_candidate(out, resolved)
        _validate_protocol(protocol, resolved, old_protocol)
        gameplay.check_deadline(deadline)
        _verify_unchanged(resolved, reference, snapshot)
        if rejected:
            report = _quick_stop_report(resolved, reference, rows, protocol, quick_decision)
        else:
            report = staged.make_report(out, resolved, reference, rows, protocol, decision)
        if quick:
            report["quick_screening_decision"] = quick_decision
        report.update(training_kind=resolved["training_kind"], candidate_selection_sha256=
                      resolved["candidate_training_files"]["selection.json"])
        if completed:
            if previous != staged.canonical(report):
                raise ValueError("Completed report differs from replayed evidence")
        else:
            write(target, report)
            events.emit("completed", status="completed", stage=report["stage"], games=len(rows),
                        reference_games_reused=report["reference_games_reused"])
        return report
    except gameplay.BudgetStop as error:
        report = dict(status="verification_budget_stopped" if completed else "budget_stopped",
                      candidate_games=len(rows), final_test_seeds_used=0, resume_required=True, reason=str(error))
        if not completed:
            write(target, report)
            events.emit("budget_stop", status="stopped", games=len(rows))
        return report
    except BaseException as error:
        if not completed:
            events.emit("error", status="error", error_type=type(error).__name__, message=str(error)[:500])
        raise
