"""Continue both Round 16 terminal heads at a fixed low learning rate."""

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from . import experiment, head_fit, improve, improve_fit, round10_fit, round15_ablation
from . import round15_review, round16_schedule
from .data import digest, write
from .preparation import RunLock, identity
from .staged_gameplay import read_object


SEEDS = (96730100, 96731100)
PUBLISHED_EPOCHS = dict(zip(SEEDS, (23, 25), strict=True))
FIRST_EPOCH, LAST_EPOCH = 31, 50
RATE = 8e-6
WINDOW = (48, 49, 50)
TIME_REFERENCE = (28, 29, 30)
LATE_EPOCHS = tuple(range(41, 51))
TABLES = ("panel", "teacher_panel")


def extend_state(state, next_cap=LAST_EPOCH):
    """Copy a cap-stopped state and extend its epoch allowance without resetting Adam."""
    config = head_fit.FitConfig(**state["config"])
    epochs = [row["epoch"] for row in state["history"]]
    if (state["stopped"] != "reached_max_epochs" or state["next_epoch"] != config.max_epochs + 1
            or epochs != list(range(config.max_epochs + 1)) or next_cap <= config.max_epochs):
        raise ValueError("Continuation requires a complete state stopped only by its epoch cap")
    resumed = deepcopy(state)
    resumed["config"] = asdict(replace(config, max_epochs=next_cap))
    resumed["stopped"] = None
    return resumed


def fixed_window(screens, epochs=WINDOW):
    by_epoch = {row["epoch"]: row for row in screens}
    if len(by_epoch) != len(screens) or any(epoch not in by_epoch for epoch in epochs):
        raise ValueError("The predetermined comparison window is incomplete")
    entries = [by_epoch[epoch] for epoch in epochs]
    center = entries[1]
    return dict(window_epochs=list(epochs), epoch=center["epoch"], center=center, screens=entries,
                original_guards_pass=all(row["eligible"] for row in entries))


def compare(window, published):
    old, new = published, window["center"]
    checks = round15_ablation._guard(new["panel"], new["teacher_panel"], old["panel"], old["teacher_panel"])
    before, after = old["panel"]["64"], new["panel"]["64"]
    checks.update(window_guards=window["original_guards_pass"],
                  cost_64=after["mean_cost"] <= before["mean_cost"],
                  strict_64=after["strict_errors"] <= before["strict_errors"])
    return dict(checks=checks, pass_gate=all(checks.values()),
                strict64_reduction=before["strict_errors"] - after["strict_errors"],
                cost64_reduction=before["mean_cost"] - after["mean_cost"])


def advancement(comparisons):
    if set(comparisons) != {str(seed) for seed in SEEDS}:
        raise ValueError("Advancement requires both registered training seeds")
    both = all(result["pass_gate"] for result in comparisons.values())
    reduction = sum(result["strict64_reduction"] for result in comparisons.values())
    return dict(both_seed_checks_pass=both, combined_strict64_reduction=reduction,
                combined_strict64_gate=reduction >= 2, advance_to_fresh_games=both and reduction >= 2)


def late_diagnostics(screens, predictions, rows):
    indices = [i for i, row in enumerate(rows) if row["max_tile"] == 64]
    by_epoch = {row["epoch"]: row for row in screens}
    if not indices or any(epoch not in by_epoch or str(epoch) not in predictions for epoch in LATE_EPOCHS):
        raise ValueError("Late diagnostics require all ten registered epochs and max64 boards")
    costs = [by_epoch[e]["panel"]["64"]["mean_cost"] for e in LATE_EPOCHS]
    errors = [by_epoch[e]["panel"]["64"]["strict_errors"] for e in LATE_EPOCHS]
    transitions = []
    for before, after in zip(LATE_EPOCHS[:-1], LATE_EPOCHS[1:], strict=True):
        a, b = predictions[str(before)], predictions[str(after)]
        if len(a) != len(rows) or len(b) != len(rows):
            raise ValueError("Late predictions must cover identical panel boards")
        flips = sum(a[i]["predicted"] != b[i]["predicted"] for i in indices)
        transitions.append(dict(before=before, after=after, flips=flips))
    return dict(epochs=list(LATE_EPOCHS), max64_rows=len(indices), costs=costs, strict_errors=errors,
                mean_cost=statistics.mean(costs), cost_population_std=statistics.pstdev(costs),
                mean_adjacent_flips=statistics.mean(t["flips"] for t in transitions),
                max_adjacent_flips=max(t["flips"] for t in transitions),
                strict_error_range=[min(errors), max(errors)], adjacent_transitions=transitions)


def _bind(out, folder, device):
    plan = read_object(out / "continuation-plan.json")
    diagnosis_plan = read_object(out / "plan.json")
    source = Path(diagnosis_plan["source_run"]).resolve()
    source_resolved = read_object(source / "resolved-config.json")
    source_result = round15_review.checked_report(source)
    diagnosis = round15_review.checked_report(out / "diagnosis")
    replay = read_object(out / "training-replay.json")
    if source_result is None or diagnosis is None:
        raise ValueError("The prior run and flip diagnostics must both be complete")
    if (plan["seeds"] != list(SEEDS) or plan["first_epoch"] != FIRST_EPOCH or plan["last_epoch"] != LAST_EPOCH
            or plan["learning_rate"] != RATE or plan["train_rows"] != 4000
            or (plan["kl_weight"], plan["action_cost_weight"], plan["stage_weights"]) != (0, 0, None)
            or (plan["batch_size"], plan["weight_decay"], plan["grad_clip"]) != (64, .02, 1)
            or plan["selection"]["window_epochs"] != list(WINDOW) or plan["selection"]["export_epoch"] != WINDOW[1]
            or plan["matched_time_reference"]["window_epochs"] != list(TIME_REFERENCE)
            or plan["matched_time_reference"]["center_epoch"] != TIME_REFERENCE[1]
            or plan["late_diagnostic"]["epochs"] != list(LATE_EPOCHS) or plan["late_diagnostic"]["use_for_selection"]
            or plan["advancement"]["combined_strict64_reduction_at_least"] != 2
            or plan["gameplay_if_pass"]["training_seed"] != SEEDS[0]):
        raise ValueError("The requested continuation differs from the registered protocol")
    source_id = source_resolved["identity"]
    final_digest = plan["final_test_seed_list_sha256"]
    if (source_id != source_result["identity"] or source_id != diagnosis_plan["source_identity"]
            or source_id != diagnosis["binding"]["source_identity"] or source_id != replay["source_identity"]
            or plan["diagnosis_sha256"] != digest(out / "diagnosis/result.json")
            or plan["training_replay_sha256"] != digest(out / "training-replay.json")
            or replay["status"] != "completed" or replay["rows"] != plan["train_rows"]
            or any(obj["final_test_seeds_used"] != 0 for obj in (
                plan, diagnosis_plan, diagnosis, replay, source_resolved, source_result))
            or source_resolved["final_seed_list_sha256"] != final_digest
            or diagnosis["binding"]["final_test_seed_list_sha256"] != final_digest):
        raise ValueError("The completed diagnosis and training replay do not match the continuation plan")
    protected = round15_review.verify_snapshot(out)
    if protected != diagnosis["binding"]["protected_files"]:
        raise ValueError("The protected source snapshot differs from the completed diagnosis")
    parent_plan = read_object(source / "plan.json")
    r15 = Path(parent_plan["source_run"]).resolve()
    r15_resolved = read_object(r15 / "resolved-config.json")
    if (digest(r15 / "result.json") != source_resolved["source_result_sha256"]
            or r15_resolved["identity"] != source_resolved["source_identity"]):
        raise ValueError("The Round 15 frozen feature sources differ from Round 16")
    config = {**source_resolved["config"], "device": device}
    _, frozen = experiment.frozen_identity(Path(config["base"]), Path(config["checkpoint"]))
    frozen["checkpoint/head.pt"] = digest(Path(config["checkpoint"]) / "head.pt")
    if frozen != source_resolved["official_frozen_files"]:
        raise ValueError("Frozen official model assets changed")
    final_seeds = read_object(Path(config["preparation"]) / "plan.json")["seeds"]["final_test"]
    if len(set(final_seeds)) != 500 or identity(final_seeds) != final_digest:
        raise ValueError("The reserved final test pool changed")
    for name, sha in source_resolved["implementation_sha256"].items():
        if digest(Path(__file__).with_name(name)) != sha:
            raise ValueError(f"Round 16 source code changed: {name}")
    code_names = (*source_resolved["implementation_sha256"], "round17_continue.py", "round17_diagnosis.py",
                  "feature_cache.py")
    pins = {str(path.resolve()): digest(path) for path in (
        out / "continuation-plan.json", out / "plan.json", out / "source-snapshot.json", out / "diagnosis/result.json",
        out / "training-replay.json", source / "result.json", source / "resolved-config.json", source / "plan.json",
        r15 / "result.json", r15 / "resolved-config.json", r15 / "review/result.json", r15 / "data/panel.jsonl",
        r15 / "review/features.json", r15 / "review/panel.features")}
    binding = dict(config=config, input_sha256=pins, round16_identity=source_id, official_frozen_files=frozen,
                   implementation_sha256={name: digest(Path(__file__).with_name(name)) for name in code_names},
                   train_rows_sha256=replay["row_sha256"], protected_files=protected,
                   final_seed_list_sha256=final_digest, final_test_seeds_used=0)
    binding["identity"] = identity(binding)
    improve.lock_json(folder / "resolved-config.json", binding)
    return binding, source, source_result, r15, r15_resolved


def _source_trial(source, source_result, seed):
    trial = source / f"decay-{seed}"
    report = source_result["trials"][trial.name]
    run_id = report["identity"]
    checked = experiment.completed_trial(trial, run_id)
    if (checked != report or report["arm"] != "decay" or report["training_seed"] != seed
            or report["completed_epochs"] != FIRST_EPOCH - 1
            or report["selected"]["epoch"] != PUBLISHED_EPOCHS[seed]
            or report["final_test_seeds_used"] != 0):
        raise ValueError("The matched reference differs from the completed Round 16 decay trial")
    pointer = read_object(trial / "state.json")
    state_path = (trial / pointer["file"]).resolve()
    ref = read_object(trial / "epoch-checkpoints.json")[str(FIRST_EPOCH - 1)]
    if (ref != dict(path=str(state_path), sha256=pointer["sha256"], identity=run_id)
            or report["artifacts"].get(state_path.relative_to(trial).as_posix()) != ref["sha256"]):
        raise ValueError("The Round 16 terminal state pointer differs from the sealed epoch reference")
    state = experiment.load_fit_state(trial, run_id)
    config = head_fit.FitConfig(**state["config"])
    if (config != head_fit.FitConfig(seed=seed, kl_weight=0.) or state["applied_learning_rate"] != RATE
            or state["recipe"] != asdict(improve_fit.Recipe()) or state["target_train_hit"] != 1.
            or state["history"][-1]["epoch"] != FIRST_EPOCH - 1
            or state["history"] != improve.read_json(trial / "history.json")
            or state["screen_history"] != improve.read_json(trial / "screen-history.json")
            or round10_fit._state_hash(state["head_state"]) != state["screen_history"][-1]["head_state_sha256"]):
        raise ValueError("Round 16 optimizer, actual terminal rate, or training history changed")
    round16_schedule._adam_steps(state["optimizer_state"], 1890, RATE)
    return state, ref, report


def _predict(head, data):
    return {name: improve_fit.predict(head, *data[name]) for name in TABLES}


def _screen(head, data, epoch, predictions, review):
    scores = {name: round15_review.score(data[name][0], predictions[name]) for name in TABLES}
    screened = round15_ablation._screen(epoch, scores["panel"], scores["teacher_panel"], review)
    screened["head_state_sha256"] = round10_fit._state_hash(head.state_dict())
    return screened


def _prediction_path(trial, epoch, name):
    return trial / "predictions" / f"{name}-{epoch}.json"


def _check_predictions(trial, hashes, epochs):
    if set(hashes) != {str(epoch) for epoch in epochs}:
        raise ValueError("Prediction evidence does not cover every completed continuation epoch")
    for epoch, by_name in hashes.items():
        if set(by_name) != set(TABLES) or any(
                digest(_prediction_path(trial, epoch, name)) != by_name[name] for name in TABLES):
            raise ValueError("A saved per-board prediction no longer matches its training state")


def _saved_refs(trial, run_id, final):
    import torch

    refs, saved_states = {}, {}
    for path in sorted((trial / "states").glob("*.pt")):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        state = payload["state"]
        epoch = state["history"][-1]["epoch"]
        history = final["history"][:epoch + 1]
        screens = final["screen_history"][:epoch + 1]
        hashes = {str(i): final["round17"]["prediction_sha256"][str(i)]
                  for i in range(FIRST_EPOCH, epoch + 1)}
        if (payload["identity"] != run_id or state["history"] != history or state["screen_history"] != screens
                or round10_fit._state_hash(state["head_state"]) != screens[-1]["head_state_sha256"]
                or state["round17"]["prediction_sha256"] != hashes
                or state["round17"]["e30_source"] != final["round17"]["e30_source"]):
            raise ValueError("A saved continuation state differs from the sealed trajectory")
        if epoch in saved_states and not round16_schedule.state_equal(saved_states[epoch], state):
            raise ValueError("Conflicting saved weights for the same completed epoch")
        saved_states[epoch] = state
        refs[str(epoch)] = dict(path=str(path.resolve()), sha256=digest(path), identity=run_id)
    if set(saved_states) != set(range(FIRST_EPOCH - 1, LAST_EPOCH + 1)):
        raise ValueError("Continuation is missing one of its saved epochs")
    return refs, saved_states[WINDOW[1]]


def _finish(trial, resolved, run_id, seed, state, old_state, old_report, data, metadata, head, elapsed):
    refs, chosen_state = _saved_refs(trial, run_id, state)
    history = state["history"]
    screens = state["screen_history"]
    chosen = fixed_window(screens)
    center = chosen["center"]
    reference_window = fixed_window(old_state["screen_history"], TIME_REFERENCE)
    published = old_report["selected"]["center"]
    predictions = {str(epoch): improve.read_json(_prediction_path(trial, epoch, "panel"))
                   for epoch in LATE_EPOCHS}
    late = late_diagnostics(screens, predictions, data["panel"][0])
    ck_files, reload, dev_score, dev_screen = round15_ablation._export(
        trial, resolved["config"], data, head, metadata, run_id, center,
        {"selected_head_state": chosen_state["head_state"]}, resolved["official_frozen_files"])
    reloaded = round15_review.load_head(trial / "checkpoint", resolved["config"]["device"])
    for name, reloaded_predictions in _predict(reloaded, data).items():
        saved = improve.read_json(_prediction_path(trial, WINDOW[1], name))
        reload[name] = experiment.assert_prediction_parity(saved, reloaded_predictions)
        if reload[name]["max_abs_probability_error"] != 0:
            raise ValueError("The exported center changed the cached per-board probabilities")
    write(trial / "history.json", history)
    write(trial / "screen-history.json", screens)
    write(trial / "epoch-checkpoints.json", refs)
    experiment.history_csv(trial / "learning-curves.csv", history)
    artifacts = {p.relative_to(trial).as_posix(): digest(p) for p in trial.rglob("*")
                 if p.is_file() and p.suffix != ".tmp" and p.name != "result.json"
                 and not any(part in {"checkpoint", "incomplete"} for part in p.relative_to(trial).parts)}
    report = dict(status="completed", identity=run_id, continuation_identity=resolved["identity"],
                  arm=f"low-lr-{seed}", training_seed=seed, train_rows=4000, dev_rows=2000,
                  best_epoch=WINDOW[1], applied_learning_rate=RATE,
                  initial_head_sha256=round10_fit._state_hash(state["reference_head_state"]),
                  hyperparameters=state["config"],
                  source_state=state["round17"]["e30_source"], completed_epochs=LAST_EPOCH,
                  new_epochs=LAST_EPOCH - FIRST_EPOCH + 1, stop_reason=state["stopped"], terminal=screens[-1],
                  selected=chosen, matched_time_reference=reference_window, published_reference=published,
                  comparison=compare(chosen, published), late_diagnostics=late,
                  late_reference=old_report["late_stability"], selected_train_metrics=history[WINDOW[1]]["train"],
                  selected_dev_training_metrics=history[WINDOW[1]]["dev"], dev_metrics=dev_score, screen=dev_screen,
                  checkpoint_reload=reload, checkpoint_files=ck_files, artifacts=artifacts,
                  final_test_seeds_used=0, elapsed_seconds=elapsed)
    improve.lock_json(trial / "result.json", report)
    return report


def _trial(folder, resolved, source, source_result, seed, data, metadata, review, events, deadline):
    from kev.model import PointerHead

    trial = folder / f"seed-{seed}"
    run_id = identity([resolved["identity"], seed])
    if previous := experiment.completed_trial(trial, run_id):
        return previous
    trial.mkdir(exist_ok=True)
    (trial / "predictions").mkdir(exist_ok=True)
    old_state, old_ref, old_report = _source_trial(source, source_result, seed)
    state = experiment.load_fit_state(trial, run_id)
    if state is None:
        state = extend_state(old_state)
        state["round17"] = dict(identity=run_id, e30_source=old_ref, prediction_sha256={})
        experiment.save_fit_state(trial, state, run_id)
    proof = state["round17"]
    if (proof["identity"] != run_id or proof["e30_source"] != old_ref
            or state["history"][:FIRST_EPOCH] != old_state["history"]
            or state["screen_history"][:FIRST_EPOCH] != old_state["screen_history"]):
        raise ValueError("The continuation no longer matches the original epoch30 state")
    _check_predictions(trial, proof["prediction_sha256"], range(FIRST_EPOCH, state["next_epoch"]))
    fit = replace(head_fit.FitConfig(**old_state["config"]), max_epochs=LAST_EPOCH)
    head = PointerHead(metadata.head["q.weight"].shape[1], metadata.head_dim).to(resolved["config"]["device"])
    started = time.monotonic()
    while state["next_epoch"] <= LAST_EPOCH and state["stopped"] is None:
        previous = state
        epoch = previous["next_epoch"]
        state = round16_schedule.advance(head, *data["train"], *data["dev"], fit, previous, epoch, deadline,
                                         rate_fn=lambda _: RATE)
        predictions = _predict(head, data)
        scored = _screen(head, data, epoch, predictions, review)
        state["screen_history"] = [*previous["screen_history"], scored]
        state["round17"] = deepcopy(previous["round17"])
        hashes = {}
        for name, records in predictions.items():
            path = _prediction_path(trial, epoch, name)
            write(path, records)
            hashes[name] = digest(path)
        state["round17"]["prediction_sha256"][str(epoch)] = hashes
        experiment.save_fit_state(trial, state, run_id)
        events.emit("low_lr_epoch", seed=seed, epoch=epoch, lr=RATE,
                    max64_cost=scored["panel"]["64"]["mean_cost"], strict64=scored["panel"]["64"]["strict_errors"])
    if state["history"][-1]["epoch"] != LAST_EPOCH:
        events.emit("fixed_comparison_unavailable", status="stopped", seed=seed,
                    epoch=state["history"][-1]["epoch"], reason=state["stopped"])
        raise ValueError("Training-hit early stop makes the registered twenty-epoch comparison unavailable")
    _check_predictions(trial, state["round17"]["prediction_sha256"], range(FIRST_EPOCH, LAST_EPOCH + 1))
    round16_schedule._adam_steps(state["optimizer_state"], 3150, RATE)
    return _finish(trial, resolved, run_id, seed, state, old_state, old_report, data, metadata, head,
                   time.monotonic() - started)


def run(out, device="cuda", deadline=None, *, plan_only=False):
    out = Path(out).resolve()
    folder = out / "continuation"
    folder.mkdir(exist_ok=True)
    with RunLock(folder):
        resolved, source, source_result, r15, r15_resolved = _bind(out, folder, device)
        if plan_only:
            return dict(status="planned", identity=resolved["identity"], final_test_seeds_used=0)
        if completed := round15_review.checked_report(folder):
            if (completed["identity"] != resolved["identity"]
                    or any(experiment.completed_trial(folder / f"seed-{seed}", identity([resolved["identity"], seed]))
                           != completed["trials"][str(seed)] for seed in SEEDS)):
                raise ValueError("A completed trial differs from the sealed continuation report")
            return completed

        from kev.checkpoint import read_meta
        from . import native

        native.configure(SimpleNamespace(device=device, threads=2))
        config = resolved["config"]
        metadata = read_meta(config["checkpoint"])
        sources = {name: Path(path) for name, path in r15_resolved["sources"].items()}
        data = round15_ablation._training_data(r15, r15_resolved, sources, device)
        if round10_fit._rows_hash(data["train"][0]) != resolved["train_rows_sha256"]:
            raise ValueError("Continuation training rows differ from the replayed 4k rows")
        review = round15_review.checked_report(r15 / "review")
        events = experiment.Events(folder)
        trials = {}
        try:
            for seed in SEEDS:
                trials[str(seed)] = _trial(folder, resolved, source, source_result, seed, data, metadata,
                                           review, events, deadline)
        except head_fit.BudgetStop:
            events.emit("continuation_budget_stop", status="stopped")
            raise
        comparisons = {seed: record["comparison"] for seed, record in trials.items()}
        decision = advancement(comparisons)
        _bind(out, folder, device)
        events.emit("continuation_completed", status="completed",
                    new_epochs=sum(record["new_epochs"] for record in trials.values()),
                    advance_to_fresh_games=decision["advance_to_fresh_games"])
        report = dict(status="completed", identity=resolved["identity"], trials=trials, comparisons=comparisons,
                      **decision, candidate_training_seed=SEEDS[0] if decision["advance_to_fresh_games"] else None,
                      protected_files_verified=resolved["protected_files"], fresh_games=0, final_test_seeds_used=0,
                      files={p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob("*")
                             if p.is_file() and p.suffix != ".tmp" and p.name != "run.lock" and p != folder / "result.json"
                             and not any(part == "incomplete" for part in p.relative_to(folder).parts)})
        improve.lock_json(folder / "result.json", report)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    result = run(args.out, args.device, plan_only=args.plan_only)
    print(json.dumps({k: v for k, v in result.items() if k not in {"trials", "files"}}, indent=2))
