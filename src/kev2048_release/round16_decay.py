"""Paired 4k CE continuation with a locked decay and stable checkpoint rule."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from . import experiment, head_fit, improve, improve_fit, round10_fit
from . import round15_ablation, round15_review, round16_schedule
from .data import digest, write
from .preparation import RunLock, identity
from .staged_gameplay import read_object


SEEDS = (96730100, 96731100)
EXTRA_STATE = {"screen_history", "selected_head_state", "applied_learning_rate", "round16"}


def stable_selection(screens):
    """Select a guarded three-epoch window and export its actual center."""
    by_epoch = {row["epoch"]: row for row in screens}
    if len(by_epoch) != len(screens):
        raise ValueError("Duplicate screened epoch")
    eligible = []
    for end in range(13, 31):
        window = [by_epoch.get(epoch) for epoch in range(end - 2, end + 1)]
        if not all(row is not None and row["eligible"] for row in window):
            continue
        costs = [row["panel"]["64"]["mean_cost"] for row in window]
        key = [max(costs), sum(costs) / 3,
               max(row["panel"]["64"]["strict_errors"] for row in window), end]
        eligible.append(dict(window_epochs=list(range(end - 2, end + 1)),
                             selection_key=key, epoch=end - 1, center=window[1]))
    return dict(eligible_windows=eligible,
                selected=min(eligible, key=lambda row: row["selection_key"], default=None))


def late_stability(screens, predictions, rows):
    by_epoch = {row["epoch"]: row for row in screens}
    indices = [i for i, row in enumerate(rows) if max(max(line) for line in row["board"]) == 64]
    if not indices or any(epoch not in by_epoch or str(epoch) not in predictions for epoch in range(21, 31)):
        raise ValueError("Late stability requires every epoch 21 through 30 and a max64 panel")
    costs = [by_epoch[e]["panel"]["64"]["mean_cost"] for e in range(21, 31)]
    errors = [by_epoch[e]["panel"]["64"]["strict_errors"] for e in range(21, 31)]
    transitions = []
    for epoch in range(22, 31):
        before, after = predictions[str(epoch - 1)], predictions[str(epoch)]
        if len(before) != len(rows) or len(after) != len(rows):
            raise ValueError("Adjacent predictions must cover identical panel rows")
        changed = [i for i in indices if before[i]["predicted"] != after[i]["predicted"]]

        def margin(item):
            values = sorted(item["probabilities"], reverse=True)
            return values[0] - values[1] if len(values) > 1 else 1.

        large = sum(margin(before[i]) > .02 and margin(after[i]) > .02 for i in changed)
        transitions.append(dict(before=epoch - 1, after=epoch, flips=len(changed), large_margin_flips=large))
    return dict(epochs=list(range(21, 31)), max64_rows=len(indices),
                mean_cost=statistics.mean(costs), cost_population_std=statistics.pstdev(costs),
                mean_adjacent_flips=statistics.mean(row["flips"] for row in transitions),
                max_adjacent_flips=max(row["flips"] for row in transitions),
                mean_large_margin_flips=statistics.mean(row["large_margin_flips"] for row in transitions),
                strict_error_range=[min(errors), max(errors)], costs=costs, strict_errors=errors,
                adjacent_transitions=transitions)


def compare(control, decay):
    if control["selected"] is None or decay["selected"] is None:
        return dict(pass_gate=False, checks={"both_selected": False}, strict64_reduction=None)
    old, new = control["selected"]["center"], decay["selected"]["center"]
    left, right = control["late_stability"], decay["late_stability"]
    checks = round15_ablation._guard(new["panel"], new["teacher_panel"], old["panel"], old["teacher_panel"])
    checks.update(std64=right["cost_population_std"] <= .75 * left["cost_population_std"],
                  flips64=right["mean_adjacent_flips"] <= .75 * left["mean_adjacent_flips"],
                  cost64=new["panel"]["64"]["mean_cost"] <= old["panel"]["64"]["mean_cost"],
                  strict64=new["panel"]["64"]["strict_errors"] <= old["panel"]["64"]["strict_errors"])
    return dict(pass_gate=all(checks.values()), checks=checks,
                strict64_reduction=old["panel"]["64"]["strict_errors"] - new["panel"]["64"]["strict_errors"],
                cost64_reduction=old["panel"]["64"]["mean_cost"] - new["panel"]["64"]["mean_cost"])


def _plain_state(state):
    return {key: value for key, value in state.items() if key not in EXTRA_STATE}


def _source_states(source, seed):
    import torch

    trial = source / "ablation" / f"ce-{seed}"
    result = read_object(trial / "result.json")
    experiment.completed_trial(trial, result["identity"])
    if result["training_seed"] != seed or result["action_cost_weight"] != 0 or result["completed_epochs"] != 30:
        raise ValueError("The matched source must be a complete ordinary-CE control")
    screens = improve.read_json(trial / "screen-history.json")
    history = improve.read_json(trial / "history.json")
    states, files = {}, {}
    for name in sorted(result["artifacts"]):
        if not name.startswith("states/") or not name.endswith(".pt"):
            continue
        path = trial / name
        payload = torch.load(path, map_location="cpu", weights_only=True)
        state = payload["state"]
        epoch = state["history"][-1]["epoch"]
        if epoch < 10:
            continue
        if (payload["identity"] != result["identity"] or state["history"] != history[:epoch + 1]
                or state["screen_history"] != screens[:epoch + 1]
                or round10_fit._state_hash(state["head_state"]) != screens[epoch]["head_state_sha256"]):
            raise ValueError("An archived checkpoint differs from the sealed control trajectory")
        if epoch in states and not round16_schedule.state_equal(states[epoch], state):
            raise ValueError("Different source checkpoints claim the same completed epoch")
        states[epoch] = state
        files[str(epoch)] = dict(path=str(path.resolve()), sha256=digest(path), identity=payload["identity"])
    if set(states) != set(range(10, 31)):
        raise ValueError("The original control is missing a required epoch")
    return states, files, screens, history


def _bind(out, device):
    plan = read_object(out / "plan.json")
    source = Path(plan["source_run"])
    old = read_object(source / "resolved-config.json")
    if (old["identity"] != plan["source_identity"] or plan["seeds"] != list(SEEDS)
            or plan["final_test_seeds_used"] != 0 or old["final_seed_list_sha256"] != plan["final_test_seed_list_sha256"]):
        raise ValueError("The source and final-test reservation differ from the locked plan")
    round15_review.checked_report(source)
    round15_review.verify_snapshot(out)
    config = {**old["config"], "device": device}
    _, frozen = experiment.frozen_identity(Path(config["base"]), Path(config["checkpoint"]))
    frozen["checkpoint/head.pt"] = digest(Path(config["checkpoint"]) / "head.pt")
    source_plan = read_object(source / "ablation/plan.json")
    if frozen != source_plan["official_frozen_files"]:
        raise ValueError("The frozen base, LoRA, tokenizer or official head changed")
    final_seeds = read_object(Path(config["preparation"]) / "plan.json")["seeds"]["final_test"]
    if len(final_seeds) != 500 or identity(final_seeds) != plan["final_test_seed_list_sha256"]:
        raise ValueError("The final 500 seed reservation changed")
    code_names = ("round16_decay.py", "round16_schedule.py", "round15_ablation.py", "round15_review.py",
                  "round10_fit.py", "round12_fit.py", "head_fit.py", "improve_fit.py", "experiment.py", "native.py")
    value = dict(plan_sha256=digest(out / "plan.json"), source_snapshot_sha256=digest(out / "source-snapshot.json"),
                 source_result_sha256=digest(source / "result.json"), source_identity=old["identity"],
                 config=config, official_frozen_files=frozen,
                 implementation_sha256={name: digest(Path(__file__).with_name(name)) for name in code_names},
                 final_seed_list_sha256=identity(final_seeds), final_test_seeds_used=0)
    value["identity"] = identity(value)
    improve.lock_json(out / "resolved-config.json", value)
    return plan, value, old


def _screen(head, data, epoch, review):
    predictions = improve_fit.predict(head, *data["panel"])
    panel = round15_review.score(data["panel"][0], predictions)
    teacher = round15_ablation._evaluate(head, data["teacher_panel"])
    value = round15_ablation._screen(epoch, panel, teacher, review)
    value["head_state_sha256"] = round10_fit._state_hash(head.state_dict())
    return value, predictions


def _export(trial, resolved, data, metadata, head, run_id, selected, selected_state):
    # The old exporter validates every tensor and the full cached dev/panel route.
    return round15_ablation._export(
        trial, resolved["config"], data, head, metadata, run_id, selected,
        {"selected_head_state": selected_state["head_state"]}, resolved["official_frozen_files"])


def _finish_trial(trial, run_id, resolved, seed, arm, screens, predictions, history, states, checkpoint_refs,
                  data, metadata, head, parity, elapsed):
    selection = stable_selection(screens)
    chosen = selection["selected"]
    late = late_stability(screens, predictions, data["panel"][0])
    write(trial / "screen-history.json", screens)
    write(trial / "history.json", history)
    write(trial / "panel-predictions.json", predictions)
    write(trial / "epoch-checkpoints.json", checkpoint_refs)
    experiment.history_csv(trial / "learning-curves.csv", history)
    ck_files, reload, dev_score, dev_screen = {}, None, None, None
    if chosen is not None:
        epoch = chosen["epoch"]
        ck_files, reload, dev_score, dev_screen = _export(
            trial, resolved, data, metadata, head, run_id, chosen["center"], states[epoch])
    artifacts = {path.relative_to(trial).as_posix(): digest(path) for path in trial.rglob("*")
                 if path.is_file() and path.name != "result.json" and "checkpoint" not in path.relative_to(trial).parts}
    report = dict(status="completed", identity=run_id, round16_identity=resolved["identity"], arm=arm,
                  training_seed=seed, completed_epochs=30, train_rows=4000, dev_rows=2000,
                  best_epoch=None if chosen is None else chosen["epoch"],
                  reused_epochs=30 if arm == "constant" else 10,
                  new_epochs=0 if arm == "constant" else 20,
                  selection_available=chosen is not None, selected=chosen, eligible_windows=selection["eligible_windows"],
                  original_single_best=round15_ablation._selection(screens), terminal=screens[-1],
                  late_stability=late, epoch11_identity=parity, checkpoint_files=ck_files,
                  checkpoint_reload=reload, dev_metrics=dev_score, screen=dev_screen,
                  selected_train_metrics=None if chosen is None else history[chosen["epoch"]]["train"],
                  selected_dev_training_metrics=None if chosen is None else history[chosen["epoch"]]["dev"],
                  artifacts=artifacts, elapsed_seconds=elapsed, final_test_seeds_used=0)
    improve.lock_json(trial / "result.json", report)
    return report


def _trial(out, resolved, seed, arm, archive, data, metadata, review, events, deadline):
    import torch
    from kev.model import PointerHead

    trial = out / f"{arm}-{seed}"
    trial.mkdir(exist_ok=True)
    run_id = identity([resolved["identity"], seed, arm])
    if previous := experiment.completed_trial(trial, run_id):
        return previous
    started = time.monotonic()
    source_states, source_refs, source_screens, source_history = archive
    device = resolved["config"]["device"]
    head = PointerHead(metadata.head["q.weight"].shape[1], metadata.head_dim).to(device)
    if arm == "constant":
        predictions = {}
        for epoch, state in source_states.items():
            head.load_state_dict(state["head_state"])
            scored, predictions[str(epoch)] = _screen(head, data, epoch, review)
            if scored != source_screens[epoch]:
                raise ValueError("Cached control replay disagrees with its archived screen")
        return _finish_trial(trial, run_id, resolved, seed, arm, source_screens, predictions, source_history,
                             source_states, source_refs, data, metadata, head,
                             dict(status="reused_archived_control"), time.monotonic() - started)

    state = experiment.load_fit_state(trial, run_id)
    if state is None:
        state = deepcopy(source_states[10])
        state["round16"] = dict(identity=run_id, prefix_source=source_refs["10"], epoch11_identity=None,
                                panel_prediction_sha256={})
        experiment.save_fit_state(trial, state, run_id)
    if (state["round16"]["identity"] != run_id or state["round16"]["prefix_source"] != source_refs["10"]
            or state["history"][:11] != source_history[:11]
            or state["screen_history"][:11] != source_screens[:11]):
        raise ValueError("Continuation lost its exact archived prefix")
    for epoch, sha in state["round16"]["panel_prediction_sha256"].items():
        if digest(trial / f"epoch-{epoch}-predictions.json") != sha:
            raise ValueError("Saved panel predictions changed before continuation")
    fit = head_fit.FitConfig(**source_states[10]["config"])
    while state["next_epoch"] <= 30 and state["stopped"] is None:
        epoch = state["next_epoch"]
        previous = state
        state = round16_schedule.advance(head, *data["train"], *data["dev"], fit, previous, epoch, deadline)
        state["round16"] = deepcopy(previous["round16"])
        scored, predictions = _screen(head, data, epoch, review)
        if epoch == 11:
            if (not round16_schedule.state_equal(_plain_state(state), _plain_state(source_states[11]))
                    or scored != source_screens[11]):
                raise ValueError("CUDA epoch11 fails exact archived head/Adam/history/panel identity")
            state["round16"]["epoch11_identity"] = dict(
                exact=True, source=source_refs["11"], head_state_sha256=scored["head_state_sha256"],
                compared="every head, Adam moment/step/group, reference/best tensor, history and screen",
                adam_steps=693)
        state["screen_history"] = [*previous["screen_history"], scored]
        if state["round16"]["epoch11_identity"] is None:
            raise ValueError("Decay cannot proceed without the unchanged-epoch parity proof")
        # Predictions precede the atomic state pointer; an interrupted epoch replay can replace them.
        write(trial / f"epoch-{epoch}-predictions.json", predictions)
        state["round16"]["panel_prediction_sha256"][str(epoch)] = digest(trial / f"epoch-{epoch}-predictions.json")
        experiment.save_fit_state(trial, state, run_id)
        events.emit("lr_decay_epoch", seed=seed, epoch=epoch, lr=state["applied_learning_rate"],
                    max64_cost=scored["panel"]["64"]["mean_cost"], strict64=scored["panel"]["64"]["strict_errors"])
    if (state["history"][-1]["epoch"] != 30
            or set(state["round16"]["panel_prediction_sha256"]) != {str(e) for e in range(11, 31)}):
        raise ValueError("The run stopped before epoch30; the locked late-stability comparison is unavailable")
    states, refs = {}, {}
    for path in sorted((trial / "states").glob("*.pt")):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        saved = payload["state"]
        epoch = saved["history"][-1]["epoch"]
        if (payload["identity"] != run_id or saved["history"] != state["history"][:epoch + 1]
                or saved["screen_history"] != state["screen_history"][:epoch + 1]
                or round10_fit._state_hash(saved["head_state"]) != saved["screen_history"][-1]["head_state_sha256"]):
            raise ValueError("A saved continuation epoch belongs to another trajectory")
        if epoch in states and not round16_schedule.state_equal(states[epoch], saved):
            raise ValueError("Conflicting saved states for one epoch")
        states[epoch] = saved
        refs[str(epoch)] = dict(path=str(path.resolve()), sha256=digest(path), identity=run_id)
    if set(states) != set(range(10, 31)):
        raise ValueError("Continuation must save every completed epoch")
    for epoch, sha in state["round16"]["panel_prediction_sha256"].items():
        if digest(trial / f"epoch-{epoch}-predictions.json") != sha:
            raise ValueError("Panel predictions changed after their epoch was saved")
    predictions = {str(epoch): improve.read_json(trial / f"epoch-{epoch}-predictions.json") for epoch in range(11, 31)}
    return _finish_trial(trial, run_id, resolved, seed, arm, state["screen_history"], predictions,
                         state["history"], states, refs, data, metadata, head,
                         state["round16"]["epoch11_identity"], time.monotonic() - started)


def run(out, device="cuda", deadline=None):
    out = Path(out).resolve()
    with RunLock(out):
        plan, resolved, old = _bind(out, device)
        if completed := round15_review.checked_report(out):
            if completed["identity"] != resolved["identity"]:
                raise ValueError("Completed result has a different experiment identity")
            for seed in SEEDS:
                for arm in ("constant", "decay"):
                    if experiment.completed_trial(out / f"{arm}-{seed}", identity([resolved["identity"], seed, arm])) is None:
                        raise ValueError("A completed paired trial is missing")
            return completed
        from kev.checkpoint import read_meta
        from . import native

        native.configure(SimpleNamespace(device=device, threads=2))
        source = Path(plan["source_run"])
        sources = {name: Path(path) for name, path in old["sources"].items()}
        metadata = read_meta(resolved["config"]["checkpoint"])
        data = round15_ablation._training_data(source, old, sources, device)
        review = round15_review.checked_report(source / "review")
        events = experiment.Events(out)
        trials, comparisons = {}, {}
        for seed in SEEDS:
            archive = _source_states(source, seed)
            for arm in ("constant", "decay"):
                name = f"{arm}-{seed}"
                trials[name] = _trial(out, resolved, seed, arm, archive, data, metadata, review, events, deadline)
                events.emit("lr_decay_trial_completed", arm=name, selected_epoch=trials[name]["selected"]["epoch"]
                            if trials[name]["selected"] else None)
            comparisons[str(seed)] = compare(trials[f"constant-{seed}"], trials[f"decay-{seed}"])
        passed = all(item["pass_gate"] for item in comparisons.values())
        reduction = sum(item["strict64_reduction"] or 0 for item in comparisons.values())
        advance = passed and reduction >= 2
        _bind(out, device)
        report = dict(status="completed", identity=resolved["identity"], trials=trials, comparisons=comparisons,
                      both_seed_checks_pass=passed, combined_strict64_reduction=reduction,
                      combined_strict64_gate=reduction >= 2, advance_to_fresh_games=advance,
                      candidate_training_seed=SEEDS[0] if advance else None,
                      fresh_games=0, final_test_seeds_used=0,
                      protected_files_verified=round15_review.verify_snapshot(out),
                      files={path.relative_to(out).as_posix(): digest(path) for path in out.rglob("*")
                             if path.is_file() and path.name != "run.lock" and path != out / "result.json"})
        improve.lock_json(out / "result.json", report)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    result = run(args.out, args.device)
    print(json.dumps({key: value for key, value in result.items() if key not in {"trials", "files"}}, indent=2))
