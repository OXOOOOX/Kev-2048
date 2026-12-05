"""Train a seed-matched 4k action-cost comparison on frozen features."""

import argparse
from dataclasses import asdict, replace
import gc
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from . import experiment, head_fit, improve, improve_fit, round10_fit, round12_fit, round15_review
from .assets import FILES
from .data import digest, read, write
from .preparation import RunLock, identity
from .staged_gameplay import read_object


SEEDS = (96730100, 96731100)
WEIGHTS = (0., .3)
PROBE_ROWS = 32
TARGET_HIT = 1.0
STRICT_128_MARGIN = 2
COST_128_MARGIN = .01
TEACHER_HIT_MARGIN = 10
COST_64_IMPROVEMENT = .02
STRICT_64_IMPROVEMENT = 2


def _arm_name(seed, weight):
    return f"{'ce' if weight == 0 else 'cost030'}-{seed}"


def _evaluate(head, rows_features):
    rows, features = rows_features
    predictions = improve_fit.predict(head, rows, features)
    return round15_review.score(rows, predictions)


def _guard(panel, teacher_panel, reference_panel, reference_teacher):
    return {
        "strict_128": panel["128"]["strict_errors"] <= reference_panel["128"]["strict_errors"] + STRICT_128_MARGIN,
        "cost_128": panel["128"]["mean_cost"] <= reference_panel["128"]["mean_cost"] + COST_128_MARGIN,
        "teacher_hits": teacher_panel["all"]["hits"] >= reference_teacher["all"]["hits"] - TEACHER_HIT_MARGIN,
    }


def _screen(epoch, panel, teacher_panel, review):
    gate = _guard(panel, teacher_panel, review["selfplay"]["epoch9"], review["teacher_panel"]["epoch9"])
    return dict(epoch=epoch, panel=panel, teacher_panel=teacher_panel, guard=gate,
                eligible=epoch > 0 and all(gate.values()),
                selection_key=[panel["64"]["mean_cost"], panel["64"]["strict_errors"], epoch])


def _selection(history):
    return min((row for row in history if row["eligible"]), key=lambda row: row["selection_key"], default=None)


def _input_paths(out, sources, config):
    paths = [
        out / name for name in (
            "plan.json", "resolved-config.json", "source-snapshot.json", "data/manifest.json", "data/panel.jsonl",
            "review/result.json", "review/features.json", "review/panel.features", "review/epoch9-predictions.json",
            "learnability/result.json",
        )
    ]
    for key in ("teacher", "onpolicy", "restored"):
        root = sources[key]
        paths.extend(root / name for name in ("resolved-config.json", "result.json", "training/result.json", "data/train.jsonl"))
        if key != "restored":
            manifest_path = root / "features/manifest.json"
            paths.append(manifest_path)
            manifest = read_object(manifest_path)
            splits = ("train", "dev", "panel") if key == "teacher" else ("train",)
            paths.extend(Path(shard["path"]) for name in splits for shard in manifest["splits"][name]["shards"])
    paths.extend((sources["restored"] / "data/manifest.json", sources["teacher"] / "data/panel.jsonl",
                  Path(config["data"]) / "dev.jsonl"))
    return paths


def _locked_plan(out, folder, resolved, device):
    sources = {name: Path(value).resolve() for name, value in resolved["sources"].items()}
    config = resolved["config"]
    previous = read_object(sources["restored"] / "resolved-config.json")
    expected_recipe = asdict(head_fit.FitConfig(seed=SEEDS[0], kl_weight=0.))
    if previous["config"] != config or previous["training_recipe"] != expected_recipe:
        raise ValueError("The archived 4k control uses a different frozen training recipe")
    declared = read_object(out / "plan.json")["cost_ablation_if_learnable"]
    if (declared["loss_weights"] != list(WEIGHTS) or declared["seeds"] != list(SEEDS)
            or any(declared[k] != expected_recipe[v] for k, v in (
                ("kl", "kl_weight"), ("lr", "lr"), ("batch_size", "batch_size"),
                ("weight_decay", "weight_decay"), ("max_epochs", "max_epochs")))):
        raise ValueError("The ablation recipe differs from the registered comparison")
    snapshot, frozen = experiment.frozen_identity(Path(config["base"]), Path(config["checkpoint"]))
    frozen["checkpoint/head.pt"] = digest(Path(config["checkpoint"]) / "head.pt")
    if frozen != previous["frozen_files"]:
        raise ValueError("The original official initialization or frozen encoder changed")
    if device not in ("cpu", "cuda"):
        raise ValueError("The ablation supports CPU or CUDA")

    paths = _input_paths(out, sources, config)
    pins = {str(path.resolve()): digest(path) for path in paths}
    code = (Path(__file__), *(Path(__file__).with_name(name) for name in (
        "round15_review.py", "round10_fit.py", "round12_fit.py", "head_fit.py", "improve_fit.py",
        "feature_cache.py", "experiment.py", "native.py")))
    implementation = {path.name: digest(path) for path in code}
    plan = dict(
        schema_version=1, round15_identity=resolved["identity"], input_sha256=pins,
        implementation_sha256=implementation, official_frozen_files=frozen,
        official_initial_head_state_sha256=previous["initial_head_sha256"],
        device=device, threads=2, train_rows=4000, dev_rows=2000, panel_rows=256, teacher_panel_rows=1000,
        row_sampling="identical sealed R14 JSONL bytes and row order in every trial",
        feature_sources="R10 at the 203 restored indices; R12 elsewhere; zero new encodings",
        opt_config=expected_recipe, stage_weights=None, loss_weights=list(WEIGHTS), seeds=list(SEEDS),
        shuffle="random.Random(seed + epoch) over row indices", training_hit_stop=TARGET_HIT,
        training_stop="30 complete epochs or 100% training best-action hits", patience_used=False,
        selection=dict(allowed_epochs="completed update epochs 1 through 30", reference="R14 epoch9 on identical panels",
                       guard=dict(strict_128_margin=STRICT_128_MARGIN, cost_128_margin=COST_128_MARGIN,
                                  teacher_hit_margin=TEACHER_HIT_MARGIN),
                       key=["max64_mean_cost", "max64_strict_errors", "earliest_epoch"]),
        advancement=dict(cost_64_improvement=COST_64_IMPROVEMENT, strict_64_improvement=STRICT_64_IMPROVEMENT,
                         cost_128_margin=COST_128_MARGIN, strict_128_margin=STRICT_128_MARGIN,
                         teacher_hit_margin=TEACHER_HIT_MARGIN, every_seed_must_pass=True, game_seeded_head=SEEDS[0]),
        checkpoint_probe=dict(rows=PROBE_ROWS, route="cached official single-board FP32 features",
                              native_encoder_check="before any eventual whole-game run"),
        final_test_seeds_used=0,
    )
    plan["identity"] = identity(plan)
    improve.lock_json(folder / "plan.json", plan)
    return plan, snapshot, sources


def _check_inputs(plan, snapshot, config):
    from .feature_cache import frozen_inputs

    if (snapshot != frozen_inputs(Path(config["base"]), Path(config["checkpoint"]))
            or digest(Path(config["checkpoint"]) / "head.pt") != plan["official_frozen_files"]["checkpoint/head.pt"]
            or any(digest(Path(path)) != sha for path, sha in plan["input_sha256"].items())
            or any(digest(Path(__file__).with_name(name)) != sha for name, sha in plan["implementation_sha256"].items())):
        raise ValueError("An ablation input or implementation changed")


def _training_data(out, resolved, sources, device):
    archived = round15_review.archived
    teacher, teacher_features = archived(sources["teacher"], "train", device)
    onpolicy, onpolicy_features = archived(sources["onpolicy"], "train", device)
    rows_path = sources["restored"] / "data/train.jsonl"
    rows = read(rows_path)
    restored_data = read_object(sources["restored"] / "data/manifest.json")
    restored = set(restored_data["restored_indices"])
    raw = [p.read_bytes().splitlines(keepends=True) for p in (
        rows_path, sources["teacher"] / "data/train.jsonl", sources["onpolicy"] / "data/train.jsonl")]
    if (len(restored) != 203 or not restored.issubset(range(4000))
            or any(len(r) != 4000 for r in (rows, teacher, onpolicy, *raw))):
        raise ValueError("The archived 4k data or restored index count changed")
    for index in range(len(rows)):
        old_row, old_line = (teacher[index], raw[1][index]) if index in restored else (onpolicy[index], raw[2][index])
        if rows[index] != old_row or raw[0][index] != old_line:
            raise ValueError(f"The archived R14 training row at index {index} differs from its feature source")
    train_features = [teacher_features[i] if i in restored else f for i, f in enumerate(onpolicy_features)]
    boards = read(out / "data/panel.jsonl")
    if len(boards) != 256 or not (out / "review/panel.features").is_file():
        raise ValueError("The ablation requires the already sealed selfplay features")
    dev = archived(sources["teacher"], "dev", device)
    teacher_panel = archived(sources["teacher"], "panel", device)
    if len(dev[0]) != 2000 or len(teacher_panel[0]) != 1000:
        raise ValueError("The cached development and teacher-panel sizes changed")
    return dict(train=(rows, train_features), dev=dev, teacher_panel=teacher_panel,
                panel=(boards, round15_review.panel_features(out, resolved, device, boards)))


def _run_id(plan, seed, weight):
    return identity([plan["identity"], seed, weight])


def _trial_evidence(trial, run_id, seed, weight):
    report = experiment.completed_trial(trial, run_id)
    if report is not None and (report["training_seed"] != seed or report["action_cost_weight"] != weight
                               or report["arm"] != _arm_name(seed, weight) or report["final_test_seeds_used"] != 0):
        raise ValueError("Completed trial has different ablation settings")
    return report


def _export(trial, config, data, head, metadata, run_id, selected, state, frozen):
    import torch

    weights = state["selected_head_state"]
    if round10_fit._state_hash(weights) != selected["head_state_sha256"]:
        raise ValueError("The selected epoch weights differ from those scored during optimization")
    head.load_state_dict(weights)
    dev_rows, dev_features = data["dev"]
    predictions = improve_fit.predict(head, dev_rows, dev_features)
    checkpoint = experiment.save_best_checkpoint(trial, {**config, "mode": "frozen_encoder_head_only"}, metadata,
                                                  weights, run_id, selected["epoch"])
    round12_fit._assert_frozen_files(config, {"frozen_files": frozen}, checkpoint)
    loaded, loaded_metadata = round10_fit._load_head(checkpoint, config["device"])
    provenance = loaded_metadata.extra["kev2048_experiment"]
    actual_weights = loaded.state_dict()
    if (provenance["identity"] != run_id or provenance["best_epoch"] != selected["epoch"]
            or loaded_metadata.temperature != 1.0 or set(actual_weights) != set(weights)
            or any(not torch.equal(value.cpu(), weights[name].cpu()) for name, value in actual_weights.items())):
        raise ValueError("The reloaded official checkpoint differs from the selected weights")
    reloaded = improve_fit.predict(loaded, dev_rows, dev_features)
    parity = experiment.assert_prediction_parity(predictions, reloaded)
    probes = experiment.stratified_indices(dev_rows, maximum=PROBE_ROWS)
    probe_parity = experiment.assert_prediction_parity([predictions[i] for i in probes], [reloaded[i] for i in probes])
    if parity["max_abs_probability_error"] != 0 or len(probes) != PROBE_ROWS:
        raise ValueError("Cached single-board checkpoint replay differs")
    if (_evaluate(loaded, data["panel"]) != selected["panel"]
            or _evaluate(loaded, data["teacher_panel"]) != selected["teacher_panel"]):
        raise ValueError("The reloaded checkpoint does not reproduce its selected panel metrics")
    write(trial / "dev-predictions.json", reloaded)
    return (
        {name: digest(checkpoint / name) for name in ("head.pt", *FILES)},
        dict(cached_dev=parity, cached_probes=probe_parity, probe_indices=probes,
             native_encoder_verified=False, native_encoder_gate="required before eventual games"),
        round15_review.score(dev_rows, reloaded),
        improve_fit.screen_metrics(dev_rows, reloaded),
    )


def _train_trial(trial, plan, config, data, metadata, review, seed, weight, events, deadline):
    from kev.model import PointerHead

    trial.mkdir(exist_ok=True)
    run_id = _run_id(plan, seed, weight)
    if previous := _trial_evidence(trial, run_id, seed, weight):
        return previous
    fit = replace(head_fit.FitConfig(**plan["opt_config"]), seed=seed)
    recipe = improve_fit.Recipe(action_cost_weight=weight)
    head = PointerHead(metadata.head["q.weight"].shape[1], metadata.head_dim).to(config["device"])
    head.load_state_dict(metadata.head)
    if round10_fit._state_hash(head.state_dict()) != plan["official_initial_head_state_sha256"]:
        raise ValueError("The ablation did not start from the official pointer")

    arm = _arm_name(seed, weight)
    state = experiment.load_fit_state(trial, run_id)
    if state is None:
        screens = [_screen(0, _evaluate(head, data["panel"]), _evaluate(head, data["teacher_panel"]), review)]
        screens[0]["head_state_sha256"] = plan["official_initial_head_state_sha256"]
        selected_weights = None
    else:
        screens = list(state["screen_history"])
        selected_weights = state["selected_head_state"]
        if [row["epoch"] for row in screens] != [row["epoch"] for row in state["history"]]:
            raise ValueError("Saved training and screening epoch histories differ")
        selected = _selection(screens)
        if ((selected is None) != (selected_weights is None)
                or selected is not None and round10_fit._state_hash(selected_weights) != selected["head_state_sha256"]):
            raise ValueError("The saved selection and selected weights differ")

    def persist(value):
        value["screen_history"] = screens
        value["selected_head_state"] = selected_weights
        experiment.save_fit_state(trial, value, run_id)

    def save_epoch(value):
        nonlocal selected_weights
        epoch = value["history"][-1]["epoch"]
        if epoch != len(screens):
            raise ValueError("An ablation epoch skipped its scheduled evaluation")
        latest = _screen(epoch, _evaluate(head, data["panel"]), _evaluate(head, data["teacher_panel"]), review)
        latest["head_state_sha256"] = round10_fit._state_hash(value["head_state"])
        screens.append(latest)
        selected = _selection(screens)
        if selected is latest:
            selected_weights = value["head_state"]
        persist(value)
        events.emit("cost_ablation_epoch", arm=arm, seed=seed, weight=weight, epoch=epoch,
                    eligible=latest["eligible"], max64_cost=latest["panel"]["64"]["mean_cost"],
                    max64_strict_errors=latest["panel"]["64"]["strict_errors"],
                    selected_epoch=None if selected is None else selected["epoch"])

    started = time.monotonic()
    events.emit("cost_ablation_trial", arm=arm, seed=seed, weight=weight)
    try:
        state = improve_fit.fit(head, *data["train"], *data["dev"], fit, recipe, state=state, on_epoch=save_epoch,
                                deadline=deadline, target_train_hit=TARGET_HIT)
    except head_fit.BudgetStop as error:
        persist(error.state)
        raise
    persist(state)
    history = state["history"]
    terminal = history[-1]
    if (terminal["epoch"] != len(screens) - 1
            or any(row[key]["objective"] != row[key]["total_loss"] for row in history for key in ("train", "dev"))
            or (terminal["epoch"] != fit.max_epochs and terminal["train"]["best_rate"] != TARGET_HIT)):
        raise ValueError("A KL-zero ablation did not finish its registered fixed epoch schedule")
    write(trial / "history.json", history)
    write(trial / "screen-history.json", screens)
    experiment.history_csv(trial / "learning-curves.csv", history)
    selected = _selection(screens)
    if selected is not None:
        ck_files, parity, dev_score, dev_screen = _export(
            trial, config, data, head, metadata, run_id, selected, state, plan["official_frozen_files"])
    else:
        head.load_state_dict(state["head_state"])
        ck_files, parity, dev_screen = {}, None, None
        dev_score = _evaluate(head, data["dev"])
    scored = screens[-1] if selected is None else selected
    artifacts = {name: digest(trial / name) for name in (
        "history.json", "screen-history.json", "learning-curves.csv", "state.json")}
    artifacts.update({path.relative_to(trial).as_posix(): digest(path) for path in (trial / "states").glob("*.pt")})
    if ck_files:
        artifacts["dev-predictions.json"] = digest(trial / "dev-predictions.json")
    report = dict(status="completed", identity=run_id, arm=arm, training_seed=seed, hyperparameters=asdict(fit),
                  initial_head_sha256=plan["official_initial_head_state_sha256"], plan_identity=plan["identity"],
                  action_cost_weight=weight, selection_available=selected is not None, best_epoch=None if selected is None else selected["epoch"],
                  scored_epoch=scored["epoch"], evaluation_role="selected_checkpoint" if selected is not None else "terminal_diagnostic",
                  completed_epochs=terminal["epoch"], stop_reason=state["stopped"],
                  update_steps=math.ceil(len(data["train"][0]) / fit.batch_size) * terminal["epoch"],
                  train_rows=len(data["train"][0]), dev_rows=len(data["dev"][0]),
                  selected=selected, train_metrics=history[scored["epoch"]]["train"],
                  dev_training_metrics=history[scored["epoch"]]["dev"], dev_metrics=dev_score, screen=dev_screen,
                  panel=scored["panel"], teacher_panel=scored["teacher_panel"], checkpoint_files=ck_files,
                  checkpoint_reload=parity, artifacts=artifacts, final_test_seeds_used=0,
                  elapsed_seconds=time.monotonic() - started)
    improve.lock_json(trial / "result.json", report)
    events.emit("cost_ablation_trial_completed", arm=arm, seed=seed, weight=weight, epochs=terminal["epoch"],
                selected_epoch=report["best_epoch"])
    return report


def compare(ce, cost):
    if not (ce["selection_available"] and cost["selection_available"]):
        return dict(pass_gate=False, both_eligible=False, checks=None)
    before, after = ce["panel"]["64"], cost["panel"]["64"]
    checks = _guard(cost["panel"], cost["teacher_panel"], ce["panel"], ce["teacher_panel"])
    checks.update(cost_64=after["mean_cost"] <= before["mean_cost"] - COST_64_IMPROVEMENT,
                  strict_64=after["strict_errors"] <= before["strict_errors"] - STRICT_64_IMPROVEMENT)
    return dict(pass_gate=all(checks.values()), both_eligible=True, checks=checks,
                cost_64_reduction=before["mean_cost"] - after["mean_cost"],
                strict_64_reduction=before["strict_errors"] - after["strict_errors"])


def _candidate(trial, report):
    return dict(id=report["arm"], train_rows=report["train_rows"], training_kind="head", best_epoch=report["best_epoch"],
                checkpoint=str(trial / "checkpoint"), checkpoint_files=report["checkpoint_files"],
                predictions=str(trial / "dev-predictions.json"), predictions_sha256=report["artifacts"]["dev-predictions.json"],
                trial_result=str(trial / "result.json"), trial_result_sha256=digest(trial / "result.json"),
                screen=report["screen"])


def run(out, device="cuda", deadline=None, *, plan_only=False):
    """Run or resume the approved ablation, with the caller's optional deadline."""
    from kev.checkpoint import read_meta

    out = Path(out).resolve()
    folder = out / "ablation"
    with RunLock(out):
        resolved = read_object(out / "resolved-config.json")
        if (resolved["identity"] != identity({k: v for k, v in resolved.items() if k != "identity"})
                or resolved["plan_sha256"] != digest(out / "plan.json")
                or resolved["source_snapshot_sha256"] != digest(out / "source-snapshot.json")):
            raise ValueError("The locked Round 15 plan or source snapshot changed")
        round15_review.verify_snapshot(out)
        learning = round15_review.checked_report(out / "learnability")
        review = round15_review.checked_report(out / "review")
        if learning is None or review is None:
            raise ValueError("The ablation requires completed review and learnability evidence")
        if (any(report["identity"] != resolved["identity"] or report["final_test_seeds_used"] != 0
                for report in (learning, review)) or resolved["final_test_seeds_used"] != 0):
            raise ValueError("The preceding review and learnability results are not bound to this development run")
        if not learning["all_sizes_learnable"]:
            return dict(status="skipped", reason="learnability_gate", final_test_seeds_used=0)
        folder.mkdir(exist_ok=True)
        plan, snapshot, sources = _locked_plan(out, folder, resolved, device)
        config = {**resolved["config"], "device": device}
        if plan_only:
            return dict(status="planned", identity=plan["identity"], trials=4, final_test_seeds_used=0)
        if previous := round15_review.checked_report(folder):
            if previous["identity"] != plan["identity"]:
                raise ValueError("A saved ablation result belongs to another plan")
            for seed in SEEDS:
                for weight in WEIGHTS:
                    if _trial_evidence(folder / _arm_name(seed, weight), _run_id(plan, seed, weight), seed, weight) is None:
                        raise ValueError("A completed ablation is missing a matched trial")
            return previous

        from . import native

        native.configure(SimpleNamespace(device=device, threads=2))
        metadata = read_meta(config["checkpoint"])
        data = _training_data(out, resolved, sources, device)
        events = experiment.Events(folder)
        trials, comparisons = {}, {}
        for seed in SEEDS:
            for weight in WEIGHTS:
                arm = _arm_name(seed, weight)
                trials[arm] = _train_trial(folder / arm, plan, config, data, metadata, review, seed, weight, events, deadline)
                gc.collect()
            comparisons[str(seed)] = compare(trials[_arm_name(seed, WEIGHTS[0])], trials[_arm_name(seed, WEIGHTS[1])])
        _check_inputs(plan, snapshot, config)
        round15_review.verify_snapshot(out)
        advance = all(report["pass_gate"] for report in comparisons.values())
        fixed = _arm_name(SEEDS[0], WEIGHTS[1])
        files = {"plan.json": digest(folder / "plan.json")}
        files.update({f"{arm}/result.json": digest(folder / arm / "result.json") for arm in trials})
        report = dict(status="completed", identity=plan["identity"], trials=trials, comparisons=comparisons,
                      consistent_improvement=advance, advance_to_fresh_games=advance,
                      candidate=_candidate(folder / fixed, trials[fixed]) if advance else None,
                      fresh_games=0, final_test_seeds_used=0, files=files)
        improve.lock_json(folder / "result.json", report)
        events.emit("cost_ablation_completed", status="completed", consistent_improvement=advance)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    result = run(args.out, device=args.device, plan_only=args.plan_only)
    print(json.dumps({key: result[key] for key in result if key not in {"trials", "files"} or args.plan_only}))
