"""Fit the partially restored 4k corpus using its two frozen feature archives."""

from dataclasses import asdict
import math
from pathlib import Path
import time

from . import experiment, head_fit, improve, improve_fit, round10_fit, round12_fit
from .assets import FILES
from .data import digest, read, write
from .preparation import identity
from .staged_gameplay import read_object


ARM = "keep-teacher-128-4000-kl0"


def _features(out, resolved, data, baseline):
    onpolicy = Path(resolved["onpolicy_run"])
    manifest_path = onpolicy / "features/manifest.json"
    manifest = read_object(manifest_path)
    trial = read_object(onpolicy / "training/result.json")
    onpolicy_rows = read(onpolicy / "data/train.jsonl")
    train_rows = read(out / "data/train.jsonl")
    restored = set(data["restored_indices"])
    if (len(restored) != 203 or len(train_rows) != 4000
            or any(row != (baseline["train"][i] if i in restored else onpolicy_rows[i])
                   for i, row in enumerate(train_rows))
            or round10_fit._rows_hash(onpolicy_rows) != manifest["splits"]["train"]["rows_sha256"]
            or digest(manifest_path) != trial["feature_manifest_sha256"]
            or manifest["baseline_feature_manifest_sha256"] != digest(baseline["manifest_path"])):
        raise ValueError("The retained training order or a source feature cache differs")
    cached = round12_fit._read_sealed_split(onpolicy, "train", onpolicy_rows, manifest, resolved["config"]["device"])
    old_features = baseline["features"].pop("train")
    features = [old_features[i] if i in restored else value for i, value in enumerate(cached)]
    evidence = dict(rows=4000, from_teacher_archive=len(restored), from_onpolicy_archive=len(features)-len(restored),
                    newly_encoded=0, teacher_manifest_sha256=digest(baseline["manifest_path"]),
                    onpolicy_manifest_sha256=digest(manifest_path), rows_sha256=round10_fit._rows_hash(train_rows),
                    restored_indices_sha256=identity(sorted(restored)))
    improve.lock_json(out / "feature-sources.json", evidence)
    return train_rows, features


def train(out, resolved, data, events, deadline):
    from kev.checkpoint import read_meta
    from kev.model import PointerHead

    folder = out / "training"
    folder.mkdir(exist_ok=True)
    run_id = resolved["identity"]
    if previous := experiment.completed_trial(folder, run_id):
        if (previous["arm"] != ARM or previous["final_test_seeds_used"] != 0
                or previous["feature_sources_sha256"] != digest(out / "feature-sources.json")):
            raise ValueError("Completed fit evidence differs from the registered run")
        return previous
    started = time.monotonic()
    config = resolved["config"]
    device = config["device"]
    recipe = head_fit.FitConfig(**resolved["training_recipe"])
    if recipe.seed != round12_fit.SEED or recipe.kl_weight != 0:
        raise ValueError("Expected the original KL-zero head-only recipe and training seed")
    experiment.check_budget(deadline)
    events.emit("training_started", arm=ARM, rows=4000, restored_teacher_rows=203, new_encodings=0)
    baseline = round12_fit._baseline_bundle(resolved, config, device, splits=("train", "dev"))
    rows, features = _features(out, resolved, data, baseline)
    dev_rows, dev_features = baseline["dev"], baseline["features"]["dev"]
    meta = read_meta(config["checkpoint"])
    head = PointerHead(meta.head["q.weight"].shape[1], meta.head_dim).to(device)
    head.load_state_dict(meta.head)
    if round10_fit._state_hash(head.state_dict()) != resolved["initial_head_sha256"]:
        raise ValueError("Round 14 must use the original official pointer initialization")
    round10_fit._validate_rows_features(rows, features, "train", next(head.parameters()).device)
    round10_fit._validate_rows_features(dev_rows, dev_features, "dev", next(head.parameters()).device)
    state = experiment.load_fit_state(folder, run_id)
    if state is not None and state["config"] != asdict(recipe):
        raise ValueError("Saved training state uses a different recipe")
    references = head_fit._frozen_reference(head, dev_features)

    def on_epoch(current):
        experiment.save_fit_state(folder, current, run_id)
        write(folder / "history.json", current["history"])
        last = current["history"][-1]
        events.emit("head_fit_epoch", arm=ARM, epoch=last["epoch"], best_epoch=current["best_epoch"],
                    dev_teacher_loss=last["dev"]["teacher_loss"])

    try:
        state = head_fit.fit(head, rows, features, dev_rows, dev_features, config=recipe, state=state,
                             on_epoch=on_epoch, deadline=deadline)
    except head_fit.BudgetStop as error:
        experiment.save_fit_state(folder, error.state, run_id)
        raise
    del features
    experiment.save_fit_state(folder, state, run_id)
    history = state["history"]
    write(folder / "history.json", history)
    experiment.history_csv(folder / "learning-curves.csv", history)
    round10_fit._check_initial_metrics(history[0], baseline["history"][0])
    best = state["best_epoch"]
    if (best != min(history, key=lambda row: row["dev"]["teacher_loss"])["epoch"]
            or any(row[key]["total_loss"] != row[key]["teacher_loss"] for row in history for key in ("train", "dev"))):
        raise ValueError("Best epoch or KL-zero loss differs from the training history")
    head_fit.load_best_head(head, state).requires_grad_(False).eval()
    metrics, predictions = head_fit.evaluate_head(head, dev_rows, dev_features, references=references, kl_weight=0.)
    if abs(metrics["teacher_loss"] - state["best_dev_teacher_loss"]) > 1e-6:
        raise ValueError("Loaded head differs from the selected validation checkpoint")
    checkpoint = experiment.save_best_checkpoint(
        folder, {**config, "mode": "frozen_encoder_head_only"}, meta, state["best_head_state"], run_id, best)
    round12_fit._assert_frozen_files(config, resolved, checkpoint)
    saved_head, saved_meta = round10_fit._load_head(checkpoint, device)
    if (saved_meta.extra["kev2048_experiment"]["identity"] != run_id
            or saved_meta.extra["kev2048_experiment"]["best_epoch"] != best):
        raise ValueError("Published checkpoint provenance differs from the selected head")
    reloaded = improve_fit.predict(saved_head, dev_rows, dev_features)
    parity = experiment.assert_prediction_parity(predictions, reloaded)
    write(folder / "dev-predictions.json", reloaded)
    support = ("history.json", "learning-curves.csv", "dev-predictions.json", "state.json",
               read_object(folder / "state.json")["file"])
    report = dict(status="completed", arm=ARM, identity=run_id, training_seed=recipe.seed,
                  initial_head_sha256=resolved["initial_head_sha256"], hyperparameters=asdict(recipe),
                  best_epoch=best, completed_epochs=history[-1]["epoch"], stop_reason=state.get("stopped"),
                  total_update_steps=history[-1]["epoch"] * math.ceil(len(rows) / recipe.batch_size),
                  best_dev_teacher_loss=metrics["teacher_loss"], dev_teacher_hits=metrics["best_hits"],
                  train_rows=len(rows), dev_rows=len(dev_rows), screen=improve_fit.screen_metrics(dev_rows, reloaded),
                  initial_dev_equal=True, reload_cached_dev=parity,
                  checkpoint_files={name: digest(checkpoint / name) for name in ("head.pt", *FILES)},
                  artifacts={name: digest(folder / name) for name in support}, final_test_seeds_used=0,
                  feature_sources_sha256=digest(out / "feature-sources.json"),
                  train_file_sha256=digest(out / "data/train.jsonl"), elapsed_seconds=time.monotonic()-started)
    improve.lock_json(folder / "result.json", report)
    events.emit("training_completed", arm=ARM, best_epoch=best, epochs=report["completed_epochs"])
    return report


def candidate_for(out, report):
    folder = out / "training"
    return dict(id=ARM, train_rows=4000, training_kind="head", best_epoch=report["best_epoch"],
                checkpoint=str(folder / "checkpoint"), checkpoint_files=report["checkpoint_files"],
                predictions=str(folder / "dev-predictions.json"),
                predictions_sha256=report["artifacts"]["dev-predictions.json"],
                trial_result=str(folder / "result.json"), trial_result_sha256=digest(folder / "result.json"),
                screen=report["screen"])


def evaluate_panel(out, resolved):
    path = out / "panel.json"
    previous = improve.read_json(path)
    if previous and previous["identity"] == resolved["identity"]:
        return previous
    config = resolved["config"]
    archived = round12_fit._baseline_bundle(resolved, config, config["device"], splits=("panel",))
    rows, features = archived["panel"], archived["features"]["panel"]
    head, _ = round10_fit._load_head(out / "training/checkpoint", config["device"])
    predictions = improve_fit.predict(head, rows, features)
    original = read_object(archived["run"] / "panel/result.json")["pure_teacher"]
    onpolicy = read_object(Path(resolved["onpolicy_run"]) / "panel/result.json")
    if original != onpolicy["baseline"]:
        raise ValueError("Archived one-thousand-board teacher panel controls differ")
    metrics = {"teacher-4000-kl0": original, "onpolicy-4000-kl0": onpolicy["onpolicy"],
               ARM: round10_fit._panel_summary(rows, predictions)}
    report = dict(identity=resolved["identity"], rows=len(rows), metrics=metrics, final_test_seeds_used=0)
    improve.lock_json(path, report)
    return report
