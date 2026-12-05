"""Fit the original frozen head on a small, independently collected data mix."""

import copy
from dataclasses import asdict
from pathlib import Path
import time

from . import experiment, feature_cache, improve
from .assets import FILES, ORIGINAL_DIGESTS
from .data import digest, write
from .preparation import identity


def mixed_indices(master, train):
    """Keep the mixed row order while binding every reused row to its original feature."""
    positions = {(row["episode_id"], row["ply"]): i for i, row in enumerate(master)}
    if len(positions) != len(master):
        raise ValueError("Duplicate master training row identity")
    seen, indices = set(), []
    for row in train:
        key = (row["episode_id"], row["ply"])
        if key in seen:
            raise ValueError("Duplicate mixed training row identity")
        seen.add(key)
        index = positions.get(key)
        if index is None:
            if row.get("source_policy") != "current-kev" or row.get("split") != "train":
                raise ValueError("Mixed training row is absent from the master and fresh collection")
        elif master[index] != row:
            raise ValueError("Reused mixed training row differs from the original master")
        indices.append(index)
    return indices


def _new_features(out, config, inputs, head, rows, master_key, events, deadline):
    import torch
    from . import native

    path = out / "new.features"
    counts = [len(row["valid_moves"]) for row in rows]
    key = identity(dict(schema_version=1, master_key=master_key, rows_sha256=identity(rows)))
    experiment.check_budget(deadline)
    tokenizer, model, _ = native.local_model(Path(config["base"]), Path(config["checkpoint"]), config["device"])
    if any(p.requires_grad for p in model.parameters()) or model.head.temperature != 1.0:
        raise ValueError("Fresh features require the frozen official encoder and head")
    if any(not torch.equal(value, model.head.state_dict()[name]) for name, value in head.state_dict().items()):
        raise ValueError("Official head changed while loading the new training boards")
    width = model.lm.config.hidden_size
    hit = path.exists()
    if hit:
        features, error = feature_cache.read_features(path, key, counts, width, config["device"])
        if error:
            raise ValueError(f"Invalid local mixed feature cache: {error}")
    else:
        features = []
        for start in range(0, len(rows), 8):
            experiment.check_budget(deadline)
            features.extend(experiment.official_features(tokenizer, model, rows[start:start + 8]))
            if len(features) % 32 == 0 or len(features) == len(rows):
                events.emit("train_encoding", step=len(features), total=len(rows), cache="miss",
                            split="new_training_boards")
        feature_cache.write_features(path, key, features, counts, width)
        loaded, error = feature_cache.read_features(path, key, counts, width, config["device"])
        if error or any(not torch.equal(q, rq) or not torch.equal(k, rk)
                        for (q, k), (rq, rk) in zip(features, loaded, strict=True)):
            raise ValueError("Fresh feature cache changed on round trip")
        features = loaded
    sample = experiment.stratified_indices(rows)
    experiment.check_budget(deadline)
    parity = native.parity(tokenizer, model, [rows[i] for i in sample], [features[i] for i in sample])
    if digest(Path(config["checkpoint"]) / "head.pt") != inputs["initial_head_sha256"]:
        raise ValueError("Frozen initialization changed while encoding mixed training boards")
    events.emit("feature_cache_reused" if hit else "fresh_features_encoded", split="new_training_boards",
                rows=len(rows), parity=parity)
    return features, dict(key=key, status="hit" if hit else "miss", rows=len(rows), parity=parity,
                          file_sha256=digest(path), round_trip_verified=not hit)


def run(out: Path, config: dict, resolved: dict, snapshot, master: list[dict], train: list[dict],
        dev: list[dict], events, deadline: float) -> dict:
    """Resume or finish the exact original optimization recipe on the new 2k mix."""
    if (len(master), len(train), len(dev)) != (8000, 2000, 2000):
        raise ValueError("Expected an 8k master and a 2k mixed training and development split")
    indices = mixed_indices(master, train)
    fresh_rows = [row for row, index in zip(train, indices, strict=True) if index is None]
    if len(fresh_rows) not in (160, 200):
        raise ValueError("Expected 160 or 200 independently collected training rows")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cache_source = Path(config["cache_run"])
    cache_path = cache_source / "feature-cache.json"
    cache = improve.read_json(cache_path)
    original_run = improve.read_json(cache_source / "result.json")
    if cache is None or not original_run or original_run.get("status") != "completed" or original_run.get("feature_cache") != cache:
        raise ValueError("The sealed 8k feature cache descriptor is required")
    run_identity = resolved["identity"]
    initial_sha = resolved["files"]["checkpoint/head.pt"]
    if initial_sha != ORIGINAL_DIGESTS["head.pt"] or digest(Path(config["checkpoint"]) / "head.pt") != initial_sha:
        raise ValueError("Correction training requires the pinned official initial head")
    inputs = dict(identity=run_identity, mixed_rows_sha256=identity(train), indices_sha256=identity(indices),
                  dev_file_sha256=resolved["data_files"]["dev.jsonl"], initial_head_sha256=initial_sha,
                  original_cache_sha256=digest(cache_path), cached_rows=len(train) - len(fresh_rows),
                  new_rows=len(fresh_rows))
    inputs_path = out / "fit-inputs.json"
    if not inputs_path.is_file() and any(out.iterdir()):
        raise ValueError("Existing mixed trial is missing its input identity")
    improve.lock_json(inputs_path, inputs)
    if prior := experiment.completed_trial(out, run_identity):
        return prior
    experiment.check_budget(deadline)

    import torch
    from . import head_fit, native

    loaded, cache_checks, initial, meta = improve.cached_inputs(
        config, resolved, snapshot, dict(train=master, dev=dev), cache, events, deadline)
    new, new_cache = _new_features(out, config, inputs, initial, fresh_rows, cache_checks["train"]["master_key"],
                                  events, deadline)
    fresh = iter(new)
    train_features = [next(fresh) if index is None else loaded["train"][index] for index in indices]
    dev_features = loaded["dev"]
    cache_report = dict(original=cache_checks, new=new_cache, cached_train_rows=inputs["cached_rows"],
                        new_train_rows=len(fresh_rows), dev_rows=len(dev_features), original_cache_read_only=True)
    write(out / "feature-cache.json", cache_report)

    initial_tensors = {name: value.detach().cpu().clone() for name, value in initial.state_dict().items()}
    working = copy.deepcopy(initial).requires_grad_(True)
    baseline_refs = head_fit._frozen_reference(initial, dev_features)
    baseline_metrics, baseline_predictions = head_fit.evaluate_head(
        initial, dev, dev_features, references=baseline_refs, kl_weight=0)
    write(out / "baseline-dev.json", dict(metrics=baseline_metrics, predictions=baseline_predictions))
    fit_config = head_fit.FitConfig(lr=8e-5, kl_weight=.15, batch_size=64, max_epochs=30,
                                    patience=3, improvement_threshold=.005, weight_decay=.02,
                                    grad_clip=1.0, seed=96729100)
    saved = experiment.load_fit_state(out, run_identity)
    trial_events = experiment.Events(out)

    def save_epoch(state):
        experiment.save_fit_state(out, state, run_identity)
        write(out / "history.json", state["history"])
        entry = state["history"][-1]
        fields = dict(trial=out.name, epoch=entry["epoch"], epochs=fit_config.max_epochs,
                      loss=entry["dev"]["teacher_loss"], train_loss=entry["train"]["teacher_loss"],
                      best_dev_teacher_loss=state["best_dev_teacher_loss"],
                      dev_best_rate=entry["dev"]["best_rate"], stale_epochs=state["significant_stale_epochs"])
        events.emit("head_fit", **fields)
        trial_events.emit("head_fit", **fields)

    events.emit("head_fit", trial=out.name, epoch=(saved["next_epoch"] - 1 if saved else 0),
                epochs=fit_config.max_epochs)
    start = time.perf_counter()
    try:
        state = head_fit.fit(working, train, train_features, dev, dev_features, config=fit_config,
                             state=saved, on_epoch=save_epoch, deadline=deadline)
    except head_fit.BudgetStop as error:
        experiment.save_fit_state(out, error.state, run_identity)
        write(out / "history.json", error.state["history"])
        raise experiment.ExperimentBudgetStop(str(error)) from error
    experiment.save_fit_state(out, state, run_identity)
    history = state["history"]
    write(out / "history.json", history)
    experiment.history_csv(out / "learning-curves.csv", history)
    best = min(history, key=lambda entry: entry["dev"]["teacher_loss"])
    best_epoch = best["epoch"]
    if best_epoch != state["best_epoch"] or state["config"] != asdict(fit_config):
        raise ValueError("Completed fit state differs from the original recipe or selected epoch")
    head_fit.load_best_head(working, state).requires_grad_(False).eval()
    changed = {name: int((value.detach().cpu() != initial_tensors[name]).sum())
               for name, value in working.state_dict().items()}
    candidate_metrics, candidate_predictions = head_fit.evaluate_head(
        working, dev, dev_features, references=baseline_refs, kl_weight=fit_config.kl_weight)
    if abs(candidate_metrics["teacher_loss"] - state["best_dev_teacher_loss"]) > 1e-6:
        raise ValueError("Restored correction head disagrees with selected development loss")

    experiment.check_budget(deadline)
    events.emit("checkpoint_save", trial=out.name, epoch=best_epoch)
    checkpoint = experiment.save_best_checkpoint(
        out, {**config, "mode": "frozen_encoder_head_only"}, meta, state["best_head_state"], run_identity, best_epoch)
    checkpoint_files = {name: digest(checkpoint / name) for name in ("head.pt", *FILES)}
    experiment.check_budget(deadline)
    events.emit("official_reload", trial=out.name)
    base = Path(config["base"])
    tokenizer, reloaded, _ = native.local_model(base, checkpoint, config["device"])
    loaded_metrics, loaded_predictions = head_fit.evaluate_head(
        reloaded.head, dev, dev_features, references=baseline_refs, kl_weight=fit_config.kl_weight)
    full_parity = experiment.assert_prediction_parity(candidate_predictions, loaded_predictions)
    sample = experiment.stratified_indices(dev)
    experiment.check_budget(deadline)
    native_parity = native.parity(tokenizer, reloaded, [dev[i] for i in sample], [dev_features[i] for i in sample])
    if (snapshot != feature_cache.frozen_inputs(base, Path(config["checkpoint"]))
            or digest(Path(config["checkpoint"]) / "head.pt") != initial_sha
            or digest(cache_path) != inputs["original_cache_sha256"]
            or any(checkpoint_files[name] != resolved["files"][f"checkpoint/{name}"] for name in FILES)
            or any(not torch.equal(value, initial.state_dict()[name].cpu()) for name, value in initial_tensors.items())):
        raise ValueError("Frozen encoder or initial pointer changed during correction training")

    write(out / "dev-predictions.json", loaded_predictions)
    experiment.check_budget(deadline)
    artifacts = ("fit-inputs.json", "feature-cache.json", "baseline-dev.json", "new.features",
                 "history.json", "learning-curves.csv", "dev-predictions.json", "state.json")
    report = dict(status="completed", identity=run_identity, trial=out.name, train_rows=len(train), dev_rows=len(dev),
                  hyperparameters=state["config"], completed_epochs=history[-1]["epoch"], best_epoch=best_epoch,
                  stop_reason=state.get("stopped") or "max_epochs", best_dev_teacher_loss=state["best_dev_teacher_loss"],
                  baseline_dev=baseline_metrics, candidate_dev=loaded_metrics, best_train=best["train"],
                  changed_parameters=changed, baseline_fallback=best_epoch == 0, checkpoint_files=checkpoint_files,
                  reload_cached_dev=full_parity, reload_official_native=native_parity,
                  evaluation_arithmetic="official_single_board_forward",
                  final_head_sha256=checkpoint_files["head.pt"], original_initial_head_sha256=initial_sha,
                  cached_train_rows=inputs["cached_rows"], new_train_rows=len(fresh_rows), feature_cache=cache_report,
                  elapsed_seconds=time.perf_counter() - start,
                  artifacts={name: digest(out / name) for name in artifacts})
    write(out / "result.json", report)
    trial_events.emit("completed", status="completed", epoch=best_epoch, loss=loaded_metrics["teacher_loss"])
    events.emit("trial_completed", trial=out.name, epoch=best_epoch, loss=loaded_metrics["teacher_loss"])
    return report
