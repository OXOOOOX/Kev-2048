"""Nested frozen-head training ladder for the 1k/2k/4k/6k/8k arms.

The caller owns model loading and the shared run budget.  This module owns the
sealed feature union, per-arm resumable optimization, checkpoint reload, and
fixed development evidence.  It intentionally uses the project's production
cache and checkpoint helpers rather than introducing a second training path.
"""

from __future__ import annotations

import copy
from dataclasses import asdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

import torch

from . import correction_fit, experiment, head_fit, improve, improve_fit
from .assets import FILES
from .data import digest, write


MASTER_ROWS = 8000
DEV_ROWS = 2000
UNION_ROWS = 8000
ARM_SIZES = (1000, 2000, 4000, 6000, 8000)
EPOCHS = 30
# Existing production recipe: max_epochs=30, patience=3, relative min delta=.005.
PATIENCE = 3
MIN_DELTA = .005
LR = 8e-5
KL_WEIGHT = .15
WEIGHT_DECAY = .02
BATCH_SIZE = 64
GRAD_CLIP = 1.0
SEED = 96729100
FIXED_NATIVE_ROWS = 32
BUCKET_MAX_TILES = (64, 128)


class Round7Error(ValueError):
    """Invalid ladder input, cache, or persisted arm evidence."""


class Round7BudgetStop(experiment.ExperimentBudgetStop):
    """The current arm stopped before a complete epoch was committed."""

    def __init__(self, state: Mapping[str, Any]):
        super().__init__("round7 budget expired; resume the arm explicitly")
        self.state = dict(state)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def _json_hash(value: Any) -> str:
    try:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise Round7Error("round7 identities must be JSON serializable") from error
    return hashlib.sha256(encoded).hexdigest()


def _rows_hash(rows: Sequence[Mapping[str, Any]]) -> str:
    return _json_hash(list(rows))


def _state_hash(state: Mapping[str, torch.Tensor]) -> str:
    stream = io.BytesIO()
    torch.save({name: value.detach().cpu() for name, value in sorted(state.items())}, stream)
    return hashlib.sha256(stream.getvalue()).hexdigest()


def _features_hash(features: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> str:
    stream = io.BytesIO()
    torch.save([(query.detach().cpu(), options.detach().cpu()) for query, options in features], stream)
    return hashlib.sha256(stream.getvalue()).hexdigest()


def _validate_rows_features(rows: Sequence[Mapping[str, Any]], features: Sequence[Any], name: str,
                            device: torch.device | None = None) -> None:
    try:
        head_fit._validate_inputs(rows, features, name)
    except head_fit.FitError as error:
        raise Round7Error(str(error)) from error
    width = None
    for index, (query, options) in enumerate(features):
        if query.dtype != torch.float32 or options.dtype != torch.float32:
            raise Round7Error(f"{name}[{index}] features must be FP32")
        if device is not None and (query.device != device or options.device != device):
            raise Round7Error(f"{name}[{index}] features must be on the head device")
        if width is None:
            width = int(query.shape[0])
        elif int(query.shape[0]) != width:
            raise Round7Error(f"{name} query widths must match")


def _validate_head(head: torch.nn.Module) -> None:
    parameters = list(head.parameters())
    if not parameters or any(p.dtype != torch.float32 or not p.requires_grad for p in parameters):
        raise Round7Error("round7 requires a trainable FP32 head")
    if any(p.device.type == "meta" for p in parameters):
        raise Round7Error("round7 head cannot be on meta device")
    if getattr(head, "temperature", 1.0) != 1.0:
        raise Round7Error("round7 requires head temperature 1")


def _file_hash(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _lock(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise Round7Error(f"invalid round7 lock: {path}") from error
        if old != value:
            raise Round7Error(f"round7 locked inputs changed: {path}")
    else:
        _atomic_json(path, value)


def _arm_name(folder: Path) -> str:
    name = folder.name
    allowed = "|".join(str(size) for size in ARM_SIZES)
    if not re.fullmatch(rf"scale-(?:{allowed})", name):
        raise Round7Error("arm folder must be scale-1000/2000/4000/6000/8000")
    return name


def _bucket_metrics(rows: Sequence[Mapping[str, Any]], predictions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for maximum in BUCKET_MAX_TILES:
        selected = [(row, prediction) for row, prediction in zip(rows, predictions, strict=True)
                    if row.get("max_tile") == maximum]
        costs: list[float] = []
        wrong: list[float] = []
        hits = 0
        for row, prediction in selected:
            move = prediction["predicted"]
            if move not in row["valid_moves"]:
                raise Round7Error("bucket prediction selected an illegal move")
            cost = float(improve_fit.action_costs(row)[row["valid_moves"].index(move)])
            costs.append(cost)
            if move in row["best_actions"]:
                hits += 1
            else:
                wrong.append(cost)
        count = len(selected)
        result[str(maximum)] = dict(
            max_tile=maximum, n=count, teacher_hits=hits,
            teacher_hit_rate=(hits / count if count else None),
            normalized_wrong_step_cost=(math.fsum(costs) / count if count else None),
            mean_normalized_cost=(math.fsum(costs) / count if count else None),
            mean_wrong_step_cost=(math.fsum(wrong) / len(wrong) if wrong else 0.0),
            wrong_steps=len(wrong))
    return result


def _annotate(history: Sequence[Mapping[str, Any]], times: Mapping[int, Mapping[str, Any]],
              steps_per_epoch: int) -> list[dict[str, Any]]:
    output = []
    for raw in history:
        entry = dict(raw)
        epoch = int(entry["epoch"])
        entry.update(times.get(epoch, dict(epoch_seconds=0.0, elapsed_seconds=0.0,
                                          update_steps=epoch * steps_per_epoch)))
        output.append(entry)
    return output


def prepare_features(config: Mapping[str, Any], out: str | Path,
                     master: Sequence[Mapping[str, Any]], dev: Sequence[Mapping[str, Any]],
                     all8k: Sequence[Mapping[str, Any]], events: Any, deadline: float | None,
                     *, resolved: Mapping[str, Any], snapshot: Mapping[str, Any],
                     cache: Mapping[str, Any]) -> dict[str, Any]:
    """Reuse the sealed 8k cache and encode absent union rows once.

    The returned tensors are ``train_features`` in ``all8k`` order and
    ``dev_features`` in the fixed development order.  ``head`` is the frozen
    official initial pointer; ``checkpoint_meta`` is used by ``fit_arm`` for
    checkpoint publication.  ``feature-lock.json`` and ``feature-manifest``
    are the evidence paths for the cache/union contract.
    """
    if (len(master), len(dev), len(all8k)) != (MASTER_ROWS, DEV_ROWS, UNION_ROWS):
        raise Round7Error("round7 requires the sealed 8k/2k/8k row counts")
    if not isinstance(resolved, Mapping) or "identity" not in resolved:
        raise Round7Error("resolved run identity is required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    events = events or _NoEvents()
    mapping = correction_fit.mixed_indices(master, all8k)
    fresh_rows = [row for row, index in zip(all8k, mapping, strict=True) if index is None]
    input_manifest = dict(schema_version=1, identity=resolved["identity"],
                          master_rows_sha256=_rows_hash(master), union_rows_sha256=_rows_hash(all8k),
                          dev_rows_sha256=_rows_hash(dev), mapping_sha256=_json_hash(mapping),
                          source_cache_sha256=_json_hash(cache), fresh_rows_sha256=_rows_hash(fresh_rows))
    input_lock = out / "feature-input-lock.json"
    _lock(input_lock, input_manifest)
    loaded, checks, head, checkpoint_meta = improve.cached_inputs(
        config, resolved, snapshot, dict(train=master, dev=dev), cache, events, deadline)
    fresh_features: list[tuple[torch.Tensor, torch.Tensor]] = []
    new_report = None
    if fresh_rows:
        initial_sha = resolved.get("files", {}).get("checkpoint/head.pt")
        if not initial_sha:
            initial_sha = _file_hash(Path(config["checkpoint"]) / "head.pt")
        fresh_features, new_report = correction_fit._new_features(
            out, dict(config), dict(initial_head_sha256=initial_sha), head, fresh_rows,
            checks["train"]["master_key"], events, deadline)
    fresh_iter = iter(fresh_features)
    train_features = [loaded["train"][index] if index is not None else next(fresh_iter)
                      for index in mapping]
    if next(fresh_iter, None) is not None:
        raise Round7Error("independent union encoding count does not match rows")
    device = next(head.parameters()).device
    _validate_rows_features(all8k, train_features, "all8k", device)
    _validate_rows_features(dev, loaded["dev"], "dev", device)
    stable_new = None if new_report is None else {
        key: new_report[key] for key in ("key", "rows", "file_sha256") if key in new_report
    }
    stable_checks = {name: dict(rows=info["rows"], master_key=info["master_key"],
                                shards=info.get("shards", {})) for name, info in checks.items()}
    manifest = dict(schema_version=1, identity=resolved["identity"],
                    master_rows_sha256=_rows_hash(master), union_rows_sha256=_rows_hash(all8k),
                    dev_rows_sha256=_rows_hash(dev), mapping_sha256=_json_hash(mapping),
                    source_cache=stable_checks, fresh_rows_sha256=_rows_hash(fresh_rows),
                    new_union_cache=stable_new, train_features_sha256=_features_hash(train_features),
                    dev_features_sha256=_features_hash(loaded["dev"]),
                    initial_head_sha256=_state_hash(head.state_dict()))
    lock_path = out / "feature-lock.json"
    _lock(lock_path, manifest)
    manifest_path = out / "feature-manifest.json"
    _atomic_json(manifest_path, manifest)
    return dict(train_features=train_features, dev_features=list(loaded["dev"]), head=head,
                checkpoint_meta=checkpoint_meta, metadata=manifest,
                feature_input_lock=str(input_lock.resolve()), feature_lock=str(lock_path.resolve()),
                feature_manifest=str(manifest_path.resolve()))


class _NoEvents:
    def emit(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def fit_arm(folder: str | Path, config: Mapping[str, Any], resolved: Mapping[str, Any],
            prepared: Mapping[str, Any], train: Sequence[Mapping[str, Any]],
            dev: Sequence[Mapping[str, Any]], events: Any, deadline: float | None) -> dict[str, Any]:
    """Resume or complete one ``scale-N`` arm and write its result evidence."""
    folder = Path(folder)
    arm = _arm_name(folder)
    size = int(arm.split("-")[-1])
    if len(train) != size or size not in ARM_SIZES:
        raise Round7Error(f"{arm} requires exactly {size} nested rows")
    if len(dev) != DEV_ROWS:
        raise Round7Error("round7 arms must share the fixed 2k development split")
    train_features = prepared["train_features"][:size]
    dev_features = prepared["dev_features"]
    initial_head = prepared["head"]
    checkpoint_meta = prepared["checkpoint_meta"]
    _validate_rows_features(train, train_features, "train", next(initial_head.parameters()).device)
    _validate_rows_features(dev, dev_features, "dev", next(initial_head.parameters()).device)
    folder.mkdir(parents=True, exist_ok=True)
    run_identity = resolved["identity"]
    input_lock = dict(schema_version=1, identity=run_identity, arm=arm, rows=size,
                      train_rows_sha256=_rows_hash(train), dev_rows_sha256=_rows_hash(dev),
                      feature_manifest_sha256=_file_hash(Path(prepared["feature_manifest"])),
                      recipe=dict(lr=LR, kl_weight=KL_WEIGHT, weight_decay=WEIGHT_DECAY,
                                  batch_size=BATCH_SIZE, grad_clip=GRAD_CLIP, max_epochs=EPOCHS,
                                  patience=PATIENCE, min_delta=MIN_DELTA, seed=SEED))
    _lock(folder / "input-lock.json", input_lock)
    if prior := experiment.completed_trial(folder, run_identity):
        return prior
    state = experiment.load_fit_state(folder, run_identity)
    working = copy.deepcopy(initial_head).requires_grad_(True)
    _validate_head(working)
    initial_state = {name: value.detach().clone() for name, value in working.state_dict().items()}
    reference = copy.deepcopy(working)
    if state is not None and state.get("reference_head_state") is not None:
        reference.load_state_dict(state["reference_head_state"])
    dev_refs = head_fit._frozen_reference(reference, dev_features)
    del reference
    fit_config = head_fit.FitConfig(lr=LR, kl_weight=KL_WEIGHT, weight_decay=WEIGHT_DECAY,
                                    batch_size=BATCH_SIZE, grad_clip=GRAD_CLIP, max_epochs=EPOCHS,
                                    patience=PATIENCE, improvement_threshold=MIN_DELTA, seed=SEED)
    steps_per_epoch = math.ceil(size / BATCH_SIZE)
    timing_path = folder / "timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
    if timing and timing.get("identity") != run_identity:
        raise Round7Error("round7 timing identity mismatch")
    prior_elapsed = float(timing.get("elapsed_seconds", 0.0))
    times = {int(entry["epoch"]): {key: entry[key] for key in ("epoch_seconds", "elapsed_seconds", "update_steps")
                                   if key in entry}
             for entry in (state or {}).get("history", []) if "epoch" in entry}
    started = time.perf_counter()
    last_epoch = started
    events = events or _NoEvents()

    def save_epoch(new_state: dict[str, Any]) -> None:
        nonlocal last_epoch
        now = time.perf_counter()
        epoch = int(new_state["history"][-1]["epoch"])
        times[epoch] = dict(epoch_seconds=now - last_epoch,
                            elapsed_seconds=prior_elapsed + now - started,
                            update_steps=epoch * steps_per_epoch)
        last_epoch = now
        new_state["history"] = _annotate(new_state["history"], times, steps_per_epoch)
        experiment.save_fit_state(folder, new_state, run_identity)
        write(folder / "history.json", new_state["history"])
        _atomic_json(timing_path, dict(schema_version=1, identity=run_identity,
                                       elapsed_seconds=prior_elapsed + now - started,
                                       completed_epoch=epoch, update_steps=epoch * steps_per_epoch))
        entry = new_state["history"][-1]
        events.emit("round7_fit_epoch", arm=arm, epoch=epoch, epochs=EPOCHS,
                    train_loss=(entry.get("train") or {}).get("teacher_loss"),
                    dev_loss=entry["dev"]["teacher_loss"], update_steps=epoch * steps_per_epoch)

    try:
        state = head_fit.fit(working, train, train_features, dev, dev_features,
                             config=fit_config, state=state, on_epoch=save_epoch, deadline=deadline)
    except head_fit.BudgetStop as error:
        error_state = error.state
        error_state["history"] = _annotate(error_state["history"], times, steps_per_epoch)
        experiment.save_fit_state(folder, error_state, run_identity)
        write(folder / "history.json", error_state["history"])
        _atomic_json(timing_path, dict(schema_version=1, identity=run_identity,
                                       elapsed_seconds=prior_elapsed + time.perf_counter() - started,
                                       completed_epoch=error_state["next_epoch"] - 1,
                                       update_steps=(error_state["next_epoch"] - 1) * steps_per_epoch))
        raise Round7BudgetStop(error_state) from error
    state["history"] = _annotate(state["history"], times, steps_per_epoch)
    experiment.save_fit_state(folder, state, run_identity)
    write(folder / "history.json", state["history"])
    experiment.history_csv(folder / "learning-curves.csv", state["history"])
    best_epoch = int(state.get("best_epoch", 0))
    best_head = copy.deepcopy(working)
    head_fit.load_best_head(best_head, state).requires_grad_(False).eval()
    candidate_metrics, predictions = head_fit.evaluate_head(
        best_head, dev, dev_features, references=dev_refs, kl_weight=KL_WEIGHT)
    if abs(candidate_metrics["teacher_loss"] - state["best_dev_teacher_loss"]) > 1e-6:
        raise Round7Error("restored best head disagrees with the selected development loss")
    screen_predictions = improve_fit.predict(best_head, dev, dev_features)
    screen = improve_fit.screen_metrics(dev, screen_predictions)
    buckets = _bucket_metrics(dev, predictions)
    predictions_path = folder / "dev-predictions.json"
    write(predictions_path, predictions)
    checkpoint = experiment.save_best_checkpoint(
        folder, {**dict(config), "mode": "frozen_encoder_head_only"}, checkpoint_meta,
        state["best_head_state"], run_identity, best_epoch)
    checkpoint_files = {name: digest(checkpoint / name) for name in ("head.pt", *FILES)}
    from kev.checkpoint import read_meta
    from . import native

    saved_meta = read_meta(str(checkpoint))
    provenance = saved_meta.extra.get("kev2048_experiment", {})
    saved_head = getattr(saved_meta, "head", {})
    expected_head = state["best_head_state"]
    if (provenance.get("identity") != run_identity or provenance.get("best_epoch") != best_epoch
            or set(saved_head) != set(expected_head)
            or any(not torch.equal(saved_head[name].cpu(), expected_head[name].cpu()) for name in expected_head)):
        raise Round7Error("published round7 checkpoint provenance mismatch")
    tokenizer, reloaded, _ = native.local_model(Path(config["base"]), checkpoint, config["device"])
    loaded_metrics, loaded_predictions = head_fit.evaluate_head(
        reloaded.head, dev, dev_features, references=dev_refs, kl_weight=KL_WEIGHT)
    reload_cached = experiment.assert_prediction_parity(predictions, loaded_predictions)
    native_indices = experiment.stratified_indices(dev, maximum=FIXED_NATIVE_ROWS)
    native_report = native.parity(tokenizer, reloaded,
                                  [dev[index] for index in native_indices],
                                  [dev_features[index] for index in native_indices])
    del tokenizer, reloaded
    completed_epoch = int(state["history"][-1]["epoch"])
    elapsed = prior_elapsed + time.perf_counter() - started
    _atomic_json(timing_path, dict(schema_version=1, identity=run_identity,
                                   elapsed_seconds=elapsed, completed_epoch=completed_epoch,
                                   update_steps=completed_epoch * steps_per_epoch))
    report = dict(status="completed", identity=run_identity, arm=arm, train_rows=size,
                  dev_rows=len(dev), hyperparameters=asdict(fit_config),
                  completed_epochs=completed_epoch, best_epoch=best_epoch,
                  stop_reason=state.get("stopped") or "max_epochs",
                  best_dev_teacher_loss=float(state["best_dev_teacher_loss"]),
                  baseline_fallback=best_epoch == 0, candidate_dev=loaded_metrics,
                  screen=screen, dev_buckets=buckets, elapsed_seconds=elapsed,
                  total_update_steps=completed_epoch * steps_per_epoch,
                  checkpoint=str(checkpoint.resolve()), checkpoint_files=checkpoint_files,
                  dev_predictions=str(predictions_path.resolve()),
                  reload_cached_dev=reload_cached, reload_official_native=native_report,
                  initial_head_sha256=_state_hash(initial_state), artifacts={})
    artifacts = ("input-lock.json", "history.json", "learning-curves.csv", "dev-predictions.json",
                 "state.json", "timing.json")
    report["artifacts"] = {name: digest(folder / name) for name in artifacts}
    _atomic_json(folder / "result.json", report)
    events.emit("round7_arm_completed", arm=arm, best_epoch=best_epoch,
                dev_loss=loaded_metrics["teacher_loss"], R=screen["R"],
                update_steps=report["total_update_steps"])
    return report


__all__ = ["ARM_SIZES", "BATCH_SIZE", "EPOCHS", "GRAD_CLIP", "KL_WEIGHT", "LR", "MIN_DELTA",
           "PATIENCE", "Round7BudgetStop", "Round7Error", "SEED", "WEIGHT_DECAY",
           "fit_arm", "prepare_features"]
