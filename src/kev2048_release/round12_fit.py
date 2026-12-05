"""Round 12 on-policy/current-Kev replacement training on the sealed Round 10 data."""

from __future__ import annotations

from dataclasses import asdict
import copy
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch

from . import experiment, feature_cache, head_fit, improve, improve_fit, round10_fit
from .assets import FILES
from .data import digest, read, write
from .preparation import identity


ARM = "onpolicy-4000-kl0"
TRAIN_ROWS = 4000
SAME_ROWS = 3000
DEV_ROWS = 2000
PANEL_ROWS = 1000
REPLACED_EARLY = 500
REPLACED_MIDDLE = 500
SHARD_ROWS = 512
SEED = 96730100
FIXED_NATIVE_ROWS = 32


class Round12Error(ValueError):
    """Invalid Round 12 inputs, sealed Round 10 evidence, or output state."""


class Round12BudgetStop(experiment.ExperimentBudgetStop):
    """A fit stopped before its next complete epoch."""

    def __init__(self, state: Mapping[str, Any]):
        super().__init__("round12 budget expired; resume the on-policy arm")
        self.state = dict(state)


def _events(events: Any) -> Any:
    return events or round10_fit._NoEvents()


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as error:
        raise Round12Error(f"invalid JSON evidence: {path}") from error


def _stable_manifest(value: Any) -> Any:
    return round10_fit._stable_manifest(value)


def _feature_width(model: Any, fallback: Sequence[Any]) -> int:
    model_width = None
    head_width = None
    if model is not None:
        model_width = getattr(getattr(getattr(model, "lm", None), "config", None), "hidden_size", None)
        head_width = getattr(getattr(getattr(model, "head", None), "q", None), "in_features", None)
        if model_width is not None and head_width is not None and int(model_width) != int(head_width):
            raise Round12Error("official model and pointer head feature widths differ")
        if model_width is None:
            model_width = head_width
    if model_width is not None:
        return int(model_width)
    for value in fallback:
        if value is not None:
            return int(value[0].shape[0])
    raise Round12Error("cannot determine the pointer feature width")


def _validate_pair(pair: Any, count: int, width: int, name: str) -> None:
    if (not isinstance(pair, (tuple, list)) or len(pair) != 2
            or pair[0].dtype != torch.float32 or pair[1].dtype != torch.float32
            or pair[0].shape != (width,) or pair[1].shape != (count, width)
            or not torch.isfinite(pair[0]).all() or not torch.isfinite(pair[1]).all()):
        raise Round12Error(f"{name} is not finite FP32 with the expected shape")


def _read_sealed_split(root: Path, split: str, rows: Sequence[Mapping[str, Any]],
                       manifest: Mapping[str, Any], device: str) -> list[Any]:
    """Read a sealed split, validating every shard and cache key.

    The archived Round 10 aggregate ``features_sha256`` was made before the
    safetensors round trip and therefore preserved view/storage metadata.  Its
    per-shard file digests and cache keys are the stable byte-level seal; use
    those plus shape/finite checks instead of rejecting the valid archive on a
    storage-layout-only hash difference.
    """
    info = manifest.get("splits", {}).get(split, {})
    if info.get("rows") != len(rows):
        raise Round12Error(f"sealed {split} row count differs from its manifest")
    values: list[Any] = []
    feature_root = (root / "features").resolve()
    width = int(manifest["hidden_size"])
    for shard in info.get("shards", []):
        offset = len(values)
        batch = rows[offset:offset + int(shard["rows"])]
        path = Path(shard["path"]).resolve()
        if (not path.is_relative_to(feature_root) or shard["offset"] != offset
                or shard["rows"] != len(batch) or digest(path) != shard["file_sha256"]):
            raise Round12Error(f"sealed {split} feature shard changed: {path}")
        loaded, error = feature_cache.read_features(
            path, shard["key"], [len(row["valid_moves"]) for row in batch], width, device)
        if error or loaded is None:
            raise Round12Error(f"cannot read sealed {split} feature shard: {error}")
        for index, pair in enumerate(loaded, start=offset):
            _validate_pair(pair, len(rows[index]["valid_moves"]), width, f"{split}[{index}]")
        values.extend(loaded)
    if len(values) != len(rows) or not info.get("shards"):
        raise Round12Error(f"sealed {split} feature shards do not cover every row")
    return values


def _replacement_plan(old_rows: Sequence[Mapping[str, Any]], new_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(old_rows) != TRAIN_ROWS or len(new_rows) != TRAIN_ROWS:
        raise Round12Error("Round 12 needs exactly 4000 old and new training rows")
    same = [index for index, (old, new) in enumerate(zip(old_rows, new_rows, strict=True)) if old == new]
    same_set = set(same)
    changed = [index for index in range(TRAIN_ROWS) if index not in same_set]
    if len(same) != SAME_ROWS or len(changed) != REPLACED_EARLY + REPLACED_MIDDLE:
        raise Round12Error("Round 12 train rows are not the locked 3000/1000 same-index split")
    stage_counts = {stage: sum(new_rows[index].get("stage") == stage for index in changed)
                    for stage in ("early", "middle", "late")}
    if stage_counts != {"early": REPLACED_EARLY, "middle": REPLACED_MIDDLE, "late": 0}:
        raise Round12Error(f"Round 12 replacement stage counts differ: {stage_counts}")
    if any(new_rows[index].get("source_policy") != "current-kev" for index in changed):
        raise Round12Error("every replacement row must be current-kev provenance")
    if any(new_rows[index].get("split") != "train" for index in changed):
        raise Round12Error("replacement rows must remain in the training split")
    if any(old_rows[index].get("stage") != new_rows[index].get("stage") for index in changed):
        raise Round12Error("replacement rows must preserve their early/middle stage index")
    return dict(same_indices=same, changed_indices=changed,
                same_indices_sha256=identity(same),
                changed_indices_sha256=identity(changed), stage_counts=stage_counts)


def _baseline_bundle(resolved: Mapping[str, Any], config: Mapping[str, Any],
                     device: str, splits: Sequence[str] = ("train", "dev", "panel")) -> dict[str, Any]:
    baseline = Path(resolved["baseline_run"]).resolve()
    lock_path = baseline / "resolved-config.json"
    manifest_path = baseline / "features" / "manifest.json"
    if not lock_path.is_file() or not manifest_path.is_file():
        raise Round12Error("sealed Round 10 resolved config or feature manifest is missing")
    lock = _read_json(lock_path)
    if lock.get("arm") != "teacher-4000-kl0":
        raise Round12Error("baseline_run is not the sealed Round 10 teacher arm")
    if lock.get("config") != dict(config):
        raise Round12Error("Round 12 config differs from the sealed Round 10 config")
    baseline_identity = lock.get("identity")
    if not isinstance(baseline_identity, str) or not baseline_identity:
        raise Round12Error("Round 10 baseline has no identity")
    baseline_result = experiment.completed_trial(baseline / "training", baseline_identity)
    if (baseline_result.get("arm") != "teacher-4000-kl0" or baseline_result.get("train_rows") != TRAIN_ROWS
            or baseline_result.get("dev_rows") != DEV_ROWS):
        raise Round12Error("Round 10 baseline training result is not the expected 4k control")
    recipe = dict(resolved["training_recipe"])
    if baseline_result.get("hyperparameters") != recipe or lock.get("training_recipe") != recipe:
        raise Round12Error("Round 12 recipe differs from the sealed Round 10 control")
    if lock.get("initial_head_sha256") != resolved.get("initial_head_sha256"):
        raise Round12Error("Round 12 and Round 10 official head identities differ")

    manifest = _read_json(manifest_path)
    if (manifest.get("identity") != baseline_identity
            or baseline_result.get("feature_manifest_sha256") != digest(manifest_path)):
        raise Round12Error("Round 10 feature manifest identity or digest differs")
    data_root = Path(config["data"])
    dev_path = data_root / "dev.jsonl"
    if resolved.get("dev_file_sha256") and digest(dev_path) != resolved["dev_file_sha256"]:
        raise Round12Error("fixed Round 12 development rows changed")
    if lock.get("dev_file_sha256") != digest(dev_path):
        raise Round12Error("Round 10 and Round 12 development hashes differ")
    baseline_train_path = baseline / "data" / "train.jsonl"
    baseline_panel_path = baseline / "data" / "panel.jsonl"
    if not baseline_train_path.is_file() or not baseline_panel_path.is_file():
        raise Round12Error("Round 10 data files are missing")
    baseline_train = read(baseline_train_path)
    baseline_dev = read(dev_path)
    baseline_panel = read(baseline_panel_path)
    round10_fit._validate_staged_rows(baseline_train, TRAIN_ROWS, "Round 10 train")
    round10_fit._validate_staged_rows(baseline_dev, DEV_ROWS, "Round 10 dev")
    round10_fit._validate_staged_rows(baseline_panel, PANEL_ROWS, "Round 10 panel",
                                      {"early": 300, "middle": 300, "late": 400})
    expected_data = lock.get("data_files", {})
    for name, path in (("train.jsonl", baseline_train_path), ("panel.jsonl", baseline_panel_path)):
        if expected_data.get(name) is not None and digest(path) != expected_data[name]:
            raise Round12Error(f"Round 10 {name} changed")
    if (resolved.get("panel_file_sha256") is not None
            and digest(baseline_panel_path) != resolved["panel_file_sha256"]):
        raise Round12Error("sealed Round 10 panel differs from the Round 12 panel hash")
    for split, rows in (("train", baseline_train), ("dev", baseline_dev), ("panel", baseline_panel)):
        descriptor = manifest.get("splits", {}).get(split, {})
        if descriptor.get("rows") != len(rows) or descriptor.get("rows_sha256") != round10_fit._rows_hash(rows):
            raise Round12Error(f"Round 10 {split} feature rows do not match their manifest")
    features: dict[str, list[Any]] = {}
    for split in splits:
        rows = {"train": baseline_train, "dev": baseline_dev, "panel": baseline_panel}[split]
        features[split] = _read_sealed_split(baseline, split, rows, manifest, device)
    return dict(run=baseline, identity=baseline_identity, lock=lock, result=baseline_result,
                manifest=manifest, manifest_path=manifest_path, train=baseline_train, dev=baseline_dev,
                panel=baseline_panel, features=features, history=_read_json(baseline / "training" / "history.json"))


def _encode_train_features(out: Path, run_id: str, rows: Sequence[Mapping[str, Any]],
                           baseline_features: Sequence[Any], plan: Mapping[str, Any],
                           baseline_manifest_sha256: str, config: Mapping[str, Any],
                           tokenizer: Any, model: Any, deadline: float) -> tuple[list[Any], dict[str, Any]]:
    if len(rows) != TRAIN_ROWS or len(baseline_features) != TRAIN_ROWS:
        raise Round12Error("Round 12 train feature counts do not align")
    width = _feature_width(model, baseline_features)
    same_indices = set(plan["same_indices"])
    feature_root = out / "features"
    feature_root.mkdir(parents=True, exist_ok=True)
    features: list[Any] = []
    shards: list[dict[str, Any]] = []
    for offset in range(0, TRAIN_ROWS, SHARD_ROWS):
        experiment.check_budget(deadline)
        batch_rows = list(rows[offset:offset + SHARD_ROWS])
        counts = [len(row["valid_moves"]) for row in batch_rows]
        key = identity(dict(schema_version=1, arm=ARM, identity=run_id, split="train", offset=offset,
                            rows_sha256=round10_fit._rows_hash(batch_rows),
                            baseline_manifest_sha256=baseline_manifest_sha256,
                            same_indices_sha256=plan["same_indices_sha256"]))
        path = feature_root / f"train-{offset:05d}.features"
        values, error = feature_cache.read_features(path, key, counts, width, config["device"])
        if values is None:
            values = []
            for index in range(offset, min(offset + SHARD_ROWS, TRAIN_ROWS)):
                experiment.check_budget(deadline)
                if index in same_indices:
                    value = baseline_features[index]
                else:
                    value = round10_fit._encode_single(tokenizer, model, rows[index])
                _validate_pair(value, len(rows[index]["valid_moves"]), width, f"train[{index}]")
                values.append(value)
            feature_cache.write_features(path, key, values, counts, width)
            loaded, read_error = feature_cache.read_features(path, key, counts, width, config["device"])
            if read_error or loaded is None:
                raise Round12Error(f"Round 12 feature round-trip failed: {read_error}")
            if any(not torch.equal(left[0], right[0]) or not torch.equal(left[1], right[1])
                   for left, right in zip(values, loaded, strict=True)):
                raise Round12Error("Round 12 feature round-trip changed tensor values")
            values = loaded
        else:
            for index, value in enumerate(values, start=offset):
                _validate_pair(value, len(rows[index]["valid_moves"]), width, f"cached train[{index}]")
        features.extend(values)
        shards.append(dict(offset=offset, rows=len(batch_rows), key=key, path=str(path.resolve()),
                           file_sha256=digest(path)))
    if len(features) != TRAIN_ROWS:
        raise Round12Error("Round 12 train feature shards do not cover all rows")
    return features, dict(rows=TRAIN_ROWS, rows_sha256=round10_fit._rows_hash(rows),
                          features_sha256=round10_fit._features_hash(features), shards=shards)


def _feature_manifest(out: Path, run_id: str, resolved: Mapping[str, Any],
                      baseline: Mapping[str, Any], train_rows: Sequence[Mapping[str, Any]],
                      panel_rows: Sequence[Mapping[str, Any]], plan: Mapping[str, Any],
                      train_info: Mapping[str, Any]) -> dict[str, Any]:
    baseline_manifest = baseline["manifest"]
    manifest = dict(schema_version=1, arm=ARM, identity=run_id, hidden_size=baseline_manifest["hidden_size"],
                    baseline_run=str(baseline["run"]),
                    baseline_feature_manifest_sha256=digest(baseline["manifest_path"]),
                    data_files={"train.jsonl": digest(out / "data" / "train.jsonl"),
                                "panel.jsonl": digest(baseline["run"] / "data" / "panel.jsonl"),
                                "dev.jsonl": digest(Path(resolved["config"]["data"]) / "dev.jsonl")},
                    rows=dict(train=TRAIN_ROWS, dev=DEV_ROWS, panel=PANEL_ROWS),
                    same_indices=plan["same_indices"], changed_indices=plan["changed_indices"],
                    replacement_stage_counts=plan["stage_counts"],
                    encoding="official_single_board_fp32_for_1000_current_kev_replacements",
                    max_encode_batch=1,
                    splits=dict(
                        train=dict(train_info),
                        dev=dict(rows=DEV_ROWS, rows_sha256=round10_fit._rows_hash(baseline["dev"]),
                                 features_sha256=round10_fit._features_hash(baseline["features"]["dev"]),
                                 source_manifest_split="dev", source_manifest=str(baseline["manifest_path"])),
                        panel=dict(rows=PANEL_ROWS, rows_sha256=round10_fit._rows_hash(panel_rows),
                                   features_sha256=round10_fit._features_hash(baseline["features"]["panel"]),
                                   source_manifest_split="panel", source_manifest=str(baseline["manifest_path"])),
                    ))
    path = out / "features" / "manifest.json"
    if path.exists() and _stable_manifest(_read_json(path)) != _stable_manifest(manifest):
        raise Round12Error("Round 12 feature manifest changed")
    if not path.exists():
        round10_fit._atomic_json(path, manifest)
    return manifest


def _panel_records(rows: Sequence[Mapping[str, Any]], baseline_predictions: Sequence[Mapping[str, Any]],
                   onpolicy_predictions: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    records = round10_fit._panel_rows(rows, baseline_predictions, onpolicy_predictions)
    for record in records:
        record["baseline_arm"] = "teacher-4000-kl0"
        record["onpolicy"] = record.pop("pure_teacher")
        record["onpolicy_arm"] = ARM
    return records


def _assert_frozen_files(config: Mapping[str, Any], resolved: Mapping[str, Any], checkpoint: Path) -> None:
    for name in FILES:
        expected = resolved.get("frozen_files", {}).get("checkpoint/" + name)
        if expected is not None and digest(checkpoint / name) != expected:
            raise Round12Error(f"frozen checkpoint asset changed: {name}")
    for relative, expected in resolved.get("frozen_files", {}).items():
        if relative.startswith("base/") and digest(Path(config["base"]) / relative[5:]) != expected:
            raise Round12Error(f"frozen base asset changed: {relative}")


def _completed_training(previous: Mapping[str, Any], out: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    if previous.get("final_test_seeds_used") != 0:
        raise Round12Error("completed Round 12 training must use zero final-test seeds")
    manifest = Path(previous.get("feature_manifest", ""))
    if not manifest.is_file() or digest(manifest) != previous.get("feature_manifest_sha256"):
        raise Round12Error("completed Round 12 feature manifest was modified")
    baseline_run = Path(previous.get("baseline_run", ""))
    for name, expected in previous.get("data_files", {}).items():
        path = ((out / "data" / name) if name == "train.jsonl"
                else (baseline_run / "data" / name) if name == "panel.jsonl"
                else Path(config["data"]) / name)
        if not path.is_file() or digest(path) != expected:
            raise Round12Error(f"completed Round 12 input was modified: {name}")
    return dict(previous)


def train(out: str | Path, resolved: Mapping[str, Any], events: Any = None,
          deadline: float | None = None) -> dict[str, Any]:
    """Fit the 4k on-policy replacement arm from the official initial head."""
    out = Path(out).resolve()
    events = _events(events)
    config = dict(resolved["config"])
    folder = out / "training"
    folder.mkdir(parents=True, exist_ok=True)
    run_id = str(resolved["identity"])
    if previous := experiment.completed_trial(folder, run_id):
        return _completed_training(previous, out, config)
    if resolved.get("arm") not in (None, ARM):
        raise Round12Error("resolved Round 12 arm identity differs")
    if int(resolved.get("train_rows", TRAIN_ROWS)) != TRAIN_ROWS or int(resolved.get("dev_rows", DEV_ROWS)) != DEV_ROWS:
        raise Round12Error("resolved Round 12 row counts differ from 4000/2000")
    recipe = head_fit.FitConfig(**dict(resolved["training_recipe"]))
    recipe.validate()
    if recipe.kl_weight != 0.0 or recipe.seed != SEED:
        raise Round12Error("Round 12 requires the locked KL-zero seed and recipe")
    effective_deadline = float("inf") if deadline is None else deadline
    train_path = out / "data" / "train.jsonl"
    if not train_path.is_file():
        raise Round12Error("Round 12 train file is missing")
    if resolved.get("data_files", {}).get("train.jsonl") and digest(train_path) != resolved["data_files"]["train.jsonl"]:
        raise Round12Error("Round 12 train file changed")
    train_rows = read(train_path)
    round10_fit._validate_staged_rows(train_rows, TRAIN_ROWS, "Round 12 train")
    baseline = _baseline_bundle(resolved, config, config["device"])
    panel_rows = baseline["panel"]
    plan = _replacement_plan(baseline["train"], train_rows)
    started = time.monotonic()
    events.emit("round12_head_fit", trial=ARM, seed=recipe.seed, kl_weight=recipe.kl_weight,
                train_rows=TRAIN_ROWS, replaced_rows=len(plan["changed_indices"]))
    tokenizer, model, _ = round10_fit._load_official(config)
    if any(parameter.requires_grad for parameter in model.parameters()) or model.head.temperature != 1.0:
        raise Round12Error("Round 12 official feature encoder must be frozen FP32 evaluation")
    train_features, train_info = _encode_train_features(
        out, run_id, train_rows, baseline["features"]["train"], plan,
        digest(baseline["manifest_path"]), config, tokenizer, model, effective_deadline)
    del tokenizer, model
    # The newly sealed train shards are now authoritative; release the old
    # 4k tensor list before constructing the training head and optimizer.
    baseline["features"].pop("train", None)
    manifest = _feature_manifest(out, run_id, resolved, baseline, train_rows, panel_rows, plan, train_info)
    dev_features, panel_features = baseline["features"]["dev"], baseline["features"]["panel"]
    from kev.checkpoint import read_meta
    from kev.model import PointerHead

    meta = read_meta(config["checkpoint"])
    head = PointerHead(meta.head["q.weight"].shape[1], meta.head_dim).to(config["device"])
    head.load_state_dict(meta.head)
    if round10_fit._state_hash(head.state_dict()) != resolved["initial_head_sha256"]:
        raise Round12Error("Round 12 must start from the pinned official head")
    round10_fit._validate_rows_features(train_rows, train_features, "train", next(head.parameters()).device)
    round10_fit._validate_rows_features(baseline["dev"], dev_features, "dev", next(head.parameters()).device)
    state = experiment.load_fit_state(folder, run_id)
    if state is not None and state.get("config") != asdict(recipe):
        raise Round12Error("saved Round 12 fit state uses a different recipe")
    dev_refs = head_fit._frozen_reference(head, dev_features)
    baseline_history = baseline["history"]

    def save_epoch(new_state: dict[str, Any]) -> None:
        experiment.save_fit_state(folder, new_state, run_id)
        write(folder / "history.json", new_state["history"])
        entry = new_state["history"][-1]
        events.emit("round12_head_fit_epoch", trial=ARM, epoch=entry["epoch"],
                    best_epoch=new_state["best_epoch"], dev_teacher_loss=entry["dev"]["teacher_loss"])

    try:
        state = head_fit.fit(head, train_rows, train_features, baseline["dev"], dev_features,
                             config=recipe, state=state, on_epoch=save_epoch,
                             deadline=effective_deadline)
    except head_fit.BudgetStop as error:
        experiment.save_fit_state(folder, error.state, run_id)
        write(folder / "history.json", error.state["history"])
        raise Round12BudgetStop(error.state) from error
    experiment.save_fit_state(folder, state, run_id)
    history = state["history"]
    write(folder / "history.json", history)
    experiment.history_csv(folder / "learning-curves.csv", history)
    if not history or history[0].get("epoch") != 0:
        raise Round12Error("Round 12 fit omitted its epoch-zero baseline")
    round10_fit._check_initial_metrics(history[0], baseline_history[0])
    if (state.get("config") != asdict(recipe)
            or state.get("best_epoch") != min(history, key=lambda item: item["dev"]["teacher_loss"])["epoch"]
            or any(item[part]["total_loss"] != item[part]["teacher_loss"]
                   for item in history for part in ("train", "dev"))):
        raise Round12Error("Round 12 KL-zero history or best-epoch selection is inconsistent")
    best_epoch = int(state["best_epoch"])
    best_head = copy.deepcopy(head)
    head_fit.load_best_head(best_head, state).requires_grad_(False).eval()
    metrics, predictions = head_fit.evaluate_head(best_head, baseline["dev"], dev_features,
                                                  references=dev_refs, kl_weight=0.0)
    if abs(metrics["teacher_loss"] - state["best_dev_teacher_loss"]) > 1e-6:
        raise Round12Error("restored best Round 12 head disagrees with its selection loss")
    checkpoint = experiment.save_best_checkpoint(
        folder, {**config, "mode": "frozen_encoder_head_only"}, meta,
        state["best_head_state"], run_id, best_epoch)
    loaded_meta = read_meta(str(checkpoint))
    provenance = loaded_meta.extra.get("kev2048_experiment", {})
    expected_head = state["best_head_state"]
    if (provenance.get("identity") != run_id or provenance.get("best_epoch") != best_epoch
            or loaded_meta.temperature != 1.0 or set(loaded_meta.head) != set(expected_head)
            or any(not torch.equal(loaded_meta.head[name].cpu(), value.cpu())
                   for name, value in expected_head.items())):
        raise Round12Error("published Round 12 checkpoint provenance differs from selected head")
    _assert_frozen_files(config, resolved, checkpoint)
    from . import native

    tokenizer, reloaded, _ = native.local_model(Path(config["base"]), checkpoint, config["device"])
    loaded_predictions = improve_fit.predict(reloaded.head, baseline["dev"], dev_features)
    reload_cached = experiment.assert_prediction_parity(predictions, loaded_predictions)
    native_indices = experiment.stratified_indices(baseline["dev"], maximum=FIXED_NATIVE_ROWS)
    native_report = native.parity(tokenizer, reloaded,
                                  [baseline["dev"][index] for index in native_indices],
                                  [dev_features[index] for index in native_indices])
    del tokenizer, reloaded
    predictions_path = folder / "dev-predictions.json"
    write(predictions_path, loaded_predictions)
    pointer = improve.read_json(folder / "state.json")
    if not pointer or not pointer.get("file"):
        raise Round12Error("Round 12 state pointer was not published")
    artifacts = {name: digest(folder / name)
                 for name in ("history.json", "learning-curves.csv", "dev-predictions.json", "state.json",
                              pointer["file"])}
    checkpoint_files = {name: digest(checkpoint / name) for name in ("head.pt", *FILES)}
    epoch0 = round10_fit._initial_metric_view(history[0]["dev"])
    report = dict(status="completed", identity=run_id, arm=ARM, train_rows=TRAIN_ROWS, dev_rows=DEV_ROWS,
                  training_seed=recipe.seed, hyperparameters=asdict(recipe),
                  initial_head_sha256=resolved["initial_head_sha256"], initial_teacher_metrics_equal=True,
                  epoch0_dev_teacher_metrics=epoch0,
                  baseline_epoch0_dev_teacher_metrics=round10_fit._initial_metric_view(baseline_history[0]["dev"]),
                  best_epoch=best_epoch, completed_epochs=int(history[-1]["epoch"]),
                  stop_reason=state.get("stopped") or "reached_max_epochs",
                  total_update_steps=int(history[-1]["epoch"]) * math.ceil(TRAIN_ROWS / recipe.batch_size),
                  best_dev_teacher_loss=float(state["best_dev_teacher_loss"]), checkpoint_files=checkpoint_files,
                  artifacts=artifacts, reload_cached_dev=reload_cached, reload_official_native=native_report,
                  screen=improve_fit.screen_metrics(baseline["dev"], loaded_predictions),
                  feature_manifest=str((out / "features" / "manifest.json").resolve()),
                  feature_manifest_sha256=digest(out / "features" / "manifest.json"),
                  data_files={"train.jsonl": digest(train_path),
                              "panel.jsonl": digest(baseline["run"] / "data" / "panel.jsonl"),
                              "dev.jsonl": digest(Path(config["data"]) / "dev.jsonl")},
                  baseline_run=str(baseline["run"]), source_run=str(baseline["lock"].get("source_run", "")),
                  replaced_rows=len(plan["changed_indices"]), replacement_stage_counts=plan["stage_counts"],
                  final_test_seeds_used=0,
                  elapsed_seconds=time.monotonic() - started)
    improve.lock_json(folder / "result.json", report)
    events.emit("round12_head_fit_completed", trial=ARM, best_epoch=best_epoch,
                dev_teacher_loss=report["best_dev_teacher_loss"], R=report["screen"]["R"])
    return report


def evaluate_panel(out: str | Path, resolved: Mapping[str, Any], events: Any = None,
                   deadline: float | None = None) -> dict[str, Any]:
    """Compare the Round 10 teacher head and Round 12 head on one fixed panel."""
    out = Path(out).resolve()
    events = _events(events)
    config = dict(resolved["config"])
    panel_dir, result_path = out / "panel", out / "panel" / "result.json"
    if result_path.is_file():
        report = _read_json(result_path)
        if report.get("status") != "completed" or report.get("identity") != resolved["identity"]:
            raise Round12Error("completed Round 12 panel evidence has an invalid identity")
        if report.get("arm") != ARM or report.get("final_test_seeds_used") != 0:
            raise Round12Error("completed Round 12 panel evidence has an invalid arm/seed seal")
        predictions = Path(report.get("predictions", ""))
        manifest = Path(report.get("feature_manifest", ""))
        if not predictions.is_absolute():
            predictions = (out / predictions).resolve()
        if not manifest.is_absolute():
            manifest = (out / manifest).resolve()
        if (not predictions.is_file() or digest(predictions) != report.get("predictions_sha256")
                or report.get("artifacts", {}).get("predictions.json") != digest(predictions)
                or not manifest.is_file() or digest(manifest) != report.get("feature_manifest_sha256")):
            raise Round12Error("completed Round 12 panel evidence was modified")
        panel_path = Path(report.get("baseline_run", resolved["baseline_run"])) / "data" / "panel.jsonl"
        if report.get("panel_data_sha256") and digest(panel_path) != report["panel_data_sha256"]:
            raise Round12Error("completed Round 12 panel input was modified")
        return report
    baseline = _baseline_bundle(resolved, config, config["device"], splits=("panel",))
    panel_path = baseline["run"] / "data" / "panel.jsonl"
    panel_rows = baseline["panel"]
    feature_manifest_path = out / "features" / "manifest.json"
    if not feature_manifest_path.is_file():
        raise Round12Error("Round 12 feature manifest is missing; train first")
    feature_manifest = _read_json(feature_manifest_path)
    if feature_manifest.get("identity") != resolved["identity"]:
        raise Round12Error("Round 12 feature manifest identity differs")
    panel_features = baseline["features"]["panel"]
    baseline_checkpoint = baseline["run"] / "training" / "checkpoint"
    candidate_checkpoint = out / "training" / "checkpoint"
    if not baseline_checkpoint.is_dir() or not candidate_checkpoint.is_dir():
        raise Round12Error("both Round 10 and Round 12 checkpoints are required")
    baseline_head, _ = round10_fit._load_head(baseline_checkpoint, config["device"])
    candidate_head, _ = round10_fit._load_head(candidate_checkpoint, config["device"])
    baseline_predictions = improve_fit.predict(baseline_head, panel_rows, panel_features)
    candidate_predictions = improve_fit.predict(candidate_head, panel_rows, panel_features)
    baseline_metrics = round10_fit._panel_summary(panel_rows, baseline_predictions)
    candidate_metrics = round10_fit._panel_summary(panel_rows, candidate_predictions)
    records = _panel_records(panel_rows, baseline_predictions, candidate_predictions)
    panel_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = panel_dir / "predictions.json"
    write(predictions_path, records)
    report = dict(status="completed", identity=resolved["identity"], arm=ARM, rows=PANEL_ROWS,
                  stage_counts={stage: sum(row["stage"] == stage for row in panel_rows)
                                for stage in ("early", "middle", "late")},
                  panel_data_sha256=digest(panel_path),
                  feature_manifest=str(feature_manifest_path.resolve()),
                  feature_manifest_sha256=digest(feature_manifest_path),
                  baseline_run=str(baseline["run"]), baseline_checkpoint=str(baseline_checkpoint.resolve()),
                  onpolicy_checkpoint=str(candidate_checkpoint.resolve()), baseline=baseline_metrics,
                  onpolicy=candidate_metrics, predictions=str(predictions_path.resolve()),
                  predictions_sha256=digest(predictions_path), artifacts={"predictions.json": digest(predictions_path)},
                  final_test_seeds_used=0)
    improve.lock_json(result_path, report)
    events.emit("round12_panel_completed", rows=PANEL_ROWS,
                baseline_R=baseline_metrics["R"], onpolicy_R=candidate_metrics["R"])
    return report


def candidate_for(out: str | Path, report: Mapping[str, Any]) -> dict[str, Any]:
    """Build the standard head-only candidate record for gameplay callers."""
    folder = Path(out).resolve() / "training"
    if report.get("status") != "completed" or report.get("arm") != ARM:
        raise Round12Error("cannot publish a candidate from an incomplete Round 12 report")
    return dict(id=ARM, train_rows=TRAIN_ROWS, training_kind="head", best_epoch=report["best_epoch"],
                checkpoint=str(folder / "checkpoint"), checkpoint_files=report["checkpoint_files"],
                predictions=str(folder / "dev-predictions.json"),
                predictions_sha256=report["artifacts"]["dev-predictions.json"],
                trial_result=str(folder / "result.json"),
                trial_result_sha256=digest(folder / "result.json"), screen=report["screen"])


__all__ = ["ARM", "Round12BudgetStop", "Round12Error", "candidate_for", "evaluate_panel", "train"]
